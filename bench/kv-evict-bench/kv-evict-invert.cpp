// kv-evict-invert: 单独检验 llama_memory_seq_add 的位置平移是否「无损且 RoPE 正确」。
//
// 做法：解码一段序列 → 探测一次 logits（基准）→ 把所有位置 +K，再 −K（净变化 0）→ 再探测一次。
// 若两次 logits 完全一致 ⇒ seq_add 正确重锚了 RoPE，位置平移是无损变换。
// 若不一致 ⇒ 它只改了位置元数据，或每次平移都有累积误差 ⇒ 移位不可信。
//
// 用法：kv-evict-invert <model.gguf> [n_prompt=3072] [shift=50]

#include "llama.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <vector>

static std::vector<float> probe_logits(llama_context * ctx, llama_token probe, llama_pos pos, int n_vocab) {
    llama_batch b = llama_batch_init(1, 0, 1);
    b.token[0]     = probe;
    b.pos[0]       = pos;
    b.n_seq_id[0]  = 1;
    b.seq_id[0][0] = 0;
    b.logits[0]    = true;
    b.n_tokens     = 1;
    const int rc = llama_decode(ctx, b);
    llama_batch_free(b);
    if (rc != 0) { std::printf("!! probe decode failed rc=%d\n", rc); return {}; }
    const float * lg = llama_get_logits_ith(ctx, -1);
    return std::vector<float>(lg, lg + n_vocab);
}

int main(int argc, char ** argv) {
    if (argc < 2) { std::printf("usage: %s <model.gguf> [n_prompt=3072] [shift=50]\n", argv[0]); return 1; }
    const char * path = argv[1];
    const int n_prompt = argc > 2 ? std::atoi(argv[2]) : 3072;
    const int shift    = argc > 3 ? std::atoi(argv[3]) : 50;

    llama_backend_init();
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 999;
    llama_model * model = llama_model_load_from_file(path, mparams);
    if (!model) { std::printf("!! model load failed\n"); return 1; }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = 8192; cparams.n_batch = 2048; cparams.n_ubatch = 512; cparams.n_threads = 8;
    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) { std::printf("!! ctx init failed\n"); return 1; }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    const char * sample = "The quick brown fox jumps over the lazy dog near the river bank. ";
    std::vector<llama_token> base(64);
    const int n_base = llama_tokenize(vocab, sample, (int32_t) std::strlen(sample),
                                      base.data(), (int32_t) base.size(), false, false);
    base.resize(n_base);
    std::vector<llama_token> T;
    while ((int) T.size() < n_prompt) T.insert(T.end(), base.begin(), base.end());
    T.resize(n_prompt);

    for (size_t i = 0; i < T.size(); ) {
        const int n = (int) std::min<size_t>(512, T.size() - i);
        llama_batch b = llama_batch_init(n, 0, 1);
        for (int j = 0; j < n; ++j) {
            b.token[j] = T[i + j]; b.pos[j] = (llama_pos) (i + j); b.n_seq_id[j] = 1;
            b.seq_id[j][0] = 0; b.logits[j] = false;
        }
        b.n_tokens = n;
        if (llama_decode(ctx, b) != 0) { std::printf("!! prefill failed\n"); return 1; }
        llama_batch_free(b);
        i += n;
    }
    llama_synchronize(ctx);

    const llama_token probe = T[0];
    const llama_pos pos0 = (llama_pos) n_prompt;

    std::printf("\n===== kv-evict-invert =====\n");
    std::printf("model=%s n_prompt=%d shift=%d probe_pos=%d\n", path, n_prompt, shift, (int) pos0);

    std::vector<float> L0 = probe_logits(ctx, probe, pos0, n_vocab);
    if (L0.empty()) return 1;
    // 注意：探测 token 本身占了一个位置 pos0，先把它的 KV 删掉，恢复干净状态
    llama_memory_t mem = llama_get_memory(ctx);
    llama_memory_seq_rm(mem, 0, pos0, -1);
    llama_synchronize(ctx);

    llama_memory_seq_add(mem, 0, 0, -1, (llama_pos) shift);
    llama_synchronize(ctx);
    const llama_pos pmax1 = llama_memory_seq_pos_max(mem, 0);
    llama_memory_seq_add(mem, 0, 0, -1, (llama_pos) -shift);
    llama_synchronize(ctx);
    const llama_pos pmax2 = llama_memory_seq_pos_max(mem, 0);

    std::printf("pos_max after +%d = %d ; after -%d = %d (expect %d)\n",
                shift, (int) pmax1, shift, (int) pmax2, n_prompt - 1);

    std::vector<float> L1 = probe_logits(ctx, probe, pos0, n_vocab);
    if (L1.empty()) return 1;

    double maxdiff = 0, sumdiff = 0;
    int arg0 = 0, arg1 = 0;
    for (size_t i = 0; i < L0.size(); ++i) {
        const double d = std::fabs((double) L0[i] - (double) L1[i]);
        maxdiff = std::max(maxdiff, d);
        sumdiff += d;
        if (L0[i] > L0[arg0]) arg0 = (int) i;
        if (L1[i] > L1[arg1]) arg1 = (int) i;
    }
    std::printf("argmax : L0=%d L1=%d  %s\n", arg0, arg1, arg0 == arg1 ? "相同 ✔" : "不同 ✘");
    std::printf("diff   : max=%.6f mean=%.8f\n", maxdiff, sumdiff / (double) L0.size());
    std::printf("判定   : %s\n", (maxdiff < 1e-3 && arg0 == arg1)
                ? "无损（seq_add 正确重锚 RoPE，平移可逆）"
                : (maxdiff < 0.5 ? "近似无损（有数值漂移）" : "有损/未重锚（移位不可信！）"));
    std::printf("===========================\n");

    llama_free(ctx); llama_model_free(model); llama_backend_free();
    return 0;
}
