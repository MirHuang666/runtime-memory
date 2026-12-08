// kv-evict-verify: 验证「删中段 + 平移」之后，模型状态是否与「直接解码截断后的序列」等价。
//
// 原理：
//   T = 完整 token 序列；删掉 [p0,p1) 得到 R。
//   路径 A：解码 T → seq_rm + seq_add 平移 → 解码探测 token → 取 logits
//   路径 B：解码 R（从头）                    → 解码探测 token → 取 logits
//   若 A 与 B 的 logits 一致 ⇒ seq_add 正确重锚了 RoPE，移位是安全的。
//   若不一致 ⇒ seq_add 只改了位置元数据，移位会静默出错。
//
// 用法：kv-evict-verify <model.gguf> [n_prompt=3072] [p0=1000] [p1=1500]

#include "llama.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <vector>

static double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

// 解码一段 token（分批），可选先删中段；最后解码 probe，返回其 logits
static std::vector<float> run_path(
        llama_model * model,
        const std::vector<llama_token> & toks,
        int p0, int p1,
        llama_token probe,
        bool do_evict,
        double * ms_prefill,
        double * ms_evict) {
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx     = 8192;
    cparams.n_batch   = 2048;
    cparams.n_ubatch  = 512;
    cparams.n_threads = 8;
    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) { std::printf("!! ctx init failed\n"); return {}; }

    const double t0 = now_ms();
    for (size_t i = 0; i < toks.size(); ) {
        const int n = (int) std::min<size_t>(512, toks.size() - i);
        llama_batch b = llama_batch_init(n, 0, 1);
        for (int j = 0; j < n; ++j) {
            b.token[j]     = toks[i + j];
            b.pos[j]       = (llama_pos) (i + j);
            b.n_seq_id[j]  = 1;
            b.seq_id[j][0] = 0;
            b.logits[j]    = false;
        }
        b.n_tokens = n;
        if (llama_decode(ctx, b) != 0) { std::printf("!! decode failed\n"); llama_batch_free(b); return {}; }
        llama_batch_free(b);
        i += n;
    }
    llama_synchronize(ctx);
    *ms_prefill = now_ms() - t0;

    int removed = 0;
    *ms_evict = 0.0;
    if (do_evict) {
        llama_memory_t mem = llama_get_memory(ctx);
        removed = p1 - p0;
        const double e0 = now_ms();
        if (!llama_memory_seq_rm(mem, 0, p0, p1)) std::printf("!! seq_rm false\n");
        llama_memory_seq_add(mem, 0, p1, -1, -(llama_pos) removed);
        llama_synchronize(ctx);
        *ms_evict = now_ms() - e0;
    }

    const llama_pos probe_pos = (llama_pos) ((int) toks.size() - removed);
    {
        llama_batch b = llama_batch_init(1, 0, 1);
        b.token[0]     = probe;
        b.pos[0]       = probe_pos;
        b.n_seq_id[0]  = 1;
        b.seq_id[0][0] = 0;
        b.logits[0]    = true;
        b.n_tokens     = 1;
        if (llama_decode(ctx, b) != 0) { std::printf("!! probe decode failed\n"); llama_batch_free(b); return {}; }
        llama_batch_free(b);
    }

    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const float * lg = llama_get_logits_ith(ctx, -1);
    std::vector<float> out(lg, lg + n_vocab);

    std::printf("  path done: tokens=%d removed=%d probe_pos=%d prefill=%.1fms evict=%.2fms\n",
                (int) toks.size(), removed, (int) probe_pos, *ms_prefill, *ms_evict);

    llama_free(ctx);
    return out;
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::printf("usage: %s <model.gguf> [n_prompt=3072] [p0=1000] [p1=1500]\n", argv[0]);
        return 1;
    }
    const char * path = argv[1];
    const int n_prompt = argc > 2 ? std::atoi(argv[2]) : 3072;
    const int p0       = argc > 3 ? std::atoi(argv[3]) : 1000;
    const int p1       = argc > 4 ? std::atoi(argv[4]) : 1500;

    llama_backend_init();
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 999;
    llama_model * model = llama_model_load_from_file(path, mparams);
    if (!model) { std::printf("!! model load failed\n"); return 1; }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const char * sample = "The quick brown fox jumps over the lazy dog near the river bank. ";
    std::vector<llama_token> base(64);
    const int n_base = llama_tokenize(vocab, sample, (int32_t) std::strlen(sample),
                                      base.data(), (int32_t) base.size(), false, false);
    if (n_base <= 0) { std::printf("!! tokenize failed\n"); return 1; }
    base.resize(n_base);

    std::vector<llama_token> T;
    while ((int) T.size() < n_prompt) T.insert(T.end(), base.begin(), base.end());
    T.resize(n_prompt);

    // R = T 去掉 [p0, p1)
    std::vector<llama_token> R;
    R.insert(R.end(), T.begin(), T.begin() + p0);
    R.insert(R.end(), T.begin() + p1, T.end());

    const llama_token probe = T[p1];   // 探测 token 用被删段之后第一个，两条路都用它
    std::printf("\n===== kv-evict-verify =====\n");
    std::printf("model=%s  n_prompt=%d  remove=[%d,%d) (%d tokens)  probe=%d\n",
                path, n_prompt, p0, p1, p1 - p0, (int) probe);

    double pf_a = 0, ev_a = 0, pf_b = 0, ev_b = 0;
    std::printf("[A] 解码全文 -> 删中段 -> 平移 -> 探测\n");
    std::vector<float> A = run_path(model, T, p0, p1, probe, true, &pf_a, &ev_a);
    std::printf("[B] 直接解码 R -> 探测\n");
    std::vector<float> B = run_path(model, R, p0, p1, probe, false, &pf_b, &ev_b);

    if (A.empty() || B.empty() || A.size() != B.size()) { std::printf("!! path failed\n"); return 1; }

    double maxdiff = 0, sumdiff = 0;
    int  arg_a = 0, arg_b = 0;
    for (size_t i = 0; i < A.size(); ++i) {
        const double d = std::fabs((double) A[i] - (double) B[i]);
        maxdiff = std::max(maxdiff, d);
        sumdiff += d;
        if (A[i] > A[arg_a]) arg_a = (int) i;
        if (B[i] > B[arg_b]) arg_b = (int) i;
    }
    const double meandiff = sumdiff / (double) A.size();

    // top-5 交集
    auto top5 = [](const std::vector<float> & v) {
        std::vector<int> idx(v.size());
        for (size_t i = 0; i < v.size(); ++i) idx[i] = (int) i;
        std::partial_sort(idx.begin(), idx.begin() + 5, idx.end(),
                          [&](int x, int y) { return v[x] > v[y]; });
        idx.resize(5);
        return idx;
    };
    const std::vector<int> ta = top5(A), tb = top5(B);
    int common = 0;
    for (int x : ta) for (int y : tb) if (x == y) ++common;

    std::printf("\n-- 结果 --\n");
    std::printf("argmax      : A=%d  B=%d  %s\n", arg_a, arg_b, arg_a == arg_b ? "相同 ✔" : "不同 ✘");
    std::printf("top5 交集   : %d/5\n", common);
    std::printf("logits diff : max=%.4f  mean=%.6f\n", maxdiff, meandiff);
    std::printf("判定        : %s\n",
        (arg_a == arg_b && common == 5 && maxdiff < 0.05) ? "等价（seq_add 正确重锚）" :
        (arg_a == arg_b) ? "近似等价（有数值漂移，需再看 max）" : "不等价（移位有问题！）");
    std::printf("===========================\n");

    llama_model_free(model);
    llama_backend_free();
    return 0;
}
