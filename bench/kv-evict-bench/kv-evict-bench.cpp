// kv-evict-bench: 只验证一件事——「删掉 KV 中段 + 把后面的位置平移」到底要多久
// 只用公开 API（llama_memory_seq_rm + llama_memory_seq_add），不修改任何核心代码。
//
// 用法：kv-evict-bench <model.gguf> [n_ctx] [n_prompt] [p0] [p1]
//   例：kv-evict-bench qwen3-8b-q4.gguf 8192 4096 2000 3000

#include "llama.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <vector>

static double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::printf("usage: %s <model.gguf> [n_ctx=8192] [n_prompt=4096] [p0=2000] [p1=3000]\n", argv[0]);
        return 1;
    }
    const char * path = argv[1];
    const int n_ctx    = argc > 2 ? std::atoi(argv[2]) : 8192;
    const int n_prompt = argc > 3 ? std::atoi(argv[3]) : 4096;
    const int ev_p0    = argc > 4 ? std::atoi(argv[4]) : 2000;
    const int ev_p1    = argc > 5 ? std::atoi(argv[5]) : 3000;

    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 999;
    llama_model * model = llama_model_load_from_file(path, mparams);
    if (model == nullptr) { std::printf("!! model load failed\n"); return 1; }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx     = (uint32_t) n_ctx;
    cparams.n_batch   = 2048;
    cparams.n_ubatch  = 512;
    cparams.n_threads = 8;
    cparams.no_perf   = false;
    llama_context * ctx = llama_init_from_model(model, cparams);
    if (ctx == nullptr) { std::printf("!! ctx init failed\n"); return 1; }

    const llama_vocab * vocab = llama_model_get_vocab(model);

    // 造一段长度 n_prompt 的 token 序列
    const char * sample = "The quick brown fox jumps over the lazy dog near the river bank. ";
    std::vector<llama_token> base(64);
    int n_base = llama_tokenize(vocab, sample, (int32_t) std::strlen(sample), base.data(), (int32_t) base.size(), false, false);
    if (n_base <= 0) { std::printf("!! tokenize failed\n"); return 1; }
    base.resize(n_base);

    std::vector<llama_token> toks;
    toks.reserve((size_t) n_prompt);
    while ((int) toks.size() < n_prompt) {
        toks.insert(toks.end(), base.begin(), base.end());
    }
    toks.resize((size_t) n_prompt);

    // 分批 prefill
    const double t_pre0 = now_ms();
    for (int i = 0; i < n_prompt; ) {
        const int n = std::min(512, n_prompt - i);
        llama_batch b = llama_batch_init(n, 0, 1);
        for (int j = 0; j < n; ++j) {
            b.token[j]      = toks[(size_t) (i + j)];
            b.pos[j]        = i + j;
            b.n_seq_id[j]   = 1;
            b.seq_id[j][0]  = 0;
            b.logits[j]     = false;
        }
        b.n_tokens = n;
        if (llama_decode(ctx, b) != 0) { std::printf("!! decode failed at %d\n", i); return 1; }
        llama_batch_free(b);
        i += n;
    }
    llama_synchronize(ctx);
    const double t_prefill = now_ms() - t_pre0;

    llama_memory_t mem = llama_get_memory(ctx);

    // 基线：一次空同步的耗时（用来扣掉测量开销）
    double t0 = now_ms();
    llama_synchronize(ctx);
    const double t_sync = now_ms() - t0;

    const int delta = ev_p1 - ev_p0;   // 要丢多少个位置

    // 计时：删中段 [ev_p0, ev_p1) + 把之后的整体前移 delta
    t0 = now_ms();
    const bool ok_rm = llama_memory_seq_rm(mem, 0, ev_p0, ev_p1);
    llama_memory_seq_add(mem, 0, ev_p1, -1, -delta);
    llama_synchronize(ctx);
    const double t_evict = now_ms() - t0;

    const llama_pos pmin = llama_memory_seq_pos_min(mem, 0);
    const llama_pos pmax = llama_memory_seq_pos_max(mem, 0);

    std::printf("\n===== kv-evict-bench =====\n");
    std::printf("model      : %s\n", path);
    std::printf("n_ctx      : %d   n_prompt: %d\n", n_ctx, n_prompt);
    std::printf("prefill    : %.1f ms  (%.1f t/s)\n", t_prefill, n_prompt * 1000.0 / t_prefill);
    std::printf("sync base  : %.2f ms\n", t_sync);
    std::printf("evict range: [%d, %d)  delta=%d  (%d cells)\n", ev_p0, ev_p1, delta, delta);
    std::printf("rm ok      : %s\n", ok_rm ? "true" : "false");
    std::printf("EVICT COST : %.2f ms   (净 %.2f ms)\n", t_evict, t_evict - t_sync);
    std::printf("pos after  : min=%d max=%d  (expect max=%d)\n", pmin, pmax, n_prompt - delta - 1);

    // 再删一次，看重复操作是否稳定（同时验证第二次仍正确）
    const int p0b = 1000, p1b = 2000;
    t0 = now_ms();
    llama_memory_seq_rm(mem, 0, p0b, p1b);
    llama_memory_seq_add(mem, 0, p1b, -1, -(p1b - p0b));
    llama_synchronize(ctx);
    const double t_evict2 = now_ms() - t0;
    std::printf("EVICT #2   : %.2f ms   pos min=%d max=%d\n",
                t_evict2, llama_memory_seq_pos_min(mem, 0), llama_memory_seq_pos_max(mem, 0));
    std::printf("==========================\n");

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
