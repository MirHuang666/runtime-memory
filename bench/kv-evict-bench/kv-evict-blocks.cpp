// kv-evict-blocks: 测试「按块表删指定内容」——记账层是否可靠。
//
// 做法：
//   T = B0 + B1 + B2 + B3（四块连续拼接）
//   意图：删掉 B1 和 B2，剩下的应该是 B0 + B3。
//   路径 A：解码 T → 用块表删 B1 → 重算偏移 → 再用块表删 B2 → 探测 → logits
//   路径 B：直接解码 (B0 + B3) → 探测 → logits
//   比对：argmax / top5 / logits 差；并校验每步 pos_max 与块表首尾相接。
//
// 用法：kv-evict-blocks <model.gguf> [总长=3000]

#include "llama.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <vector>

struct Block {
    const char * name;
    int  start;
    int  end;
    bool removable;
};

static void print_blocks(const std::vector<Block> & bs) {
    for (const auto & b : bs) {
        std::printf("    %-3s [%5d,%5d) len=%-5d %s\n", b.name, b.start, b.end,
                    b.end - b.start, b.removable ? "removable" : "PROTECTED");
    }
}

// 校验：块首尾相接、总长 = 期望
static bool check_blocks(const std::vector<Block> & bs, int expect_total) {
    int cur = 0;
    for (const auto & b : bs) {
        if (b.end <= b.start) { std::printf("  !! 空块 %s\n", b.name); return false; }
        if (b.start != cur)   { std::printf("  !! 块 %s 起点 %d != %d\n", b.name, b.start, cur); return false; }
        cur = b.end;
    }
    if (cur != expect_total) { std::printf("  !! 总长 %d != 期望 %d\n", cur, expect_total); return false; }
    return true;
}

// 按块表删一个块：rm + 平移 + 重算所有块的偏移
static double delete_block(llama_context * ctx, std::vector<Block> & bs, int idx) {
    llama_memory_t mem = llama_get_memory(ctx);
    const int p0 = bs[idx].start;
    const int p1 = bs[idx].end;
    const int delta = p1 - p0;

    const auto t0 = std::chrono::steady_clock::now();
    if (!llama_memory_seq_rm(mem, 0, p0, p1)) std::printf("  !! seq_rm 返回 false\n");
    llama_memory_seq_add(mem, 0, p1, -1, -(llama_pos) delta);
    llama_synchronize(ctx);
    const double ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();

    bs.erase(bs.begin() + idx);
    for (auto & b : bs) {
        if (b.start >= p1) { b.start -= delta; b.end -= delta; }
    }
    return ms;
}

int main(int argc, char ** argv) {
    if (argc < 2) { std::printf("usage: %s <model.gguf> [total=3000]\n", argv[0]); return 1; }
    const char * path = argv[1];
    const int total = argc > 2 ? std::atoi(argv[2]) : 3000;

    llama_backend_init();
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 999;
    llama_model * model = llama_model_load_from_file(path, mparams);
    if (!model) { std::printf("!! model load failed\n"); return 1; }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    const char * sample = "The quick brown fox jumps over the lazy dog near the river bank. ";
    std::vector<llama_token> base(64);
    const int n_base = llama_tokenize(vocab, sample, (int32_t) std::strlen(sample),
                                      base.data(), (int32_t) base.size(), false, false);
    base.resize(n_base);
    std::vector<llama_token> T;
    while ((int) T.size() < total) T.insert(T.end(), base.begin(), base.end());
    T.resize(total);

    // 四块：0~25%, 25~45%, 45~65%, 65~100%
    const int q = total / 4;
    std::vector<Block> bs = {
        { "B0", 0,        q,          false },
        { "B1", q,        2 * q,      true  },
        { "B2", 2 * q,    3 * q,      true  },
        { "B3", 3 * q,    total,      true  },
    };

    auto make_ctx = [&]() {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = 8192; cp.n_batch = 2048; cp.n_ubatch = 512; cp.n_threads = 8;
        return llama_init_from_model(model, cp);
    };

    auto decode_all = [&](llama_context * ctx, const std::vector<llama_token> & toks) {
        for (size_t i = 0; i < toks.size(); ) {
            const int n = (int) std::min<size_t>(512, toks.size() - i);
            llama_batch b = llama_batch_init(n, 0, 1);
            for (int j = 0; j < n; ++j) {
                b.token[j] = toks[i + j]; b.pos[j] = (llama_pos) (i + j);
                b.n_seq_id[j] = 1; b.seq_id[j][0] = 0; b.logits[j] = false;
            }
            b.n_tokens = n;
            if (llama_decode(ctx, b) != 0) { std::printf("!! decode failed\n"); llama_batch_free(b); return false; }
            llama_batch_free(b);
            i += n;
        }
        llama_synchronize(ctx);
        return true;
    };

    auto probe = [&](llama_context * ctx, llama_token pt, llama_pos pos) {
        llama_batch b = llama_batch_init(1, 0, 1);
        b.token[0] = pt; b.pos[0] = pos; b.n_seq_id[0] = 1; b.seq_id[0][0] = 0;
        b.logits[0] = true; b.n_tokens = 1;
        if (llama_decode(ctx, b) != 0) { std::printf("!! probe failed\n"); llama_batch_free(b); return std::vector<float>{}; }
        llama_batch_free(b);
        const float * lg = llama_get_logits_ith(ctx, -1);
        return std::vector<float>(lg, lg + n_vocab);
    };

    std::printf("\n===== kv-evict-blocks =====\ntotal=%d  q=%d\n初始块表：\n", total, q);
    print_blocks(bs);

    // ---------- 路径 A ----------
    llama_context * ctxA = make_ctx();
    if (!ctxA) return 1;
    if (!decode_all(ctxA, T)) return 1;
    std::printf("[A] 解码 %d token，pos_max=%d\n", total, (int) llama_memory_seq_pos_max(llama_get_memory(ctxA), 0));

    // 删 B1（原下标 1）
    double ms1 = delete_block(ctxA, bs, 1);
    std::printf("[A] 删 B1 用时 %.2f ms，剩 %d token，pos_max=%d\n", ms1,
                (int) llama_memory_seq_pos_max(llama_get_memory(ctxA), 0) + 1,
                (int) llama_memory_seq_pos_max(llama_get_memory(ctxA), 0));
    print_blocks(bs);
    check_blocks(bs, total - q) ? std::printf("    块表校验 OK\n") : std::printf("    块表校验失败\n");

    // 删 B2（此时已被前移，仍是下标 1）
    double ms2 = delete_block(ctxA, bs, 1);
    std::printf("[A] 删 B2 用时 %.2f ms，剩 %d token，pos_max=%d\n", ms2,
                (int) llama_memory_seq_pos_max(llama_get_memory(ctxA), 0) + 1,
                (int) llama_memory_seq_pos_max(llama_get_memory(ctxA), 0));
    print_blocks(bs);
    check_blocks(bs, total - 2 * q) ? std::printf("    块表校验 OK\n") : std::printf("    块表校验失败\n");

    const int remain_a = total - 2 * q;
    std::vector<float> LA = probe(ctxA, T[0], (llama_pos) remain_a);
    llama_free(ctxA);

    // ---------- 路径 B：直接解码 B0 + B3 ----------
    std::vector<llama_token> R;
    R.insert(R.end(), T.begin(), T.begin() + q);
    R.insert(R.end(), T.begin() + 3 * q, T.end());
    llama_context * ctxB = make_ctx();
    if (!ctxB) return 1;
    if (!decode_all(ctxB, R)) return 1;
    std::printf("[B] 直接解码 %d token（B0+B3），pos_max=%d\n", (int) R.size(),
                (int) llama_memory_seq_pos_max(llama_get_memory(ctxB), 0));
    std::vector<float> LB = probe(ctxB, T[0], (llama_pos) remain_a);
    llama_free(ctxB);

    if (LA.empty() || LB.empty()) return 1;

    double maxdiff = 0, sum = 0;
    int a0 = 0, b0 = 0;
    for (size_t i = 0; i < LA.size(); ++i) {
        const double d = std::fabs((double) LA[i] - (double) LB[i]);
        maxdiff = std::max(maxdiff, d); sum += d;
        if (LA[i] > LA[a0]) a0 = (int) i;
        if (LB[i] > LB[b0]) b0 = (int) i;
    }
    auto top5 = [](const std::vector<float> & v) {
        std::vector<int> idx(v.size());
        for (size_t i = 0; i < v.size(); ++i) idx[i] = (int) i;
        std::partial_sort(idx.begin(), idx.begin() + 5, idx.end(),
                          [&](int x, int y) { return v[x] > v[y]; });
        idx.resize(5); return idx;
    };
    const auto ta = top5(LA), tb = top5(LB);
    int common = 0;
    for (int x : ta) for (int y : tb) if (x == y) ++common;

    std::printf("\n-- 结果 --\n");
    std::printf("剩余长度    : 期望 %d，块表合计 %d\n", remain_a, bs.empty() ? 0 : bs.back().end);
    std::printf("argmax      : A=%d B=%d  %s\n", a0, b0, a0 == b0 ? "相同 ✔" : "不同 ✘");
    std::printf("top5 交集   : %d/5\n", common);
    std::printf("logits diff : max=%.4f mean=%.6f\n", maxdiff, sum / (double) LA.size());
    std::printf("判定        : %s\n",
        (a0 == b0 && common == 5) ? "按块删除后与'直接解码剩余内容'一致 ✔" :
        (a0 == b0) ? "argmax 一致，分布有偏移（驱逐固有近似）" : "不一致 ✘ 记账或删除有误");
    std::printf("==========================\n");

    llama_model_free(model);
    llama_backend_free();
    return 0;
}
