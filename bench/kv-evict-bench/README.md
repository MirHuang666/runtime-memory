# bench / kv-evict-bench

**只验证一件事**：在 llama.cpp 里"删掉 KV 中段 + 把后面位置整体前移"到底要多久。

结论先说：**~1 毫秒**。而且用的是**公开 API**（`llama_memory_seq_rm` + `llama_memory_seq_add`），**没有改任何核心代码**。

## 实测（2026-12-08，4590-PC）

- 模型：Qwen3-8B-Q4_K_M（compatible 版运行时，3 个 CUDA 设备：GTX 960 + K80 双 die）
- 上下文：n_ctx 8192，先 prefill 4096 token

| 项目 | 数值 |
|---|---|
| prefill 4096 token | 24585.9 ms（**166.6 t/s**） |
| 删中段 [2000,3000) + 平移 1096 格 | **1.17 ms**（扣掉同步开销后 1.11 ms） |
| 第二次删 [1000,2000) | 1.12 ms，位置正确（max=2095 = 4096−1000−1000−1） |

**对比**：整段重建 4096 token ≈ 24.6 秒；选择性驱逐 ≈ 1 毫秒。**差两万倍。**

## 怎么复现

把 `kv-evict-bench.cpp` + `CMakeLists.txt` 放进 llama.cpp 源码树 `examples/kv-evict-bench/`，
在 `examples/CMakeLists.txt` 里加一行 `add_subdirectory(kv-evict-bench)`，然后：

```
cmake --build <build目录> -j 4 --target kv-evict-bench
<build目录>\bin\kv-evict-bench.exe <model.gguf> 8192 4096 2000 3000
```

## 还没验证的（重要）

- **移位后的注意力是否正确**：位置对了，但 K 里的 RoPE 是否被正确重锚，需要再看输出质量。
  下一步：移位后生成几十个 token，和"整段重建"的结果比对。
- 若 RoPE 没重锚，`seq_add` 就只是"改了位置元数据"，那这条路会静默产生错误输出——**必须先弄清这一点再动手实现双区**。

## 对设计的意义

原以为"保证结果"要付改内核 + 维护 fork 的代价。实测说明：

- **KV 级选择性丢弃本身是公开 API**，不需要改核心逻辑；
- 真正要做的只是**把它暴露成一个能用的入口**（在 server 上加个端点，或自写一个小服务用 libllama）；
- 于是"双区/驱逐"从"改内核"降级为"加一个端点"——维护成本小一个量级。
