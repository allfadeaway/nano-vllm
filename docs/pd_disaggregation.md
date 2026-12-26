# 单 GPU 逻辑 PD 分离

在 `v0.4.0-slo-aware-scheduling.1` 基础上实现。默认 `serving_mode="colocated"`。设置 `serving_mode="pd_local"` 后，只有 Prefill 和 Decode 之间的请求所有权、Sequence 和 KV 发生交接。两个逻辑 Worker 共享一个进程、一张 GPU、一个 ModelRunner、一份模型权重、一套 Mixed Scheduler 和一个 KV 物理块池。第一版要求 TP=1，没有跨卡通信或计算并行。

## 运行

在 Linux GPU 环境中进入仓库目录，设置本地模型路径。

```bash
export MODEL=/path/to/Qwen3-0.6B
export PYTHONPATH=$PWD
python -m unittest discover -s tests -v
python -O -m unittest discover -s tests
python tests/check_pd_gpu.py --model "$MODEL"
python tests/check_pd_gpu.py --model "$MODEL" --eager

for mode in colocated pd_local; do
  python -m experiments.pd_handoff --model "$MODEL" --serving-mode "$mode" --output-dir results/pd
  python bench.py --model "$MODEL" --serving-mode "$mode" \
    --scheduling-policy dynamic_priority --workload mixed --mode online \
    --request-rate 20 --num-requests 24 --seed 123 --max-num-seqs 32 \
    --max-num-batched-tokens 4096 --gpu-memory-utilization 0.75 \
    --ttft-slo-ms 200 --itl-slo-ms 10 --profile-cpu --profile-cuda \
    --output "results/pd/$mode/online.json"
done
```

Python 入口沿用 `LLM`，例如 `LLM(model, serving_mode="pd_local", scheduling_policy="static", prefill_chunk_size=256)`。仍可选用 `dynamic`、`dynamic_priority`、`--no-cuda-graph` 和 `--no-prefill-graph`。通过 `bench.py --output-format csv --output <目录>` 导出 CSV。

## 交接协议

1. Scheduler 在原有 Mixed 计划中安排分块 Prefill、Decode 和纯批次。中间 chunk 只推进缓存进度。最后一块产生首 token 后，已遇 EOS 且允许停止、或达到输出上限的请求直接结束。其余请求从 waiting 移入 PrefillWorker.pending，尚不能参与 Decode。
2. 引擎记录首 token 时间及请求指标。PDCoordinator 获取 RequestState，包括 ID、全部 token、原提示长度、计算进度、采样参数、SLO、到达与输出时间、抢占及公平性状态。与 TP 的序列化路径独立，源 block table 留在发送端。
3. DecodeWorker 恢复新 Sequence。对 N 个输入 token，交接时长度为 N+1，已缓存 N 个，待计算 0 个，最后一个 token 是首个输出。只分配 ceil(N/B) 个私有物理块。复制时所有源块仍持有引用，禁止源/目标重叠。
4. 源缓存形状为 `[2, layers, physical_blocks, B, kv_heads, head_dim]`。按逻辑块号导出 `[2, layers, valid, kv_heads, head_dim]`，其中 `valid=min(B,N-i*B)`。LocalKVTransferBackend 将发送暂存区复制到接收暂存区，再由导入操作写入新块。末块只覆盖有效位置。传输接口接收有效 Tensor 视图，尾块可能含 stride。
5. 完成同一 CUDA stream 上的复制提交后，重建完整块的哈希信息，加入 running，源端按引用计数释放。后续读写按流顺序执行。同步抛出的复制异常会回收目标块，保留待交接的源状态，下次调度时重试。该回滚机制不处理设备级异步故障。
6. 首次 Decode 用首 token 作输入，position 为 N，context length 为 N+1。若 N 是 B 的整数倍，沿用 may_append 增加新块。slot mapping 和 block table 由 ModelRunner 使用目标块重新生成。CUDA Graph 绑定的缓存底层地址保持不变。

## 容量与计时

- 设 P 为输入块数，F 为计算到最大输出长度所需的块数，即 ceil((输入长度 + 最大输出长度 − 1)/B)。需要交接时按 max(2P, F) 保守准入，单输出只需 P 块。已持有块抵扣相应需求。运行请求预留其后续增长，暂时不足时延迟后续 Prefill。单请求超过总容量时在入队前报错。此规则可能降低并发度，尤其是共享前缀多或实际提前结束时。
- 两个暂存页在 pd_local 初始化时分配。Qwen3-0.6B BF16 的每个 token 对应 2 × 28 × 8 × 128 × 2 = 114688 字节，B=256 时两页共 56 MiB。显存配置需为暂存页与图留出空间。
- `kv_transfer_bytes` 为每次交接的有效 KV 字节，按一次逻辑传输计数。实际包含导出、复制、导入三段显存读写。`handoff_count`、`kv_transfer_tokens`、`kv_transfer_blocks` 在 step 内累加，并汇总到 step_diagnostics。
- `kv_export`、`kv_transfer`、`kv_import` 的 `_host_ms` 为主机提交时间，`_gpu_ms` 为同流 CUDA Event 区间。多页及多个请求的同名区间分别相加，使用已有事件延迟回收机制。主机和设备区间可能重叠，不能直接相加。未新增逐步强制同步。
- `handoff_wait_ms` 从首 token 时间戳到开始导出请求状态，含同一步中排在前面的交接主机开销。准入等待包含在 TTFT。`first_itl_ms` 从首 token 到第二个 token，包含迁移、排队和下一次推理。单输出请求没有首次 ITL。交接不重置 SLO 时钟。

## 测试边界

单元测试覆盖乱序物理页、尾块未写区域、容量不足、复制失败重试、首 token 结束、状态及时间戳、计时累计。GPU 对照在同一 ModelRunner 上使用独立的调度和块元数据，固定续写，chunk 取 128、256、512。包含 1、127、128、255、256、257、511、512、513、1024、2048、3073 token 和共享前缀。分别比较所有有效 KV、逐行 logits、输出归属和资源释放。固定续写验证相同执行形状，跨形状 BF16 或随机采样不保证逐 token 相同。

双 GPU 扩展时需要拆分 ModelRunner 及分配器，为两端传送独立的 RequestState 和逻辑 KV 页，并增加接收容量确认、流间依赖与完成通知。源端需等接收确认再释放。跨节点还需处理时钟基准，不能直接比较不同主机的单调时间戳。

## RTX 4090 单卡结果

测试提交 `79af269`，RTX 4090（24564 MiB），Driver 580.82.07，Python 3.11.10，PyTorch 2.5.1+cu124，FlashAttention 2.7.4.post1，Qwen3-0.6B BF16，TP=1，580 个 KV 块。两种模式按照上面的命令分别运行，CPU 与 CUDA profiling 均开启。每组预热一次、正式三轮，配对相同输入、输出长度和到达计划。

- 普通与优化 Python 模式各通过 35 项测试。Eager 和 CUDA Graph 各比较 210 行固定续写 logits，全部逐值一致。逐层 KV 和输出归属检查通过。
- 共 72 轮、16661 步，均重放 CUDA Graph。pd_local 完成 228 次交接。按请求、step 和公式复核迁移字节数，所有轮次输出长度正确，结束后无活跃 KV 块。另以 `dynamic_priority` 导出 CSV，4 个 128-token 输入合计迁移 56 MiB。

### 离线单请求

固定输出 128 token，静态 chunk 和每步预算均为 256。下表为三轮均值，GPU 各列按请求累加所有页的 CUDA Event 区间。首次 ITL 的两列依次是原有模式和本地 PD。

| 输入 token | 有效 KV MiB | 导出 ms | 本地复制 ms | 导入 ms | 原有首次 ITL ms | PD 首次 ITL ms |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 14 | 0.187 | 0.078 | 0.129 | 2.887 | 3.537 |
| 256 | 28 | 0.184 | 0.077 | 0.126 | 2.629 | 3.577 |
| 512 | 56 | 0.250 | 0.073 | 0.159 | 2.698 | 3.383 |
| 1024 | 112 | 0.507 | 0.149 | 0.328 | 2.740 | 4.131 |
| 2048 | 224 | 0.956 | 0.203 | 0.654 | 2.887 | 5.294 |
| 3072 | 336 | 1.460 | 0.346 | 0.960 | 3.005 | 6.670 |

2048 token 时三个 GPU 区间合计约 1.81 ms，导出和导入约占 89%。首次 ITL 增加约 2.41 ms，还受主机提交、事件记录、状态恢复及后续执行影响。后续优化可优先评估减少暂存区读写。三次重复不足以估计稳态带宽。

### 离线批量请求

1024-token 输入、128-token 输出，所有请求同时提交。每步 256 token 的限制使长请求分步完成 Prefill。最后一行改用 16-token 输入，16 个请求在同一步内交接。

| 输入 × 请求数 | 每轮迁移 MiB | 原有首次 ITL ms | PD 首次 ITL ms | 原有输出 token/s | PD 输出 token/s |
|---|---:|---:|---:|---:|---:|
| 1024 × 2 | 224 | 4.138 | 5.503 | 610 | 600 |
| 1024 × 4 | 448 | 4.780 | 6.112 | 1030 | 1018 |
| 1024 × 8 | 896 | 5.247 | 6.643 | 1574 | 1547 |
| 1024 × 16 | 1792 | 5.948 | 7.269 | 2104 | 2053 |
| 16 × 16 | 28 | 3.200 | 8.523 | 4854 | 4826 |

同一步交接 16 个短请求时，最后一个请求到开始交接平均等待 4.98 ms。逐请求提交和逐页计时的开销在此场景较明显，即使总字节数较少也会拉长首次 ITL。

### 在线 Mixed

每轮 24 请求、每秒 20 个等间隔到达、seed 123、动态预算加 EDF，TTFT / ITL 约束 200 / 10 ms。每轮共 21504 个输入 token，本地交接 2352 MiB。原有模式与 pd_local 平均首次 ITL 分别为 5.355 和 6.355 ms，输出吞吐分别为 2439 和 2510 token/s。两组全部请求 TTFT 达标，原有模式三轮各 24 个请求满足全部约束，pd_local 三轮分别为 13、24、24 个。

pd_local 第一轮的 15 个超时间隔位于第 57 和 128 步（从 0 开始），分别为 4 个 11.871 ms、11 个 10.139 ms。两步都是 Mixed，前一步均无交接，超时也未发生在首个输出间隔。第 128 步的交接在输出时间戳之后提交，无法将本轮违约直接归因于 KV 复制。两种模式分进程顺序测量，三轮中吞吐和尾部波动均可能受到运行时负载和动态预算选择影响。本实验只验证单卡交接和本地额外成本，无法推断双 GPU 或多机 PD 的性能收益。
