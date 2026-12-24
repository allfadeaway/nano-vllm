# Benchmark 与 Profiling

在 Linux NVIDIA GPU 环境安装 [项目依赖](../pyproject.toml)，准备本地 Qwen3 模型目录。FlashAttention wheel 需要匹配服务器的 Python、PyTorch、CUDA 和 C++ ABI。以下命令使用 Qwen3-0.6B，默认在单 GPU 上运行。

```bash
MODEL="$HOME/huggingface/Qwen3-0.6B"
python bench.py --model "$MODEL" --workload balanced --num-requests 32 \
  --seed 123 --warmup 1 --repeats 3 --cuda-graph --output results/graph.json
python bench.py --model "$MODEL" --workload balanced --num-requests 32 \
  --seed 123 --warmup 1 --repeats 3 --no-cuda-graph --output results/eager.json
```

`prefill-heavy`、`decode-heavy` 和 `balanced` 的默认输入和输出长度分别为 2048/128、128/1024 和 512/512 token。`mixed` 把请求尽可能平均地分配给三类 workload，再按种子打乱顺序。`--input-length` 和 `--output-length` 可传固定长度或闭区间 `MIN:MAX`。合计长度须适配模型上下文。脚本生成合法词表范围内的 token ID，以 `ignore_eos=True` 执行固定长度 workload。每轮都有可重放的 trial seed，warm-up 使用独立种子。CUDA Graph 开启时，Prefill 仍走 Eager，符合条件的 Decode 才使用 Graph。

## 测量口径

使用单调时钟。在 `Scheduler.postprocess` 实际提交 output token 后，以该 step 的后处理结束时间作为引擎输出可用时间。只有完成 Prefill 的序列和执行 Decode 的序列会采样。启动、内部模型 warm-up、用户指定的 warm-up、tokenizer 和报告导出在测量窗口之外。

- **离线批量** `--mode offline` 给全批请求同一个提交起点，完成入队后驱动引擎。测量到最后一个请求完成。
- **在线到达** `--mode online --request-rate 20` 使用定速开环计划，首个请求立即到达。引擎在 step 间接纳已到达请求。请求时延以计划到达为起点，包含入队滞后；`admission_delay_ms` 单独记录该时间。吞吐窗口覆盖首个到达到最后一个完成，包含空闲和排空时间。使用进程内 token 可用时间，线上网络和 HTTP 开销不在口径内。

| 指标 | 定义 |
|---|---|
| TTFT | 请求起点至首个提交的 token，每请求一个样本 |
| TPOT | 首末 token 时间差 ÷（输出 token 数 − 1），每请求一个样本。单 token 请求留空 |
| ITL | 相邻输出 token 的时间差，每个间隔一个样本 |
| E2E | 请求起点至完成，每请求一个样本 |
| Output Token Throughput | 实际输出 token 数 ÷ 本轮秒数 |
| Request Throughput | 已完成请求数 ÷ 本轮秒数 |
| P50 / P95 / P99 | 对该指标的样本独立计算，以排序后下标 `p × (n−1)` 线性插值 |

## Step 数据与专业工具

```bash
python bench.py --model "$MODEL" --workload mixed --mode online --request-rate 20 \
  --num-requests 32 --repeats 3 --profile-cpu --profile-cuda \
  --output-format csv --output results/mixed-online
```

- `--profile-steps` 采集 batch size、输入与输出 token 数、调度前后及后处理后的队列和 KV 块占用。Prefill 输入计入真实执行的分段与重算，Decode 每序列计一个输入 token。KV 利用率按在用物理块数除以总块数。抢占按每次调用计数。
- Prefix Cache 以成功分配为统计单位。可复用块范围遵循 `can_allocate`，排除尾块；命中区分活跃共享和空闲块重新启用。首次分配和抢占后重入分别汇总。请求命中率的分母是存在可复用块位置的请求数，块命中率的分母是这些位置的总数。
- `--profile-cpu` 记录调度、模型准备、forward、采样、结果转到主机、后处理和全 step 的主机墙钟。`prefill_host_ms` 和 `decode_host_ms` 覆盖模型 runner 调用，包括现有等待和 TP 派发。
- `mixed` step 同时执行 Prefill 和 Decode。该 step 的 `prefill_input_tokens` 和 `decode_input_tokens` 分别统计两类输入，`mixed_host_ms` 和 `forward_gpu_ms` 覆盖整批执行。
- `--profile-cuda` 记录 rank 0 上输入准备、forward 和 sampling 区间。GPU Event 来自同一 CUDA stream，异步累积并在已有工作完成后读取，最终读取必要时在窗口外等待。GPU 区间是 stream 两点间的时间，可能含 stream 等待或 launch 空隙。Graph 的 forward 区间包含静态输入拷贝、replay 和 logits。
- JSON 输出含 `metadata`、每轮请求、step 和汇总。CSV 在输出目录写 `metadata.json`、`requests.csv`、`steps.csv` 和 `summary.csv`。请求表的 ITL 列为 JSON 数组，分场景单独导出。无采样的指标留空。

```bash
# NVIDIA Nsight Systems timeline
nsys profile --trace=cuda,nvtx,osrt --output results/nanovllm \
  python bench.py --model "$MODEL" --num-requests 8 --warmup 0 --repeats 1 \
  --profile-nvtx --output results/nvtx.json

# PyTorch CPU/CUDA trace，使用 Chrome Tracing 或 Perfetto 打开
python bench.py --model "$MODEL" --workload balanced --num-requests 8 \
  --warmup 1 --repeats 1 --no-cuda-graph --trace-steps 12 \
  --torch-profile results/trace.json --output results/trace-run.json
```

`--trace-skip-steps` 可跳到指定 step。PyTorch Trace 采集 rank 0；NVTX 在 rank 0 标记各阶段，并在 TP worker 标记 Prefill/Decode 的运行范围。各开关默认关闭，可单独使用。Trace 运行带有采集开销，应单独标记和分析。

## 实验顺序

1. 固定模型权重校验值、随机种子、软硬件版本和引擎参数，先跑离线四种 workload 的 Eager 和 Graph 基线，保留逐轮数据。
2. 分别做低、中、高三个到达率的在线 Mixed 实验。观察 TTFT 和 E2E 的 P95/P99 随吞吐、Waiting 队列及入队滞后如何变化。
3. 用相同输入打开 CPU/CUDA step 计时，对照 Prefill/Decode 的 batch size、forward、主机等待、KV 利用率、命中和抢占。用 Nsight 或 PyTorch Trace 抽样复查 kernel 和 CPU 时间线。
4. 回归时在独立进程中加载基线 `bb823b3` 和当前版本，固定采样种子、输入 token ID、输出上限和执行模式。逐请求比对 token ID、输出顺序及完成长度，再在当前版本比较 Profiling 开关。分别验证 Eager 与 Graph，同一进程一次只运行一个引擎。

## Chunked Prefill 对照

`--prefill-mode legacy` 沿用 Prefill 优先调度。`interleaved` 在有界 Prefill 批次之间执行 Decode，保留纯 Decode 的 CUDA Graph 路径。`mixed` 用剩余 batch 槽位和 token 额度把 Prefill chunk 与 Decode 放进同一 Eager forward。Decode 轮转获得槽位，持续饱和时为等待中的 Prefill 留出额度。

`--prefill-chunk-size` 限制单请求的每步 Prefill 输入，`--max-prefill-tokens-per-step` 限制该步 Prefill 总输入，默认等于 chunk size。`--max-num-batched-tokens` 始终限制每步总输入，包含每个 Decode 序列的一个 token。Prefill 继续使用现有的逐请求 KV block 预分配。

```bash
python -m experiments.prefill_decode_interference --model "$MODEL" \
  --prefill-mode mixed --prefill-chunk-size 256 --output-dir results/mixed-256
python bench.py --model "$MODEL" --workload mixed --mode online --request-rate 20 \
  --prefill-mode interleaved --prefill-chunk-size 256 --max-prefill-tokens-per-step 512 \
  --profile-cpu --profile-cuda --output results/interleaved-online.json
```

干扰实验在 A 提交第 100 个 token 后入队 B。比较 A 在 B 入队至完成窗口内的最大 ITL 和 B 的 TTFT，另用 Benchmark 对比输出吞吐与 ITL P95/P99。分块越小，单次干扰可能越短，而 B 的 Prefill 轮数可能越多。纯 Prefill chunk 可异步提交，实际设备时间参考 CUDA Event 字段。
