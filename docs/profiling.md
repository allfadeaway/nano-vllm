# Benchmark 与 Profiling

单卡逻辑 PD 的交接协议、迁移指标和对照命令见 [PD 分离实验](pd_disaggregation.md)。默认模式仍为 `colocated`。

在 Linux NVIDIA GPU 环境安装 [项目依赖](../pyproject.toml)，准备本地 Qwen3 模型目录。FlashAttention wheel 需要匹配服务器的 Python、PyTorch、CUDA 和 C++ ABI。以下命令使用 Qwen3-0.6B，默认在单 GPU 上运行。

```bash
MODEL="$HOME/huggingface/Qwen3-0.6B"
python bench.py --model "$MODEL" --workload balanced --num-requests 32 \
  --seed 123 --warmup 1 --repeats 3 --cuda-graph --output results/graph.json
python bench.py --model "$MODEL" --workload balanced --num-requests 32 \
  --seed 123 --warmup 1 --repeats 3 --no-cuda-graph --output results/eager.json
```

`prefill-heavy`、`decode-heavy` 和 `balanced` 的默认输入和输出长度分别为 2048/128、128/1024 和 512/512 token。`mixed` 把请求尽可能平均地分配给三类 workload，再按种子打乱顺序。`--input-length` 和 `--output-length` 可传固定长度或闭区间 `MIN:MAX`。合计长度须适配模型上下文。脚本生成合法词表范围内的 token ID，以 `ignore_eos=True` 执行固定长度 workload。每轮都有可重放的 trial seed，warm-up 使用独立种子。本分支默认使用静态 Mixed 256，支持纯 Prefill、纯 Decode 和混合批次重放图。动态预算及请求级时延指标见 [SLO 调度](slo_scheduling.md)。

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

## 历史实验 · Chunked Prefill 对照

以下命令和结果对应 `v0.3.0-chunked-prefill.1`，请在该标签上复现。当前分支仅保留 Mixed 调度，原来的 Legacy 和 Interleaved 入口已移除。

`--prefill-mode legacy` 沿用 Prefill 优先调度。`interleaved` 在有界 Prefill 批次之间执行 Decode。`mixed` 用剩余 batch 槽位和 token 额度把 Prefill chunk 与 Decode 放进同一次 forward。Decode 轮转获得槽位，持续饱和时为等待中的 Prefill 留出额度。

`--prefill-chunk-size` 限制单请求的每步 Prefill 输入，`--max-prefill-tokens-per-step` 限制该步 Prefill 总输入，默认等于 chunk size。`--max-num-batched-tokens` 始终限制每步总输入，包含每个 Decode 序列的一个 token。Prefill 继续使用现有的逐请求 KV block 预分配。

```bash
python -m experiments.prefill_decode_interference --model "$MODEL" \
  --prefill-mode mixed --prefill-chunk-size 256 --output-dir results/mixed-256
python bench.py --model "$MODEL" --workload mixed --mode online --request-rate 20 \
  --prefill-mode interleaved --prefill-chunk-size 256 --max-prefill-tokens-per-step 512 \
  --profile-cpu --profile-cuda --output results/interleaved-online.json
```

干扰实验在 A 提交第 100 个 token 后入队 B。比较 A 在 B 入队至完成窗口内的最大 ITL 和 B 的 TTFT，另用 Benchmark 对比输出吞吐与 ITL P95/P99。分块越小，单次干扰可能越短，而 B 的 Prefill 轮数可能越多。纯 Prefill chunk 可异步提交，实际设备时间参考 CUDA Event 字段。

### 隔离分块和 CUDA Graph 的影响

```bash
python -m experiments.prefill_decode_interference --model "$MODEL" --output-dir results/legacy
python -m experiments.prefill_decode_interference --model "$MODEL" --prefill-mode mixed \
  --prefill-chunk-size 256 --no-prefill-graph --output-dir results/mixed-256-eager
python -m experiments.prefill_decode_interference --model "$MODEL" --prefill-mode mixed \
  --prefill-chunk-size 256 --output-dir results/mixed-256-graph
```

三组都保留纯 Decode 图。`--no-prefill-graph` 只关闭分块和混合批次的图，等价于引擎参数 `prefill_graph=False`。Benchmark 的 `--no-cuda-graph` 会关闭所有图。对比 `summary.json` 中的 `median_ms.a_plus_b_window_peak_ms` 和 `median_ms.b_ttft_ms`，用 `pairs[].b_prefill_steps` 检查实际执行路径、分块数量和每步的 `forward_host_ms`。

每个分块引擎额外捕获一张固定容量的 paged forward 图，最多容纳 32 个真实序列。容量取 Prefill 总预算（最多 1024）加上混合模式可同批的 Decode 槽位数（最多 31），再受全局 token 预算和最大上下文限制。超过图容量或块表宽度时回退到 Eager。每步只更新输入、位置、累积长度、槽位和块表。补齐行单独做 Attention，槽位为 -1，跳过 KV 写入。仅对真实且已完成本次上下文计算的行进行 logits 计算与采样。

Step 的 `execution` 记录实际路径，分块图的 `graph_tokens` 记录含补齐的固定容量，`input_tokens` 只计真实输入。分析时同时检查补齐比例和 Eager 回退频率。高并发下超过图容量的 step 仍可能形成尖峰。

### RTX 4090 单卡实测

Qwen3-0.6B，BF16，PyTorch 2.5.1+cu124，FlashAttention 2.7.4.post1。干扰实验使用 seed 123、一次预热和三轮配对。A 输入 128、输出 512，A 输出第 100 个 token 后插入 B，B 输入 2048、输出 1。先取每轮与 B 重叠的 A 的最大 ITL，再取三轮中位数。Legacy 使用 `50a1caf`，其余使用 `153609b`。

| 调度 | Prefill 执行 | B 步数 | A 窗口峰值 ms | B TTFT ms |
|---|---|---:|---:|---:|
| Legacy | Eager | 1 | 68.34 | 65.30 |
| Mixed 256 | Eager | 8 | 65.63 | 518.84 |
| Mixed 128 | Graph | 16 | 5.95 | 82.19 |
| Mixed 256 | Graph | 8 | 6.53 | 46.46 |
| Mixed 512 | Graph | 4 | 9.27 | 34.15 |
| Interleaved 256 | Graph | 8 | 8.93 | 52.76 |

原先所有变长批次都逐层执行 Eager forward。固定 1 个 Decode token 和 128 个 Prefill token，在同一批输入和 KV 布局上测量 25 次模型前向，等待设备完成的中位耗时从 67.42 ms 降至 2.85 ms，隐藏状态完全相同。该微测只计模型本体，排除了输入准备、logits、采样和结果回传。

在 Mixed 256 端到端实验中，关闭与开启分块图的每步调度中位耗时均约 0.02 ms，前向主机耗时分别为 63.02 和 0.73 ms。分块缩短了每步处理的序列，但每步仍需执行全部层。逐算子提交的固定开销使 Eager 下的峰值几乎不变，B 还需要等八次前向。CUDA Event 测到的 63.33 ms 包含流等待主机提交的时间，不能据此认定 GPU kernel 忙了 63.33 ms。

### 在线 Mixed 实验

```bash
python bench.py --model "$MODEL" --workload mixed --mode online --request-rate 20 \
  --num-requests 24 --seed 123 --max-num-seqs 32 --max-num-batched-tokens 4096 \
  --gpu-memory-utilization 0.75 --warmup 1 --repeats 2 --profile-cpu --profile-cuda \
  --prefill-mode mixed --prefill-chunk-size 256 --output results/online-256.json
```

在 `153609b` 上每轮有 13,288 个 ITL 样本。以下数值为两轮指标的算术平均，P99.9 从各轮请求的 `itl_ms` 展平后线性插值得到。20 请求/秒是短时到达速率，吞吐包含排空时间。

| 调度 | 输出 token/s | ITL P99 ms | ITL P99.9 ms | TTFT P99 ms |
|---|---:|---:|---:|---:|
| Legacy | 2200 | 6.96 | 499.98 | 125.58 |
| Mixed 64 | 2035 | 6.89 | 7.13 | 964.70 |
| Mixed 128 | 2267 | 8.04 | 8.44 | 231.23 |
| Mixed 256 | 2279 | 9.14 | 9.58 | 85.78 |
| Interleaved 256 | 2309 | 10.81 | 12.15 | 98.18 |

Legacy 每轮只有 23 个 ITL 超过 20 ms，占 0.17%，P99 看不到这些间隔。分块让更多 Decode 间隔承担一部分 Prefill 工作，Mixed 256 的 P99 上升，但 P99.9 显著下降。第二轮仍有两个纯 Decode step（1049 和 1051）约 92 ms，各影响六个请求，保留在统计中。Mixed 64 每轮有 336 个包含 Prefill 的 step，Mixed 256 仅 88 个。小块减轻了单步干扰，也让排队请求等得更久。建议先用 Mixed 256，再按实际负载同时衡量 ITL 尾部和 TTFT。

### 正确性复核

```bash
python -m unittest discover -s tests -v
PYTHONPATH=. python tests/check_chunked_attention_gpu.py
PYTHONPATH=. python tests/check_prefill_graph_gpu.py --model "$MODEL"
PYTHONPATH=. python tests/check_chunked_prefill_gpu.py --model "$MODEL" --write-reference --reference /tmp/legacy.pt
PYTHONPATH=. python tests/check_chunked_prefill_gpu.py --model "$MODEL" --prefill-mode mixed --reference /tmp/legacy.pt
```

第一项 GPU 检查用稠密因果 Attention 核对分页读写、位置和补齐隔离。第二项固定矩阵形状，用独立序列填充 Eager 批次，检查两个纯 Prefill 和五个混合批次的全部真实隐藏状态，本次逐元素一致。

最后两条命令比较不同批形状，保留了严格的数值回归阈值。实测以原始 Profiling 版本 `85cb391` 为参考，固定续写的 19 行 logits 中，Mixed 和 Interleaved 图路径的 argmax 均为 19/19 一致。最大相对 L2 分别为 2.46% 和 3.66%，超过 2% 阈值，Interleaved 的最大概率总变差为 4.24%，超过 4% 阈值。仅在原始版本的 Prefill 中增加一个 512-token 独立请求也能让相对 L2 达到 3.41%。批形状会影响 BF16 数值，跨形状严格检查仍失败，不能从固定续写推断任意随机采样都一致。
