# 第一阶段 · 自适应 Prefill 预算

从 `v0.3.0-chunked-prefill.1` 开发。只保留 Mixed Scheduler，默认 `static`，单请求 chunk 和每步总预算均为 256。原有 `--prefill-mode mixed` 仍可传入。两种策略共享 FIFO Prefill、轮转 Decode、KV 准入和抢占规则。未加入请求优先级、排序或准入拒绝。

## 运行

在 Linux GPU 服务器的仓库根目录执行。将 MODEL 改成本地模型路径。

```bash
export MODEL=/path/to/Qwen3-0.6B
mkdir -p results/cal
common=(--model "$MODEL" --mode online --workload mixed --request-rate 20
        --max-num-seqs 32 --max-num-batched-tokens 4096 --gpu-memory-utilization 0.75
        --profile-cpu --profile-cuda --warmup 1)

# 独立校准。每次切换模型、GPU 或执行模式后重新生成。
for b in 128 256 512; do
  python bench.py "${common[@]}" --seed 997 --num-requests 24 --repeats 1 \
    --prefill-chunk-size "$b" --output "results/cal/$b.json"
  python bench.py "${common[@]}" --seed 998 --num-requests 32 --repeats 2 \
    --prefill-chunk-size "$b" --output "results/cal/$b-more.json"
done

trial=(--seed 123 --num-requests 24 --repeats 3 --ttft-slo-ms 100 --itl-slo-ms 8)
for b in 128 256 512; do
  python bench.py "${common[@]}" "${trial[@]}" --prefill-chunk-size "$b" \
    --output "results/static-$b.json"
done
python bench.py "${common[@]}" "${trial[@]}" --scheduling-policy dynamic \
  --latency-profile results/cal/*.json --output results/dynamic.json

# A 的 ITL 和 B 的 TTFT 分别受约束。另输出第一轮的 budget.png。
python -m experiments.prefill_decode_interference --model "$MODEL" --max-num-seqs 32 \
  --scheduling-policy dynamic --latency-profile results/cal/*.json \
  --ttft-slo-ms 50 --itl-slo-ms 6 --output-dir results/interference
```

也可以逐请求配置。引擎直接调用时 `arrival_ns` 默认取 `add_request` 入口的单调时钟，包含字符串分词。显式传入时应与 `perf_counter_ns()` 同源。

```python
import os
from glob import glob
from nanovllm import LLM, SamplingParams

engine = LLM(os.environ["MODEL"], scheduling_policy="dynamic", max_num_seqs=32,
             max_num_batched_tokens=4096, gpu_memory_utilization=0.75,
             latency_profiles=tuple(glob("results/cal/*.json")))
engine.add_request([42] * 128, SamplingParams(max_tokens=512, ttft_slo_ms=100, itl_slo_ms=8))
engine.add_request([17] * 2048, SamplingParams(max_tokens=1, ttft_slo_ms=150))
while not engine.is_finished():
    finished, _ = engine.step()
```

## 预算和执行

1. 尚未生成首 token 的请求用到达时间加 TTFT SLO 作为截止时间。其余请求用最近一次输出加 ITL SLO。即使因抢占重算 KV，也保留已生成 token 的时间。只有实际提交新 token 后才更新。所有同批请求共用 postprocess 结束后的一个时间戳，Profiling 关闭时仍有效。
2. 静态策略用固定预算。动态策略无等待请求时预算为 0，无活跃 Decode 时取上限。默认动态上限和单请求 chunk 均为 512，可通过 `--prefill-chunk-size`、`--max-prefill-tokens-per-step` 独立调整。正预算档位通过 `--prefill-budgets 128 256 512` 配置，去重、截断并包含上限，0 由调度器自动处理。
3. 有两类请求时，取活跃 Decode 中最小的下一 token 剩余时间，扣除 `--safety-margin-ms`（默认 0.5）。过滤预测耗时过大的档位。通常选择不超过 256 的最大安全档位，若只有更大档安全则取其中最小的一档。没有安全档时执行纯 Decode。
4. 队首剩余输入为当前总长度减去已缓存长度。用其除以单请求可用预算向上取整，估计剩余步数。若剩余期限不足以覆盖这些 step 和一个额外 step，或等待队列超过一个请求，选最大安全档。未准入请求尚未扣除可能命中的前缀，估计偏保守。
5. 连续 `--max-prefill-skips`（默认 4）步有等待但未推进时，尝试保留一个槽位并使用最低正预算。实际服务仍受 KV、序列槽位和总 token 约束。KV 不足时无法保证固定等待上界，强制推进也可能造成 ITL 违约。

使用校准 JSON 中带 Decode 的 `step_host_ms`，按执行方式、实际图预算和向上取整的 2 的幂并发区间分组。初值取排序下标 `floor(0.9 × (n−1))`，默认使用最近的更大并发区间补缺，再退到同档最慢值。无校准数据时先尝试最小档，若已知纯 Decode 也没有余量则优先 Decode。未见过的更大档用上一安全档的 1.5 倍估算。在线以调度开始到输出可用的时长更新 EWMA，权重 0.1。每轮基准重置估算状态。纯 Prefill 无需做预算竞争，且中间 chunk 可以异步返回，故不参与此表。没有新增逐步 CUDA 同步。

默认动态模式启动时捕获三档 Prefill 图，纯 Decode 沿用原图。按实际输入选最小可容纳的图，补齐槽位为 -1，隔离补齐序列。每档最多 32 个真实序列、1024 个 Prefill token 加最多 31 个 Decode 槽位，并服从模型长度和全局 token 上限。超范围回退 Eager。关闭分块图可用 `--no-prefill-graph`，关闭全部图可用 `--no-cuda-graph`。图额外显存是捕获前后分配器 reserved bytes 的差值，KV 容量在捕获前确定，显存紧张时需留余量。

## 统计口径

- 在线 TTFT 从计划到达算到首个输出，包含入队滞后。离线请求共用批次起点，分开报告。ITL 是每两个相邻 token 的间隔，TPOT 是同一请求的平均间隔。TPOT 仅用于描述。
- `ttft_slo_rate` 按配置 TTFT 的请求统计。`itl_slo_rate` 按配置 ITL 的所有输出间隔微平均。`request_itl_slo_rate` 要求该请求每个间隔都达标。等于阈值算通过。
- `request_slo_rate` 要求已完成且全部适用约束通过。单输出没有 ITL 样本。无适用约束的请求从分母剔除，空分母留空。`goodput_rps` 为满足综合 SLO 的请求数除以从首个计划到达到最后完成的秒数，输出吞吐按同一窗口的所有输出 token 计算。
- 时延分位数使用线性插值。`schedule_host_ms` 计 Scheduler 主机调度耗时，`schedule_fraction` 为其总和除以本轮耗时。Graph 命中率按实际重放步数除以所有执行步数，另按 phase 分组。启用 `--profile-cpu` 才能分析调度时间。
- `prefill_budget` 为策略选择，`prefill_input_tokens` 为实际执行，`graph_tokens` 含补齐。`budget_reason` 区分主动保护 ITL、积压、期限、防饥饿及无等待等原因。预算 0 的总数包含没有等待请求的普通 Decode。预测误差为实际执行形状在更新前的估值与 token 可用时间之差的绝对值。

## 回归

```bash
python -m unittest discover -s tests -v
python -O -m unittest discover -s tests
PYTHONPATH=. python tests/check_chunked_attention_gpu.py
PYTHONPATH=. python tests/check_prefill_graph_gpu.py --model "$MODEL"
PYTHONPATH=. python tests/check_chunked_prefill_gpu.py --model "$MODEL" --write-reference --reference /tmp/mixed.pt
PYTHONPATH=. python tests/check_chunked_prefill_gpu.py --model "$MODEL" --scheduling-policy dynamic --reference /tmp/mixed.pt
```

固定续写对照使用相同的 127-token 上限，检查调度和输出路由。多档图检查独立覆盖 128、256、512 和回落至小图。不同批形状的 BF16 严格阈值问题见 [历史回归记录](profiling.md)，相同形状通过不代表随机采样输出始终逐 token 一致。

## 单卡实测

测试平台为 RTX 4090（24,564 MiB），Driver 580.82.07，PyTorch 2.5.1+cu124，FlashAttention 2.7.4.post1，Qwen3-0.6B BF16，TP=1。校准使用 `aa9f4de` 的静态 Mixed，正式测量使用 `c406a04`。后续修正了 32 行饱和预留槽时的预测并发数，正式负载最多 24 个请求，不触发该分支。

四个策略各在独立进程初始化一次，每个场景切换前重建空 KV 块管理表。CPU 和 CUDA step profiling 均开启。每组一次预热、三轮正式试验，seed 123，同组策略配对相同的请求流。所有正式轮的前缀命中数均为零。下表是三轮均值，单元格为 **请求达标率 % / Goodput（请求每秒）**。不同请求数下的排空时间占比不同，不宜把短测吞吐解释为稳态容量。

| 输入与输出 | 请求数 | 到达率 | TTFT / ITL ms | 静态 128 | 静态 256 | 静态 512 | 动态 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mixed | 8 | 2.5 | 200 / 10 | 100 / 1.46 | 100 / 1.46 | 100 / 1.47 | 100 / 1.46 |
| Mixed | 8 | 4 | 200 / 10 | 100 / 1.68 | 100 / 1.69 | 100 / 1.70 | 100 / 1.70 |
| Mixed | 8 | 5 | 200 / 10 | 100 / 1.80 | 100 / 1.76 | 79.2 / 1.38 | 100 / 1.79 |
| Mixed | 8 | 6 | 200 / 10 | 100 / 1.86 | 100 / 1.84 | 75.0 / 1.41 | 100 / 1.82 |
| Mixed | 24 | 20 | 200 / 10 | 100 / 4.49 | 100 / 4.53 | 8.3 / 0.38 | 100 / 4.53 |
| Mixed | 24 | 20 | 100 / 8 | 30.6 / 1.36 | 38.9 / 1.76 | 4.2 / 0.19 | 69.4 / 3.08 |
| 3072 / 64 | 12 | 20 | 300 / 10 | 25.0 / 1.49 | 19.4 / 1.64 | 8.3 / 0.89 | 25.0 / 2.31 |
| 128 / 256 | 12 | 20 | 100 / 8 | 80.6 / 7.03 | 66.7 / 5.48 | 100 / 8.68 | 100 / 8.69 |
| 2048 / 128 | 12 | 20 | 50 / 6 | 0 / 0 | 0 / 0 | 0 / 0 | 8.3 / 0.54 |

### 如何解读结果

- 严格 Mixed 负载下，动态输出 2461 tokens/s，比静态 256 的 2501 低约 1.6%。动态三轮各有 8、9、5 个 TTFT 违约，请求级 ITL 全部通过。静态 256 的 TTFT 全部通过，但各轮分别有 23、0、21 个请求出现 ITL 违约。第一轮仅三个时间点超过 8 ms，一次影响了 21 个请求。三轮样本较少，不能把平均收益外推到持续线上流量。
- 动态在上述严格负载的 TTFT、TPOT、ITL 的 P99 均值为 199.21、5.96、6.73 ms。较宽松的 200 / 10 ms 条件下，同样的三个量为 69.82、6.08、7.89 ms。预算缩小会降低单步阻塞，也会推迟首 token。
- 3072-token 长输入，动态输出 592 tokens/s，静态 512 为 680。简单估算器没有对 KV 上下文长度分桶。首轮第 25 步 512 档预测 7.86 ms，实测 11.20 ms，超过 ITL 限制。动态 TTFT 达标率 66.7%，间隔级 ITL 达标率 97.2%，但只有 25% 请求全程达标。
- 50 / 6 ms 冲突场景，动态每轮平均强制推进 21 次，输出 826 tokens/s，低于静态 512 的 1183。只有 1/12 的请求按时得到首 token，动态没有消除过载。上一行和本行都没有实现吞吐损失不超过 5% 的实验目标。
- 动态 27 轮的平均调度开销为每步 19.60 µs，静态 256 为 19.30 µs。动态调度耗时占实验时间约 0.49%。动态 28,291 个 step 全部重放图，其中 1,902 个 Mixed step。静态三组也全部命中。动态额外捕获图的 reserved 增量为 70 MiB，静态各为 22–24 MiB，KV 容量均为 580 块。未测试超过 32 个真实序列的混合批次。

### A/B 干扰

A 输入 128、输出 512，第 100 个输出后插入 2048 输入、1 输出的 B。表中为动态策略三次配对中位数。A 的达标判定覆盖整个请求，窗口峰值仅统计与 B 重叠的间隔。

| B TTFT / A ITL 约束 ms | A 窗口峰值 ms | B TTFT ms | 同时达标次数 |
|---|---:|---:|---:|
| 300 / 15 | 5.98 | 42.10 | 3/3 |
| 150 / 10 | 5.98 | 42.96 | 3/3 |
| 100 / 8 | 5.97 | 42.72 | 3/3 |
| 50 / 6 | 5.17 | 69.87 | 0/3 |

最严格一组中动态保护了 A，B 三次均超时。静态 256 的 A 峰值为 6.06 ms、B TTFT 为 42.44 ms，三次中有一次同时通过。动态策略的收益取决于负载和两个期限的组合。
