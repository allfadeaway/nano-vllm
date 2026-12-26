import csv
from collections import Counter
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform
import subprocess

from nanovllm.profiling import distribution


def command_output(command, cwd=None):
    try:
        return subprocess.check_output(command, cwd=cwd, stderr=subprocess.DEVNULL,
                                       text=True, timeout=5).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def metadata(args, engine):
    import torch

    repo = Path(__file__).resolve().parents[1]
    versions = {}
    for package in ("torch", "triton", "transformers", "flash-attn", "xxhash", "safetensors"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    config = engine.config
    return {
        "git_commit": command_output(["git", "rev-parse", "HEAD"], cwd=repo),
        "git_dirty": bool(command_output(["git", "status", "--porcelain"], cwd=repo)),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": versions,
        "cuda_runtime": torch.version.cuda,
        "driver_versions": command_output(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]),
        "gpus": [{"rank": rank, "name": props.name, "memory_bytes": props.total_memory,
                  "compute_capability": [props.major, props.minor]}
                 for rank in range(config.tensor_parallel_size)
                 for props in [torch.cuda.get_device_properties(rank)]],
        "model": {"path": config.model, "type": config.hf_config.model_type,
                  "dtype": str(config.hf_config.dtype), "vocab_size": config.hf_config.vocab_size},
        "effective_max_model_len": config.max_model_len,
        "kv_block_size": config.kvcache_block_size,
        "kv_total_blocks": config.num_kvcache_blocks,
        "prefill_mode": config.prefill_mode,
        "serving_mode": config.serving_mode,
        "scheduling_policy": config.scheduling_policy,
        "prefill_budgets": config.prefill_budgets,
        "prefill_graph_capacities": [g.capacity for g in engine.model_runner.prefill_graphs],
        "prefill_graph_bytes": engine.model_runner.prefill_graph_bytes,
        "prefill_chunk_size": config.prefill_chunk_size,
        "max_prefill_tokens_per_step": config.max_prefill_tokens_per_step,
        "arguments": vars(args).copy(),
    }


def graph_hit_rate(rows):
    return sum(row.get("execution") == "cuda_graph" for row in rows) / len(rows) if rows else None


def summarize_steps(rows, duration_ns=None):
    result = {"preemptions": sum(row["preemptions"] for row in rows)}
    schedules = [row["schedule_host_ms"] for row in rows if "schedule_host_ms" in row]
    result.update(graph_hit_rate=graph_hit_rate(rows), schedule_host_ms=distribution(schedules),
                  schedule_fraction=sum(schedules) * 1e6 / duration_ns if duration_ns and schedules else None,
                  budget_counts=dict(Counter(row["prefill_budget"] for row in rows)),
                  budget_reasons=dict(Counter(row["budget_reason"] for row in rows)),
                  forced_progress=sum(row["forced_progress"] for row in rows),
                  prefill_reorders=sum(row.get("prefill_reordered", False) for row in rows),
                  decode_reorders=sum(row.get("decode_reordered", False) for row in rows),
                  aged_served=sum(row.get("aged_served", 0) for row in rows),
                  prediction_error_ms=distribution(row.get("prediction_error_ms") for row in rows))
    for key in ("handoff_count", "kv_transfer_tokens", "kv_transfer_blocks", "kv_transfer_bytes"):
        result[key] = sum(row.get(key, 0) for row in rows)
    for phase in ("prefill", "decode", "mixed"):
        batch = [row for row in rows if row["phase"] == phase]
        timing_keys = sorted({key for row in batch for key in row if key.endswith(("_host_ms", "_gpu_ms"))})
        result[phase] = {
            "steps": len(batch),
            "graph_hit_rate": graph_hit_rate(batch),
            "input_tokens": sum(row["input_tokens"] for row in batch),
            "prefill_input_tokens": sum(row["prefill_input_tokens"] for row in batch),
            "decode_input_tokens": sum(row["decode_input_tokens"] for row in batch),
            "output_tokens": sum(row["output_tokens"] for row in batch),
            "batch_size": distribution(row["batch_size"] for row in batch),
            "peak_kv_utilization": max((row["kv_utilization_after_schedule"] for row in batch), default=None),
            **{key: distribution(row.get(key) for row in batch) for key in timing_keys},
        }
    for scope in ("initial", "reentry"):
        names = ("allocations", "eligible_requests", "hit_requests", "eligible_blocks", "hit_blocks",
                 "active_hit_blocks", "reactivated_hit_blocks")
        totals = {name: sum(row.get(f"prefix_{scope}_{name}", 0) for row in rows) for name in names}
        totals["request_hit_rate"] = (totals["hit_requests"] / totals["eligible_requests"]
                                      if totals["eligible_requests"] else None)
        totals["block_hit_rate"] = (totals["hit_blocks"] / totals["eligible_blocks"]
                                    if totals["eligible_blocks"] else None)
        result[f"prefix_{scope}"] = totals
    return result


def flatten(row, prefix=""):
    for key, value in row.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            yield from flatten(value, f"{name}.")
        else:
            yield name, json.dumps(value) if isinstance(value, list) else value


def write_csv(path, rows):
    rows = [dict(flatten(row)) for row in rows]
    columns = dict.fromkeys(key for row in rows for key in row)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(columns) or ["repeat"])
        writer.writeheader()
        writer.writerows(rows)


def write_report(path, output_format, info, trials):
    if output_format == "json":
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"metadata": info, "trials": trials}, default=str,
                                   ensure_ascii=False, indent=2), encoding="utf-8")
        return
    path.mkdir(parents=True, exist_ok=True)
    (path / "metadata.json").write_text(json.dumps(info, default=str, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(path / "summary.csv", [trial["summary"] for trial in trials])
    for group in ("requests", "steps"):
        write_csv(path / f"{group}.csv", ({"repeat": trial["summary"]["repeat"], **row}
                                          for trial in trials for row in trial[group]))
