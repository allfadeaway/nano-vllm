import atexit
from dataclasses import fields
from time import perf_counter, perf_counter_ns
from tqdm.auto import tqdm
from transformers import AutoTokenizer
import torch.multiprocessing as mp

from nanovllm.config import Config
from nanovllm.sampling_params import SamplingParams
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.model_runner import ModelRunner


class LLMEngine:

    def __init__(self, model, **kwargs):
        config_fields = {field.name for field in fields(Config)}
        config_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}
        config = Config(model, **config_kwargs)
        self.config = config
        self.request_metrics = None
        self.step_profiler = None
        Sequence.block_size = config.kvcache_block_size
        self.ps = []
        self.events = []
        ctx = mp.get_context("spawn")
        for i in range(1, config.tensor_parallel_size):
            event = ctx.Event()
            process = ctx.Process(target=ModelRunner, args=(config, i, event))
            process.start()
            self.ps.append(process)
            self.events.append(event)
        self.model_runner = ModelRunner(config, 0, self.events)
        self.tokenizer = AutoTokenizer.from_pretrained(config.model, use_fast=True)
        config.eos = self.tokenizer.eos_token_id
        self.scheduler = Scheduler(config)
        if config.serving_mode == "pd_local":
            from nanovllm.engine.pd_coordinator import PDCoordinator
            self.scheduler.pd = PDCoordinator(self.scheduler, self.model_runner.kv_cache)
        atexit.register(self.exit)

    def exit(self):
        self.model_runner.call("exit")
        del self.model_runner
        for p in self.ps:
            p.join()

    def add_request(self, prompt: str | list[int], sampling_params: SamplingParams, *, arrival_ns: int | None = None):
        if arrival_ns is None:
            arrival_ns = perf_counter_ns()
        if isinstance(prompt, str):
            prompt = self.tokenizer.encode(prompt)
        seq = Sequence(prompt, sampling_params, arrival_ns=arrival_ns)
        self.scheduler.add(seq)
        if self.request_metrics is not None:
            self.request_metrics.enqueue(seq, perf_counter_ns(), arrival_ns)

    def step(self):
        if self.step_profiler is None:
            seqs, phase = self.scheduler.schedule()
            return self._run_step(seqs, phase)
        if self.step_profiler.nvtx or self.step_profiler.torch_trace:
            with self.step_profiler.ranges("step"):
                return self._profiled_step()
        return self._profiled_step()

    def _profiled_step(self):
        profiler = self.step_profiler
        stats = profiler.begin()
        self.scheduler.step_stats = stats
        self.model_runner.step_profiler = profiler
        try:
            self._sample_scheduler_state(stats, "before_schedule")
            with profiler.span("schedule"):
                seqs, phase = self.scheduler.schedule()
            self._sample_scheduler_state(stats, "after_schedule")
            return self._run_step(seqs, phase)
        finally:
            profiler.end()
            self.scheduler.step_stats = None
            self.model_runner.step_profiler = None

    def _sample_scheduler_state(self, stats, boundary):
        scheduler = self.scheduler
        blocks = scheduler.block_manager
        stats[f"waiting_{boundary}"] = len(scheduler.waiting)
        stats[f"running_{boundary}"] = len(scheduler.running)
        stats[f"kv_used_blocks_{boundary}"] = len(blocks.used_block_ids)

    def _run_step(self, seqs, phase):
        self.last_step_phase = phase
        num_tokens = -len(seqs) if phase == "decode" else sum(seq.num_scheduled_tokens for seq in seqs)
        profiler = self.step_profiler
        if profiler is None:
            token_ids = self.model_runner.call("run", seqs, phase)
            self.scheduler.postprocess(seqs, token_ids)
        else:
            stats = profiler.current
            prefill_tokens = sum(seq.num_scheduled_tokens for seq in seqs if seq.is_prefill)
            stats.update(phase=phase, batch_size=len(seqs), input_tokens=abs(num_tokens),
                         prefill_input_tokens=prefill_tokens, decode_input_tokens=abs(num_tokens) - prefill_tokens,
                         kv_total_blocks=len(self.scheduler.block_manager.blocks))
            with profiler.span(phase):
                token_ids = self.model_runner.call("run", seqs, phase)
            with profiler.span("postprocess"):
                self.scheduler.postprocess(seqs, token_ids)
        now_ns = perf_counter_ns()
        if self.scheduler.estimator is not None:
            self.scheduler.observe_step(now_ns, self.model_runner.last_execution, self.model_runner.last_graph_budget)
        for seq, token in zip(seqs, token_ids, strict=True):
            if token is not None:
                seq.record_token(now_ns)
        if self.request_metrics is not None:
            self.request_metrics.observe(seqs, now_ns)
        if self.scheduler.pd is not None:
            # First token is ready before the move. Its transfer belongs to first ITL.
            self.scheduler.pd.handoff(profiler, self.request_metrics)
        if profiler is not None:
            self._sample_scheduler_state(profiler.current, "after_postprocess")
            for boundary in ("before_schedule", "after_schedule", "after_postprocess"):
                stats[f"kv_utilization_{boundary}"] = stats[f"kv_used_blocks_{boundary}"] / stats["kv_total_blocks"]
        outputs = [(seq.seq_id, seq.completion_token_ids) for seq in seqs if seq.is_finished]
        return outputs, num_tokens

    def is_finished(self):
        return self.scheduler.is_finished()

    def generate(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams],
        use_tqdm: bool = True,
    ) -> list[str]:
        pbar = tqdm(total=len(prompts), desc="Generating", dynamic_ncols=True, disable=not use_tqdm)
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params] * len(prompts)
        for prompt, sp in zip(prompts, sampling_params):
            self.add_request(prompt, sp)
        outputs = {}
        prefill_throughput = decode_throughput = mixed_throughput = 0.
        while not self.is_finished():
            t = perf_counter()
            output, num_tokens = self.step()
            if self.last_step_phase == "mixed":
                mixed_throughput = num_tokens / (perf_counter() - t)
            elif num_tokens > 0:
                prefill_throughput = num_tokens / (perf_counter() - t)
            else:
                decode_throughput = -num_tokens / (perf_counter() - t)
            progress = {
                "Prefill": f"{int(prefill_throughput)}tok/s",
                "Decode": f"{int(decode_throughput)}tok/s",
            }
            if mixed_throughput:
                progress["Mixed"] = f"{int(mixed_throughput)}tok/s"
            pbar.set_postfix(progress)
            for seq_id, token_ids in output:
                outputs[seq_id] = token_ids
                pbar.update(1)
        pbar.close()
        outputs = [outputs[seq_id] for seq_id in sorted(outputs.keys())]
        outputs = [{"text": self.tokenizer.decode(token_ids), "token_ids": token_ids} for token_ids in outputs]
        return outputs
