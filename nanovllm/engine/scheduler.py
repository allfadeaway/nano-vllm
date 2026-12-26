from collections import deque
from math import ceil
from time import perf_counter_ns

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.engine.block_manager import BlockManager
from nanovllm.engine.latency_estimator import LatencyEstimator


class Scheduler:

    def __init__(self, config: Config):
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.prefill_chunk_size = config.prefill_chunk_size
        self.max_prefill_tokens_per_step = config.max_prefill_tokens_per_step
        self.config = config
        self.priority = config.scheduling_policy == "dynamic_priority"
        self.estimator = (LatencyEstimator(config.latency_profiles)
                          if config.scheduling_policy != "static" else None)
        self.reset_policy()
        self.eos = config.eos
        self.block_size = config.kvcache_block_size
        self.block_manager = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size)
        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()
        self.step_stats = None
        self.pd = None

    def is_finished(self):
        return not self.waiting and not self.running and not (self.pd and self.pd.prefill.pending)

    def add(self, seq: Sequence):
        if self.pd is not None:
            self.pd.check_capacity(seq)
        seq.last_served_step = self.step_index
        self.waiting.append(seq)

    def reset_policy(self):
        self.step_index = 0
        self.prefill_turn = False
        self.prefill_skips = 0
        if self.estimator is not None:
            self.estimator.reset()

    def prioritize(self, queue, phase):
        if len(queue) < 2:
            return
        cutoff = self.step_index - self.config.priority_aging_steps

        def rank(seq):
            # Finish the single in-flight chunked prompt before admitting another.
            if phase == "prefill" and seq.block_table:
                return (0,)
            if seq.last_served_step <= cutoff:
                return (1, seq.last_served_step, seq.seq_id)
            slack = seq.slack_ns(self.start_ns)
            return (2, slack) if slack is not None else (3,)

        ordered = sorted(queue, key=rank)
        if self.step_stats is not None:
            self.step_stats[f"{phase}_reordered"] = any(a is not b for a, b in zip(queue, ordered))
        queue.clear()
        queue.extend(ordered)

    def select_budget(self, now, decode_count):
        if not self.waiting:
            return 0, "no_waiting"
        if self.estimator is None:
            return self.max_prefill_tokens_per_step, "static"
        if not self.running:
            return self.max_prefill_tokens_per_step, "no_decode"

        cfg = self.config
        levels = cfg.prefill_budgets
        slack = min((s.slack_ns(now) for s in self.running if s.itl_slo_ns), default=None)
        head = self.waiting[0]
        remaining = head.slack_ns(now)
        if self.step_stats is not None:
            self.step_stats.update(decode_slack_ms=None if slack is None else slack / 1e6,
                                   head_slack_ms=None if remaining is None else remaining / 1e6)
        if self.prefill_skips >= cfg.max_prefill_skips:
            return levels[0], "fairness"

        n = max(1, decode_count)
        graph = cfg.prefill_graph and not cfg.enforce_eager and n < 32
        mode = "cuda_graph" if graph else "eager"
        allowance = float("inf") if slack is None else slack / 1e6 - cfg.safety_margin_ms
        safe = []
        for budget in levels:
            cost = self.estimator.predict(mode, budget, n)
            if cost is None:
                # Without calibration, learn from small batches first.
                if safe:
                    cost = safe[-1][1] * 1.5
                elif budget == levels[0]:
                    decode_mode = "eager" if cfg.enforce_eager or n > 512 else "cuda_graph"
                    decode_ms = self.estimator.predict(decode_mode, 0, n)
                    if allowance <= (decode_ms or 0):
                        return 0, "itl"
                    return budget, "cold_start"
                else:
                    continue
            if cost <= allowance:
                safe.append((budget, cost))
        if not safe:
            return 0, "itl"
        target, cost = next((item for item in reversed(safe) if item[0] <= 256), safe[0])
        tokens = head.num_tokens - head.num_cached_tokens
        steps = ceil(tokens / min(target, self.prefill_chunk_size))
        if remaining is not None and remaining / 1e6 <= (steps + 1) * cost:
            return safe[-1][0], "deadline"
        if len(self.waiting) > 1:
            return safe[-1][0], "backlog"
        return target, "balanced"

    def observe_step(self, now, execution, graph_budget):
        # Pure Prefill can return before the GPU finishes. Never train on its submission time.
        if self.estimator is None or not self.decode_count:
            return
        budget = graph_budget if graph_budget is not None else self.executed_budget
        elapsed = (now - self.start_ns) / 1e6
        if self.step_stats is not None:
            predicted = self.estimator.predict(execution, budget, self.decode_count)
            self.step_stats.update(predicted_ms=predicted, token_ready_ms=elapsed,
                                   prediction_error_ms=None if predicted is None else abs(predicted - elapsed))
        self.estimator.observe(execution, budget, self.decode_count, elapsed)

    def schedule(self) -> tuple[list[Sequence], str]:
        if self.pd and self.pd.prefill.pending:
            # A failed copy can be retried without another forward or sampling.
            self.pd.handoff()
        seq_limit = min(self.max_num_seqs, self.max_num_batched_tokens)
        return self.schedule_mixed(seq_limit)

    def schedule_mixed(self, seq_limit):
        self.start_ns = perf_counter_ns() if self.estimator is not None else None
        if self.priority:
            self.prioritize(self.waiting, "prefill")
        # At saturation a mixed step has one fewer Decode row. Estimate that
        # shape before choosing the budget, then release the slot on budget 0.
        reserve = self.prefill_turn and bool(self.waiting)
        expected = min(seq_limit - int(reserve), len(self.running))
        budget, reason = self.select_budget(self.start_ns, expected)
        reserve = int(budget > 0 and (reserve or reason == "fairness"))
        decode = self.schedule_decode(seq_limit - reserve)
        if not decode and not budget and self.waiting:
            # Decode admission can preempt the last running request.
            budget, reason = self.max_prefill_tokens_per_step, "reentry"
        available = min(budget, self.max_num_batched_tokens - len(decode))
        prefill = self.schedule_prefill(available, self.max_num_seqs - len(decode)) if available else []
        if not prefill and not decode and reserve:
            decode = self.schedule_decode(seq_limit)
            if not decode:
                prefill = self.schedule_prefill(self.max_num_batched_tokens, self.max_num_seqs)
        self.prefill_turn = bool(self.waiting and not prefill and len(decode) == seq_limit)
        self.prefill_skips = self.prefill_skips + 1 if self.waiting and not prefill else 0
        self.decode_count = len(decode)
        self.executed_budget = budget if prefill else 0
        if self.priority:
            aged = 0
            for seq in decode + prefill:
                aged += self.step_index - seq.last_served_step >= self.config.priority_aging_steps
                seq.last_served_step = self.step_index + 1
            self.step_index += 1
            if self.step_stats is not None:
                self.step_stats["aged_served"] = aged
        if self.step_stats is not None:
            self.step_stats.update(prefill_budget=budget, budget_reason=reason, prefill_skips=self.prefill_skips,
                                   forced_progress=bool(reason == "fairness" and prefill))
        if decode and prefill:
            return decode + prefill, "mixed"
        if decode:
            return decode, "decode"
        if prefill:
            return prefill, "prefill"
        raise RuntimeError("no request can make progress with the available KV cache blocks")

    def schedule_prefill(self, token_budget, seq_budget):
        scheduled_seqs = []
        if self.pd is not None:
            seq_budget = self.pd.prefill_limit(self.waiting, seq_budget)
        token_budget = min(token_budget, self.max_prefill_tokens_per_step)
        reserved_blocks = sum(len(seq.block_table) < seq.num_blocks or len(seq) % self.block_size == 0
                              for seq in self.running)
        for seq in self.waiting:
            if not token_budget or len(scheduled_seqs) == seq_budget:
                break
            if not seq.block_table:
                num_cached_blocks = self.block_manager.can_allocate(seq, reserved_blocks)
                if num_cached_blocks == -1:
                    break
                num_tokens = seq.num_tokens - num_cached_blocks * self.block_size
            else:
                num_tokens = seq.num_tokens - seq.num_cached_tokens
            if not seq.block_table:
                self.block_manager.allocate(seq, num_cached_blocks)
                if self.step_stats is not None:
                    self.record_prefix_reuse(seq, num_cached_blocks)
            seq.num_scheduled_tokens = min(num_tokens, token_budget, self.prefill_chunk_size)
            token_budget -= seq.num_scheduled_tokens
            scheduled_seqs.append(seq)
            if seq.num_scheduled_tokens < num_tokens:
                break
        return scheduled_seqs

    def schedule_decode(self, seq_budget):
        scheduled_seqs = []
        # Each Decode can require at most one new block. Keep RR if all fit.
        if self.priority and seq_budget and len(self.running) > min(seq_budget, len(self.block_manager.free_block_ids)):
            self.prioritize(self.running, "decode")
        while self.running and len(scheduled_seqs) < seq_budget:
            seq = self.running.popleft()
            if seq.num_blocks > len(self.block_manager.blocks):
                raise RuntimeError("a Decode request exceeds the KV cache capacity")
            while not self.block_manager.can_append(seq):
                partial = next((p for p in self.waiting if p.block_table), None)
                if partial is not None:
                    self.waiting.remove(partial)
                    self.preempt(partial)
                elif self.running:
                    self.preempt(self.running.pop())
                else:
                    self.preempt(seq)
                    break
            else:
                seq.num_scheduled_tokens = 1
                seq.is_prefill = False
                self.block_manager.may_append(seq)
                scheduled_seqs.append(seq)
        self.running.extend(scheduled_seqs)
        return scheduled_seqs

    def preempt(self, seq: Sequence):
        seq.status = SequenceStatus.WAITING
        seq.is_prefill = True
        seq.num_preemptions += 1
        self.block_manager.deallocate(seq)
        self.waiting.appendleft(seq)
        if self.step_stats is not None:
            self.step_stats["preemptions"] += 1

    def record_prefix_reuse(self, seq, hits):
        eligible = seq.num_blocks - 1
        active = self.block_manager.shared_prefix_blocks(seq, hits)
        scope = "reentry" if seq.num_preemptions else "initial"
        counters = {"allocations": 1, "eligible_requests": int(eligible > 0),
                    "hit_requests": int(hits > 0), "eligible_blocks": eligible,
                    "hit_blocks": hits, "active_hit_blocks": active,
                    "reactivated_hit_blocks": hits - active}
        for name, value in counters.items():
            key = f"prefix_{scope}_{name}"
            self.step_stats[key] = self.step_stats.get(key, 0) + value

    def postprocess(self, seqs: list[Sequence], token_ids: list[int | None]):
        for seq, token_id in zip(seqs, token_ids, strict=True):
            self.block_manager.hash_blocks(seq)
            seq.num_cached_tokens += seq.num_scheduled_tokens
            seq.num_scheduled_tokens = 0
            if seq.num_cached_tokens < seq.num_tokens:
                assert token_id is None
                continue
            assert token_id is not None
            if seq.is_prefill:
                assert self.waiting[0] is seq
                self.waiting.popleft()
            seq.append_token(token_id)
            if self.step_stats is not None:
                self.step_stats["output_tokens"] += 1
            if (not seq.ignore_eos and token_id == self.eos) or seq.num_completion_tokens == seq.max_tokens:
                seq.status = SequenceStatus.FINISHED
                self.block_manager.deallocate(seq)
                if not seq.is_prefill:
                    self.running.remove(seq)
            elif seq.is_prefill:
                if self.pd is None:
                    seq.status = SequenceStatus.RUNNING
                    self.running.append(seq)
                else:
                    self.pd.prefill.pending.append(seq)
