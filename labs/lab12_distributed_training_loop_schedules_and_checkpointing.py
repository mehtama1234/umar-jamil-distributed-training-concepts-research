"""Deterministic Zero-GPU verification lab for Theme 12:
Distributed Training Loop, Optimizers, LR Schedules & Checkpointing.
Mirrors linear_warmup_stable_decay (lr_scheduler.py), global valid token
normalization (train.py), and async DCP checkpointing (checkpoint.py).
"""
from __future__ import annotations

import math


def wsd_lr_factor(
    current_step: int,
    *,
    training_steps: int,
    warmup_steps: int,
    decay_ratio: float,
    decay_type: str = "cosine",
    min_lr_factor: float = 0.1,
) -> float:
    decay_steps = round(training_steps * decay_ratio)
    stable_steps = training_steps + 1 - warmup_steps - decay_steps
    warmup_stable_steps = warmup_steps + stable_steps

    if current_step < warmup_steps:
        return float((current_step + 1) / warmup_steps)
    if current_step < warmup_stable_steps:
        return 1.0
    progress = float((current_step + 1) - warmup_stable_steps) / decay_steps
    if decay_type == "linear":
        adj = 1.0 - progress
    elif decay_type == "sqrt":
        adj = 1.0 - math.sqrt(progress)
    elif decay_type == "cosine":
        adj = 0.5 * (1.0 + math.cos(math.pi * progress))
    else:
        raise ValueError(decay_type)
    return min_lr_factor + (1.0 - min_lr_factor) * adj


def simulate() -> dict:
    # 1. WSD schedule check
    lr_warmup_mid = wsd_lr_factor(49, training_steps=1000, warmup_steps=100, decay_ratio=0.2)
    lr_stable_mid = wsd_lr_factor(500, training_steps=1000, warmup_steps=100, decay_ratio=0.2)
    lr_final = wsd_lr_factor(999, training_steps=1000, warmup_steps=100, decay_ratio=0.2)

    # 2. Global valid token normalization equivalence: non-PP vs PP
    # Two microbatches with unequal valid tokens (e.g., padding)
    microbatch_raw_grads = [120.0, 80.0]
    global_valid_tokens = 400.0
    non_pp_grad = sum(g / global_valid_tokens for g in microbatch_raw_grads)
    pp_grad = sum(microbatch_raw_grads) / global_valid_tokens
    grad_norm_diff = abs(non_pp_grad - pp_grad)

    # 3. Sync vs Async checkpointing overhead over 10,000 steps (save every 500 steps)
    num_saves = 10000 // 500
    step_time_s = 1.2
    sync_ckpt_stall_s = 45.0
    async_d2h_stall_s = 0.8
    total_compute_s = 10000 * step_time_s
    sync_overhead_pct = round((num_saves * sync_ckpt_stall_s) / total_compute_s * 100.0, 2)
    async_overhead_pct = round((num_saves * async_d2h_stall_s) / total_compute_s * 100.0, 2)

    return {
        "lab_id": "lab12_distributed_training_loop_schedules_and_checkpointing",
        "topic": "Distributed Training Loop, Optimizers, LR Schedules & Checkpointing",
        "fundamental_limit": "feedback_or_delay",
        "metrics": {
            "wsd_warmup_step49": round(lr_warmup_mid, 3),
            "wsd_stable_step500": round(lr_stable_mid, 3),
            "wsd_final_step999": round(lr_final, 3),
            "pp_vs_non_pp_grad_diff": grad_norm_diff,
            "sync_ckpt_overhead_pct": sync_overhead_pct,
            "async_ckpt_overhead_pct": async_overhead_pct,
        },
        "takeaway": (
            f"WSD holds LR at 1.0 during stable steps before decaying to {round(lr_final, 3)}, "
            f"PP post-step token division matches non-PP pre-backward division (diff={grad_norm_diff}), "
            f"and async DCP cuts checkpoint stall overhead from {sync_overhead_pct}% to {async_overhead_pct}%."
        ),
    }


if __name__ == "__main__":
    print(simulate())
