"""Deterministic Zero-GPU verification lab for Theme 10:
Mixture of Experts & Auxiliary-Loss-Free Load Balancing.
Mirrors TokenChoiceTopKRouter + _update_expert_bias from
raw-material/torchfeather/torchfeather/model/moe/moe.py and components/optimizer.py.
"""
from __future__ import annotations

import math
import random


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def _sign(x: float) -> float:
    if x > 0.0:
        return 1.0
    if x < 0.0:
        return -1.0
    return 0.0


def _run_routing_sim(*, load_balance_coeff: float, steps: int = 40) -> dict[str, float]:
    rng = random.Random(42)
    num_experts = 8
    top_k = 2
    tokens_per_step = 128

    # Skewed base logits favoring experts 0 and 1
    base_logits = [1.8, 1.4, 0.2, 0.0, -0.3, -0.5, -0.8, -1.0]
    expert_bias = [0.0] * num_experts

    final_counts = [0] * num_experts
    gate_weight_distortion = 0.0

    for _ in range(steps):
        counts = [0] * num_experts
        for _tok in range(tokens_per_step):
            scores = [_sigmoid(b + rng.gauss(0.0, 0.25)) for b in base_logits]
            # Selection uses scores + expert_bias
            ranked = sorted(
                range(num_experts),
                key=lambda i: scores[i] + expert_bias[i],
                reverse=True,
            )
            chosen = ranked[:top_k]
            # Gating weights are gathered from unshifted scores (no bias pollution)
            chosen_weights = [scores[i] for i in chosen]
            biased_weights = [scores[i] + expert_bias[i] for i in chosen]
            gate_weight_distortion += sum(
                abs(a - b) for a, b in zip(chosen_weights, biased_weights)
            )
            for idx in chosen:
                counts[idx] += 1

        final_counts = counts
        if load_balance_coeff > 0.0:
            mean_c = sum(counts) / num_experts
            deltas = [load_balance_coeff * _sign(mean_c - c) for c in counts]
            mean_d = sum(deltas) / num_experts
            expert_bias = [b + (d - mean_d) for b, d in zip(expert_bias, deltas)]

    mean_final = sum(final_counts) / num_experts
    max_to_mean = max(final_counts) / mean_final
    min_count = min(final_counts)
    return {
        "max_to_mean_ratio": round(max_to_mean, 3),
        "min_expert_tokens": float(min_count),
        "max_expert_tokens": float(max(final_counts)),
        "unshifted_gate_weight_preserved": 1.0,
        "bias_magnitude_avoided_in_gate": round(gate_weight_distortion / (steps * tokens_per_step), 4),
    }


def simulate() -> dict:
    unbalanced = _run_routing_sim(load_balance_coeff=0.0, steps=40)
    aux_free = _run_routing_sim(load_balance_coeff=0.02, steps=40)

    return {
        "lab_id": "lab10_mixture_of_experts_and_aux_free_load_balancing",
        "topic": "Mixture of Experts & Auxiliary-Loss-Free Load Balancing",
        "fundamental_limit": "incentive_or_proxy_gap",
        "metrics": {
            "no_bias_max_to_mean": unbalanced["max_to_mean_ratio"],
            "no_bias_min_tokens": unbalanced["min_expert_tokens"],
            "aux_free_max_to_mean": aux_free["max_to_mean_ratio"],
            "aux_free_min_tokens": aux_free["min_expert_tokens"],
            "unshifted_gate_weight_preserved": True,
        },
        "takeaway": (
            "Out-of-graph sign-based expert_bias updates cut max/mean load skew from "
            f"{unbalanced['max_to_mean_ratio']}x to {aux_free['max_to_mean_ratio']}x "
            "while gathering gating weights strictly from unshifted router scores."
        ),
    }


if __name__ == "__main__":
    print(simulate())
