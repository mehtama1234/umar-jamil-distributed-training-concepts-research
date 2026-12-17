"""Deterministic Zero-GPU verification lab for Theme 11:
Expert Parallelism, All-to-All Dispatch & Expert Tensor Parallelism.
Reproduces the exact 4-rank, 12-expert worked example from
raw-material/torchfeather/torchfeather/distributed/expert_parallel.py
and model/moe/utils.py (TOKEN_GROUP_ALIGN_SIZE_M = 8).
"""
from __future__ import annotations

TOKEN_GROUP_ALIGN_SIZE_M = 8


def _round_up(val: int, align: int) -> int:
    return ((val + align - 1) // align) * align


def simulate() -> dict:
    ep_degree = 4
    num_local_experts = 3
    # Exact local histograms from expert_parallel.py lines 99, 106, 113, 120
    local_histograms = [
        [2, 3, 3, 2, 3, 3, 3, 4, 3, 2, 2, 2],  # rank 0
        [2, 2, 2, 3, 3, 2, 3, 3, 3, 4, 3, 2],  # rank 1
        [3, 2, 2, 2, 2, 3, 3, 2, 3, 3, 3, 4],  # rank 2
        [3, 4, 3, 2, 2, 2, 2, 3, 3, 2, 3, 3],  # rank 3
    ]

    # input_splits[src][dst] = tokens rank src sends to rank dst
    input_splits = [
        [
            sum(local_histograms[src][dst * num_local_experts : (dst + 1) * num_local_experts])
            for dst in range(ep_degree)
        ]
        for src in range(ep_degree)
    ]

    # Metadata all-to-all transposes source/destination ownership
    received_tokens_per_rank = [
        sum(input_splits[src][dst] for src in range(ep_degree))
        for dst in range(ep_degree)
    ]

    # Local expert counts on each rank after _permute, padded to TOKEN_GROUP_ALIGN_SIZE_M=8
    padded_rows_per_rank = []
    for dst in range(ep_degree):
        expert_counts = [
            sum(local_histograms[src][dst * num_local_experts + e] for src in range(ep_degree))
            for e in range(num_local_experts)
        ]
        padded_rows_per_rank.append(
            sum(_round_up(c, TOKEN_GROUP_ALIGN_SIZE_M) for c in expert_counts)
        )

    mean_received = sum(received_tokens_per_rank) / ep_degree
    max_received = max(received_tokens_per_rank)
    skew_overhead_pct = round(((max_received - mean_received) / mean_received) * 100.0, 2)
    rank0_padding_overhead_pct = round(
        ((padded_rows_per_rank[0] - received_tokens_per_rank[0]) / received_tokens_per_rank[0])
        * 100.0,
        2,
    )

    return {
        "lab_id": "lab11_expert_parallelism_all_to_all_and_etp",
        "topic": "Expert Parallelism, All-to-All Dispatch & Expert Tensor Parallelism",
        "fundamental_limit": "waiting_or_movement",
        "metrics": {
            "rank0_input_splits": input_splits[0],
            "received_tokens_per_rank": received_tokens_per_rank,
            "straggler_max_tokens": max_received,
            "mean_tokens_per_rank": mean_received,
            "skew_straggler_overhead_pct": skew_overhead_pct,
            "rank0_aligned_gemm_rows": padded_rows_per_rank[0],
            "rank0_align8_padding_overhead_pct": rank0_padding_overhead_pct,
        },
        "takeaway": (
            f"Even with 32 tokens sent per rank, routing skew forces rank 2 to process "
            f"{max_received} tokens ({skew_overhead_pct}% above mean) and align-8 padding "
            f"expands rank 0 from {received_tokens_per_rank[0]} to {padded_rows_per_rank[0]} GEMM rows."
        ),
    }


if __name__ == "__main__":
    print(simulate())
