#!/usr/bin/env python3
"""Deterministic Zero-GPU Lab 04: Distributed Autograd, AllReduce Decomposition & Cross-Mesh Norm Clipping."""
from __future__ import annotations

import math


def _grad_linear(X: list[list[float]], W: list[list[float]], dY: list[list[float]]) -> list[list[float]]:
    # dW = X^T @ dY
    rows_x, cols_x = len(X), len(X[0])
    cols_w = len(W[0])
    dW = [[0.0 for _ in range(cols_w)] for _ in range(cols_x)]
    for i in range(rows_x):
        for p in range(cols_x):
            for j in range(cols_w):
                dW[p][j] += X[i][p] * dY[i][j]
    return dW


def simulate() -> dict:
    # 1. Verify DP AllReduce equivalence: 4 ranks each hold 2 samples of an 8-sample batch
    batch, in_dim, out_dim = 8, 4, 3
    n_ranks = 4
    X = [[math.sin(0.21 * i + 0.43 * j) for j in range(in_dim)] for i in range(batch)]
    W = [[math.cos(0.17 * i - 0.31 * j) for j in range(out_dim)] for i in range(in_dim)]
    dY = [[math.sin(0.13 * i + 0.29 * j) for j in range(out_dim)] for i in range(batch)]

    dW_single = _grad_linear(X, W, dY)

    # Distributed shards (sum of local gradients across P=4 ranks)
    dW_sum = [[0.0 for _ in range(out_dim)] for _ in range(in_dim)]
    shard = batch // n_ranks
    for r in range(n_ranks):
        s, e = r * shard, (r + 1) * shard
        dW_local = _grad_linear(X[s:e], W, dY[s:e])
        for i in range(in_dim):
            for j in range(out_dim):
                dW_sum[i][j] += dW_local[i][j]

    dp_grad_max_error = max(
        abs(dW_single[i][j] - dW_sum[i][j])
        for i in range(in_dim)
        for j in range(out_dim)
    )

    # 2. Collective traffic per rank for Ring AllReduce = ReduceScatter + AllGather
    payload_mb = 100.0
    reduce_scatter_mb = payload_mb * (n_ranks - 1) / n_ranks
    all_gather_mb = payload_mb * (n_ranks - 1) / n_ranks
    all_reduce_mb = reduce_scatter_mb + all_gather_mb

    # 3. Cross-mesh PP gradient norm clipping (local clip vs global all_reduce norm)
    stage0_grad, stage1_grad, max_norm = 3.0, 4.0, 2.5
    global_norm = math.sqrt(stage0_grad**2 + stage1_grad**2)  # 5.0
    global_scale = max_norm / global_norm  # 0.5
    local_scale_stage0 = min(1.0, max_norm / stage0_grad)  # 0.8333
    local_scale_stage1 = min(1.0, max_norm / stage1_grad)  # 0.625
    clip_scale_mismatch = abs(local_scale_stage0 - global_scale)

    return {
        "lab_id": "lab04_distributed_autograd_and_collectives",
        "topic": "Distributed Autograd, Process Groups & Collectives",
        "fundamental_limit": "information",
        "metrics": {
            "dp_allreduce_grad_max_error": dp_grad_max_error,
            "ring_allreduce_traffic_mb_per_rank": round(all_reduce_mb, 2),
            "global_pp_grad_norm": round(global_norm, 4),
            "global_clip_scale": round(global_scale, 4),
            "unreduced_stage0_clip_scale": round(local_scale_stage0, 4),
            "unreduced_stage1_clip_scale": round(local_scale_stage1, 4),
            "clip_scale_mismatch_without_pp_allreduce": round(clip_scale_mismatch, 4),
        },
        "takeaway": (
            f"Summing 4-rank partial gradients via ReduceScatter+AllGather ({all_reduce_mb:.1f} MB/rank) "
            f"matches single-chip autodiff to {dp_grad_max_error:.2e}; omitting pp_mesh AllReduce in "
            f"clip_grad_norm_ distorts stage 0 scaling from {global_scale:.3f} to {local_scale_stage0:.3f}."
        ),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(simulate(), indent=2))
