#!/usr/bin/env python3
"""Deterministic Zero-GPU Lab 03: MLA Weight Absorption Equivalence vs. Laga Training Memory Trap."""
from __future__ import annotations

import math


def _matmul(A: list[list[float]], B: list[list[float]]) -> list[list[float]]:
    m, k, n = len(A), len(A[0]), len(B[0])
    return [[sum(A[i][p] * B[p][j] for p in range(k)) for j in range(n)] for i in range(m)]


def _transpose(A: list[list[float]]) -> list[list[float]]:
    return [[A[r][c] for r in range(len(A))] for c in range(len(A[0]))]


def _softmax_rows(M: list[list[float]]) -> list[list[float]]:
    out = []
    for row in M:
        mx = max(row)
        exps = [math.exp(v - mx) for v in row]
        s = sum(exps)
        out.append([e / s for e in exps])
    return out


def simulate() -> dict:
    # Small deterministic single-head verification of algebraic absorption:
    # Explicit: Q = X @ Wq, K = c_KV @ Wuk^T, V = c_KV @ Wuv^T, out = softmax(Q @ K^T / s) @ V @ Wo
    # Absorbed: Q_abs = X @ (Wq @ Wuk), out = (softmax(Q_abs @ c_KV^T / s) @ c_KV) @ (Wuv^T @ Wo)
    seq_len, dim, kv_rank, d_qk, d_v = 4, 6, 3, 4, 4
    X = [[math.sin(0.3 * i + 0.7 * j) for j in range(dim)] for i in range(seq_len)]
    c_KV = [[math.cos(0.5 * i - 0.2 * j) for j in range(kv_rank)] for i in range(seq_len)]
    Wq = [[math.sin(0.11 * i + 0.19 * j) for j in range(d_qk)] for i in range(dim)]
    Wuk = [[math.cos(0.23 * i + 0.13 * j) for j in range(d_qk)] for i in range(kv_rank)]  # [kv_rank, d_qk]
    Wuv = [[math.sin(0.17 * i - 0.29 * j) for j in range(d_v)] for i in range(kv_rank)]  # [kv_rank, d_v]
    Wo = [[math.cos(0.31 * i + 0.07 * j) for j in range(dim)] for i in range(d_v)]

    scale = 1.0 / math.sqrt(d_qk)

    # 1. Explicit path
    Q_exp = _matmul(X, Wq)
    K_exp = _matmul(c_KV, Wuk)
    V_exp = _matmul(c_KV, Wuv)
    scores_exp = [[v * scale for v in row] for row in _matmul(Q_exp, _transpose(K_exp))]
    out_exp = _matmul(_matmul(_softmax_rows(scores_exp), V_exp), Wo)

    # 2. Absorbed path
    Wq_abs = _matmul(Wq, _transpose(Wuk))  # [dim, kv_rank]
    Wo_abs = _matmul(Wuv, Wo)  # [kv_rank, dim]
    Q_abs = _matmul(X, Wq_abs)
    scores_abs = [[v * scale for v in row] for row in _matmul(Q_abs, _transpose(c_KV))]
    out_abs = _matmul(_matmul(_softmax_rows(scores_abs), c_KV), Wo_abs)

    max_diff = max(
        abs(out_exp[i][j] - out_abs[i][j])
        for i in range(seq_len)
        for j in range(dim)
    )

    # DeepSeek-V3 scale memory comparison (n_heads=128, d_head=128, kv_lora_rank=512, qk_rope=64)
    n_heads_v3, d_head_v3, kv_rank_v3, rope_v3 = 128, 128, 512, 64
    mha_kv_scalars_per_tok = n_heads_v3 * (d_head_v3 + d_head_v3)
    mla_kv_scalars_per_tok = kv_rank_v3 + rope_v3
    kv_cache_compression = mha_kv_scalars_per_tok / mla_kv_scalars_per_tok

    # Training activation width per head: explicit stores d_head (128), absorbed stores kv_lora_rank (512)
    absorbed_vs_explicit_head_width = kv_rank_v3 / d_head_v3

    return {
        "lab_id": "lab03_multi_head_latent_attention_and_weight_absorption",
        "topic": "Multi-Head Latent Attention (MLA), Decoupled RoPE & Weight Absorption",
        "fundamental_limit": "waiting_or_movement",
        "metrics": {
            "absorption_equivalence_max_error": max_diff,
            "mha_kv_scalars_per_token_v3": mha_kv_scalars_per_tok,
            "mla_kv_scalars_per_token_v3": mla_kv_scalars_per_tok,
            "decode_kv_cache_compression_ratio": round(kv_cache_compression, 2),
            "absorbed_vs_explicit_train_head_width_ratio": round(absorbed_vs_explicit_head_width, 2),
        },
        "takeaway": (
            f"Absorbed MLA matches explicit MLA to {max_diff:.2e} error and cuts decode KV cache "
            f"{kv_cache_compression:.1f}x ({mha_kv_scalars_per_tok} -> {mla_kv_scalars_per_tok} scalars/tok), "
            f"but inflates per-head training intermediates {absorbed_vs_explicit_head_width:.1f}x (512 vs 128)."
        ),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(simulate(), indent=2))
