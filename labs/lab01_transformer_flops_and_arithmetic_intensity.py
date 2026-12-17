#!/usr/bin/env python3
"""Deterministic Zero-GPU Lab 01: Transformer FLOPs, Active MoE Params & Roofline Arithmetic Intensity."""
from __future__ import annotations


def _gemm_arithmetic_intensity(m: int, k: int, n: int, bytes_per_elem: int = 2) -> float:
    flops = 2.0 * m * k * n
    bytes_moved = float(bytes_per_elem) * (m * k + k * n + m * n)
    return flops / bytes_moved


def simulate() -> dict:
    # DeepSeekV3ModelArgs reference dimensions (raw-material/torchfeather/torchfeather/model/model_args.py)
    dim = 2048
    inter_dim = 10944
    n_layers = 27
    n_heads = 16
    head_dims = 128 + 64 + 128  # qk_nope + qk_rope + v_head = 320
    seq_len = 4096

    # Representative active parameter count (dense + active MoE) for FLOP accounting
    nparams_active_approx = 1_500_000_000
    linear_flops_per_tok = 6 * nparams_active_approx
    attn_flops_per_tok = 6 * n_layers * n_heads * head_dims * seq_len
    total_flops_per_tok = linear_flops_per_tok + attn_flops_per_tok

    # Hardware roofline: H100 SXM BF16 (989 TFLOP/s, 3.35 TB/s HBM)
    ridge_point = 989e12 / 3.35e12  # ~295.2 FLOP/byte

    ai_decode_bs1 = _gemm_arithmetic_intensity(m=1, k=dim, n=inter_dim)
    ai_decode_bs32 = _gemm_arithmetic_intensity(m=32, k=dim, n=inter_dim)
    ai_prefill_bs512 = _gemm_arithmetic_intensity(m=512, k=dim, n=inter_dim)
    ai_train_bs4096 = _gemm_arithmetic_intensity(m=4096, k=dim, n=inter_dim)

    return {
        "lab_id": "lab01_transformer_flops_and_arithmetic_intensity",
        "topic": "Model Architecture, Parameters & Arithmetic Intensity",
        "fundamental_limit": "waiting_or_movement",
        "metrics": {
            "linear_flops_per_token": linear_flops_per_tok,
            "attention_flops_per_token_4k": attn_flops_per_tok,
            "total_flops_per_token_4k": total_flops_per_tok,
            "h100_ridge_point_flops_per_byte": round(ridge_point, 2),
            "ai_decode_m1_flops_per_byte": round(ai_decode_bs1, 3),
            "ai_decode_m32_flops_per_byte": round(ai_decode_bs32, 2),
            "ai_prefill_m512_flops_per_byte": round(ai_prefill_bs512, 2),
            "ai_train_m4096_flops_per_byte": round(ai_train_bs4096, 2),
            "decode_m1_bound": "memory_bandwidth" if ai_decode_bs1 < ridge_point else "compute",
            "train_m4096_bound": "memory_bandwidth" if ai_train_bs4096 < ridge_point else "compute",
        },
        "takeaway": (
            f"At M=1 decode, arithmetic intensity is {ai_decode_bs1:.2f} FLOP/byte "
            f"(far below the {ridge_point:.1f} FLOP/byte ridge point), so the chip waits on HBM; "
            f"at M=4096 training/prefill, intensity reaches {ai_train_bs4096:.1f} FLOP/byte and saturates math units."
        ),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(simulate(), indent=2))
