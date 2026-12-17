#!/usr/bin/env python3
"""Deterministic Zero-GPU Lab 02: RoPE Relative-Position Invariance & YaRN NTK-by-Parts Scaling."""
from __future__ import annotations

import math


def _find_correction_dim(num_rotations: float, dim: int, base: float, max_seq_len: int) -> float:
    return dim * math.log(max_seq_len / (num_rotations * 2.0 * math.pi)) / (2.0 * math.log(base))


def _yarn_freqs(
    dim: int = 64,
    base: float = 10000.0,
    original_seq_len: int = 4096,
    max_seq_len: int = 16384,
    factor: float = 40.0,
    beta_fast: int = 32,
    beta_slow: int = 1,
) -> tuple[list[float], list[float], int, int]:
    base_freqs = [1.0 / (base ** (i / dim)) for i in range(0, dim, 2)]
    low = max(math.floor(_find_correction_dim(beta_fast, dim, base, original_seq_len)), 0)
    high = min(math.ceil(_find_correction_dim(beta_slow, dim, base, original_seq_len)), dim - 1)
    span = (high - low) if high != low else 0.001

    yarn_freqs = []
    for idx, f in enumerate(base_freqs):
        ramp = min(max((idx - low) / span, 0.0), 1.0)
        smooth = 1.0 - ramp
        yarn_freqs.append((f / factor) * (1.0 - smooth) + f * smooth)
    return base_freqs, yarn_freqs, low, high


def _rotate_dot(q: list[float], k: list[float], pos_m: int, pos_n: int, freqs: list[float]) -> float:
    total = 0.0
    for idx, f in enumerate(freqs):
        qm_ang = pos_m * f
        kn_ang = pos_n * f
        q0, q1 = q[2 * idx], q[2 * idx + 1]
        k0, k1 = k[2 * idx], k[2 * idx + 1]
        rq0 = q0 * math.cos(qm_ang) - q1 * math.sin(qm_ang)
        rq1 = q0 * math.sin(qm_ang) + q1 * math.cos(qm_ang)
        rk0 = k0 * math.cos(kn_ang) - k1 * math.sin(kn_ang)
        rk1 = k0 * math.sin(kn_ang) + k1 * math.cos(kn_ang)
        total += rq0 * rk0 + rq1 * rk1
    return total


def simulate() -> dict:
    dim = 64
    original_seq_len = 4096
    max_seq_len = 16384
    factor = 40.0
    base_freqs, yarn_freqs, low, high = _yarn_freqs(
        dim=dim,
        original_seq_len=original_seq_len,
        max_seq_len=max_seq_len,
        factor=factor,
    )

    q = [math.sin(i * 0.37 + 0.1) for i in range(dim)]
    k = [math.cos(i * 0.29 - 0.2) for i in range(dim)]
    dot_a = _rotate_dot(q, k, pos_m=1500, pos_n=1420, freqs=yarn_freqs)
    dot_b = _rotate_dot(q, k, pos_m=9500, pos_n=9420, freqs=yarn_freqs)
    rel_pos_error = abs(dot_a - dot_b)

    mscale = 0.1 * 1.0 * math.log(factor) + 1.0
    fast_band_ratio = yarn_freqs[0] / base_freqs[0]
    slow_band_ratio = yarn_freqs[-1] / base_freqs[-1]
    max_slow_phase_unscaled = max_seq_len * base_freqs[-1]
    max_slow_phase_yarn = max_seq_len * yarn_freqs[-1]
    orig_slow_phase = original_seq_len * base_freqs[-1]

    return {
        "lab_id": "lab02_rope_and_yarn_long_context_scaling",
        "topic": "RoPE & YaRN Long-Context Extension",
        "fundamental_limit": "boundary_constraint",
        "metrics": {
            "correction_low_idx": low,
            "correction_high_idx": high,
            "fast_band_scale_ratio": round(fast_band_ratio, 6),
            "slow_band_scale_ratio": round(slow_band_ratio, 6),
            "relative_position_invariance_error": rel_pos_error,
            "yarn_mscale": round(mscale, 4),
            "orig_slow_phase_rad": round(orig_slow_phase, 4),
            "unscaled_16k_slow_phase_rad": round(max_slow_phase_unscaled, 4),
            "yarn_16k_slow_phase_rad": round(max_slow_phase_yarn, 4),
        },
        "takeaway": (
            f"YaRN keeps fast bands at {fast_band_ratio:.1f}x while scaling slow bands to {slow_band_ratio:.3f}x, "
            f"keeping 16K slow-band phase ({max_slow_phase_yarn:.3f} rad) inside the 4K boundary ({orig_slow_phase:.3f} rad) "
            f"with relative-position error {rel_pos_error:.2e}."
        ),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(simulate(), indent=2))
