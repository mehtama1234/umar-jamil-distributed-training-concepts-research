"""Deterministic Zero-GPU verification lab for Theme 09:
Device Meshes & Multi-Dimensional Parallelism Composition.
Mirrors invariants from raw-material/torchfeather/torchfeather/distributed/parallel_dims.py
and torchfeather/model/parallelize.py.
"""
from __future__ import annotations


def validate_parallel_dims(
    *,
    dp_replicate: int,
    dp_shard: int,
    cp: int,
    tp: int,
    pp: int,
    ep: int,
    etp: int,
    world_size: int,
    seq_len: int,
    n_heads: int,
) -> dict[str, int | bool]:
    if dp_shard < 0:
        dp_shard = world_size // (dp_replicate * cp * tp * pp)
    assert dp_replicate * dp_shard * cp * tp * pp == world_size, "world_size mismatch"
    if ep > 1:
        assert etp in (1, tp), "etp must be 1 or tp"
        if etp == tp:
            assert ep % cp == 0 and (dp_shard * cp) % ep == 0
        else:
            assert ep % (cp * tp) == 0 and (dp_shard * cp * tp) % ep == 0

    batch = dp_replicate * dp_shard
    fsdp = dp_shard * cp
    efsdp = (fsdp * tp) // (etp * ep)
    seq_len_divisor = tp * (cp * 2)
    assert seq_len % seq_len_divisor == 0, "seq_len must divide by tp * 2 * cp"
    assert n_heads % tp == 0, "n_heads must divide by tp"

    return {
        "world_size": world_size,
        "batch_degree": batch,
        "fsdp_degree": fsdp,
        "efsdp_degree": efsdp,
        "seq_len_divisor": seq_len_divisor,
        "sparse_product_matches": (dp_shard * cp * tp) == (efsdp * ep * etp),
    }


def simulate() -> dict:
    # 64-GPU cluster: pp=2, dp_replicate=2, dp_shard=2, cp=2, tp=4
    cfg_etp1 = validate_parallel_dims(
        dp_replicate=2,
        dp_shard=-1,
        cp=2,
        tp=4,
        pp=2,
        ep=8,
        etp=1,
        world_size=64,
        seq_len=4096,
        n_heads=32,
    )
    cfg_etp4 = validate_parallel_dims(
        dp_replicate=2,
        dp_shard=-1,
        cp=2,
        tp=4,
        pp=2,
        ep=4,
        etp=4,
        world_size=64,
        seq_len=4096,
        n_heads=32,
    )

    ragged_seq_rejected = False
    try:
        validate_parallel_dims(
            dp_replicate=2,
            dp_shard=2,
            cp=2,
            tp=4,
            pp=2,
            ep=8,
            etp=1,
            world_size=64,
            seq_len=4090,
            n_heads=32,
        )
    except AssertionError:
        ragged_seq_rejected = True

    return {
        "lab_id": "lab09_device_meshes_and_5d_parallelism_composition",
        "topic": "Device Meshes & Multi-Dimensional Parallelism Composition",
        "fundamental_limit": "boundary_constraint",
        "metrics": {
            "world_size": cfg_etp1["world_size"],
            "dense_fsdp_degree": cfg_etp1["fsdp_degree"],
            "seq_len_divisor": cfg_etp1["seq_len_divisor"],
            "etp1_efsdp_degree": cfg_etp1["efsdp_degree"],
            "etp4_efsdp_degree": cfg_etp4["efsdp_degree"],
            "sparse_product_invariant_ok": bool(
                cfg_etp1["sparse_product_matches"] and cfg_etp4["sparse_product_matches"]
            ),
            "ragged_seq_rejected": ragged_seq_rejected,
        },
        "takeaway": (
            "5D DeviceMesh composition preserves dp_shard * cp * tp == efsdp * ep * etp "
            "while enforcing exact divisibility boundaries (seq_len % (tp * 2 * cp) == 0, n_heads % tp == 0)."
        ),
    }


if __name__ == "__main__":
    print(simulate())
