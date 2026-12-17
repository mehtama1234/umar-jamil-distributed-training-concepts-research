"""Lab 05: Deterministic Zero-GPU verification for Data Parallelism, FSDP & HSDP Sharding."""
from __future__ import annotations


def simulate() -> dict:
    # 7B parameter model in mixed-precision AdamW (16 bytes/param static state:
    # 2B BF16 param + 2B BF16 grad + 4B FP32 master + 4B m + 4B v)
    params = 7_000_000_000
    bytes_per_param_static = 16
    param_bytes_bf16 = params * 2
    static_total_gb = (params * bytes_per_param_static) / 1e9

    hbm_capacity_gb = 80.0
    nodes = 8
    gpus_per_node = 8
    world_size = nodes * gpus_per_node  # 64 GPUs

    nvlink_bw_gb_s = 900.0
    ib_bw_gb_s = 50.0

    # 1. Static memory per GPU
    ddp_mem_gb = static_total_gb
    fsdp_mem_gb = static_total_gb / world_size
    hsdp_mem_gb = static_total_gb / gpus_per_node  # sharded intra-node (8-way)

    # 2. Communication time per step (AllGather + ReduceScatter = 3 * param_bytes_bf16 for FSDP)
    # DDP: 2 * param_bytes_bf16 AllReduce over IB
    ddp_comm_ms = (2 * param_bytes_bf16 / 1e9) / ib_bw_gb_s * 1000.0
    # Pure 64-way FSDP: 3 * param_bytes_bf16 over slow inter-node IB
    fsdp_comm_ms = (3 * param_bytes_bf16 / 1e9) / ib_bw_gb_s * 1000.0
    # HSDP: 3 * param_bytes_bf16 intra-node over NVLink + 2 * (param_bytes_bf16 / 8) inter-node DP AllReduce over IB
    hsdp_intra_ms = (3 * param_bytes_bf16 / 1e9) / nvlink_bw_gb_s * 1000.0
    hsdp_inter_ms = (2 * (param_bytes_bf16 / gpus_per_node) / 1e9) / ib_bw_gb_s * 1000.0
    hsdp_comm_ms = hsdp_intra_ms + hsdp_inter_ms

    # 3. PP + FSDP reshard_after_forward interaction (4 microbatches)
    pp_microbatches = 4
    allgather_gb_reshard_true = pp_microbatches * (param_bytes_bf16 / 1e9)
    allgather_gb_reshard_false = 1 * (param_bytes_bf16 / 1e9)

    assert ddp_mem_gb > hbm_capacity_gb
    assert fsdp_mem_gb < hbm_capacity_gb
    assert hsdp_mem_gb < hbm_capacity_gb
    assert hsdp_comm_ms < fsdp_comm_ms

    return {
        "lab_id": "lab05",
        "topic": "Data Parallelism, FSDP & HSDP Sharding",
        "fundamental_limit": "waiting_or_movement",
        "metrics": {
            "ddp_static_gb": round(ddp_mem_gb, 2),
            "ddp_fits_80gb": ddp_mem_gb <= hbm_capacity_gb,
            "fsdp64_static_gb": round(fsdp_mem_gb, 2),
            "hsdp8x8_static_gb": round(hsdp_mem_gb, 2),
            "fsdp64_comm_ms": round(fsdp_comm_ms, 2),
            "hsdp8x8_comm_ms": round(hsdp_comm_ms, 2),
            "hsdp_vs_fsdp_comm_speedup": round(fsdp_comm_ms / hsdp_comm_ms, 2),
            "pp_allgather_gb_reshard_true": round(allgather_gb_reshard_true, 2),
            "pp_allgather_gb_reshard_false": round(allgather_gb_reshard_false, 2),
        },
        "takeaway": (
            f"DDP ({ddp_mem_gb:.1f} GB static state) OOMs on 80 GB GPUs; 64-way FSDP fits "
            f"({fsdp_mem_gb:.2f} GB) but pays {fsdp_comm_ms:.1f} ms of inter-node AllGather/ReduceScatter "
            f"waiting, whereas 8x8 HSDP fits ({hsdp_mem_gb:.1f} GB) and cuts communication to "
            f"{hsdp_comm_ms:.2f} ms ({fsdp_comm_ms / hsdp_comm_ms:.2f}x faster) by keeping FSDP inside NVLink."
        ),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(simulate(), indent=2))
