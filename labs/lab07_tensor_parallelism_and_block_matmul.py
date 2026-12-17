"""Lab 07: Deterministic Zero-GPU verification for Tensor Parallelism & Block Matrix Multiplication."""
from __future__ import annotations


def _matmul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    rows, inner, cols = len(a), len(a[0]), len(b[0])
    return [
        [sum(a[i][k] * b[k][j] for k in range(inner)) for j in range(cols)]
        for i in range(rows)
    ]


def _transpose(m: list[list[float]]) -> list[list[float]]:
    return [[m[r][c] for r in range(len(m))] for c in range(len(m[0]))]


def simulate() -> dict:
    # 1. Verify block matrix multiplication Q (4x4) @ K (4x8) -> 2x2 blocks
    q = [[float(r * 4 + c) for c in range(4)] for r in range(4)]
    k = [[float(r * 8 + c) for c in range(8)] for r in range(4)]
    ref_qk = _matmul(q, k)

    # Partition Q into 2x2 blocks and K into 2x2 blocks (2x4 grid)
    q_blocks = [[ [row[c*2:(c+1)*2] for row in q[r*2:(r+1)*2]] for c in range(2)] for r in range(2)]
    k_blocks = [[ [row[c*2:(c+1)*2] for row in k[r*2:(r+1)*2]] for c in range(4)] for r in range(2)]

    max_block_err = 0.0
    for i in range(2):
        for j in range(4):
            p0 = _matmul(q_blocks[i][0], k_blocks[0][j])
            p1 = _matmul(q_blocks[i][1], k_blocks[1][j])
            for r in range(2):
                for c in range(2):
                    err = abs((p0[r][c] + p1[r][c]) - ref_qk[i * 2 + r][j * 2 + c])
                    max_block_err = max(max_block_err, err)

    # 2. Verify Column-Parallel (W1 split by output rows) + Row-Parallel (W2 split by input cols)
    # X: (2, 4), W1: (6, 4) -> Y1 = X @ W1^T (2, 6), W2: (4, 6) -> Y2 = relu(Y1) @ W2^T (2, 4)
    x = [[0.5, -1.0, 2.0, 0.25], [-0.5, 1.5, -0.25, 1.0]]
    w1 = [[0.1 * ((i + 1) * (j + 1)) for j in range(4)] for i in range(6)]
    w2 = [[0.05 * ((i + 1) - (j % 3)) for j in range(6)] for i in range(4)]

    y1_ref = _matmul(x, _transpose(w1))
    act_ref = [[max(0.0, v) for v in row] for row in y1_ref]
    y2_ref = _matmul(act_ref, _transpose(w2))

    # TP=2: split W1 along output dim (3 rows each), W2 along input dim (3 cols each)
    partials = []
    for rank in range(2):
        w1_shard = w1[rank * 3 : (rank + 1) * 3]
        w2_shard = [row[rank * 3 : (rank + 1) * 3] for row in w2]
        y1_local = _matmul(x, _transpose(w1_shard))
        act_local = [[max(0.0, v) for v in row] for row in y1_local]
        partials.append(_matmul(act_local, _transpose(w2_shard)))

    max_tp_err = 0.0
    for r in range(2):
        for c in range(4):
            summed = partials[0][r][c] + partials[1][r][c]
            max_tp_err = max(max_tp_err, abs(summed - y2_ref[r][c]))

    # 3. Intra-node NVLink vs Inter-node IB per-layer collective latency
    # Activation tensor per layer: B=1, S=4096, H=4096, BF16 (2B) -> 33.55 MB
    act_bytes = 1 * 4096 * 4096 * 2
    nvlink_bw = 900e9
    ib_bw = 50e9
    # Ring AllReduce / (AllGather + ReduceScatter) transfers ~2 * (P-1)/P * act_bytes
    tp8_nvlink_ms = (2 * (7 / 8) * act_bytes / nvlink_bw) * 1000.0
    tp16_ib_ms = (2 * (15 / 16) * act_bytes / ib_bw) * 1000.0

    assert max_block_err == 0.0
    assert max_tp_err < 1e-12

    return {
        "lab_id": "lab07",
        "topic": "Tensor Parallelism & Block Matrix Multiplication",
        "fundamental_limit": "waiting_or_movement",
        "metrics": {
            "max_block_matmul_err": max_block_err,
            "max_tp_mlp_err": max_tp_err,
            "tp8_nvlink_layer_comm_ms": round(tp8_nvlink_ms, 4),
            "tp16_ib_layer_comm_ms": round(tp16_ib_ms, 4),
            "ib_vs_nvlink_slowdown": round(tp16_ib_ms / tp8_nvlink_ms, 2),
        },
        "takeaway": (
            "Column-parallel + row-parallel pairing matches monolithic matmul to 0.0 error "
            "with only one ReduceScatter+AllGather per block, but crossing InfiniBand (TP=16) "
            "slows every layer's collective wait by 19.29x versus intra-node NVLink (TP=8)."
        ),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(simulate(), indent=2))
