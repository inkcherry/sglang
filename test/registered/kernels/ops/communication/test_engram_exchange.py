"""Engram DP-attention lookup through the peer exchange
(srt/layers/communication/engram_exchange.py), four ranks: every lookup, eager and replayed from a CUDA graph, is bitwise equal to a gather from
the whole table, for equal, unequal and empty per-rank batches, and
across the wrap of the exchange number."""

import glob
import multiprocessing
import os
import socket
import tempfile
import time
import unittest

import torch
import torch.distributed as dist

from sglang.srt.utils import is_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=120, stage="base-c", runner_config="large-8-gpu-amd-mi35x")

WORLD_SIZE = 4
N_COLS = 24
DIM = 256
BLOCK = 32
ROWS_PER_COL = 512
MAX_ROWS = 4096
# Per-rank token counts of consecutive lookups: equal, unequal, empty ranks, all empty
# but one, and the decode sizes of concurrency 64 on four ranks.
SIZES = [
    [4, 4, 4, 4],
    [1, 37, 0, 256],
    [0, 0, 0, 5],
    [MAX_ROWS, 1, 0, 96],
    [16, 16, 16, 16],
    [96, 96, 96, 96],
]
GRAPH_TOKENS = 96
# Lookups across the wrap of the exchange number (2**32 - 3 .. 1). Each reads only words
# the cases above rewrote after exchange 1, so none can pass for the current one early.
WRAP_SIZES = [[3, 0, 16, 96], [96, 96, 96, 96], [1, 1, 1, 1], [16, 0, 5, 96]]


def _mori_cco_available() -> bool:
    try:
        import mori.cco  # noqa: F401
        from mori.ops.dispatch_combine_v2.symm_arena import SymmArena  # noqa: F401
    except ImportError:
        return False
    return True


def _get_open_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("", 0))
        return sock.getsockname()[1]


def _ids(seed: int, rank: int, tokens: int, device) -> torch.Tensor:
    generator = torch.Generator().manual_seed(1000003 * seed + rank)
    column_base = torch.arange(N_COLS, dtype=torch.int64) * ROWS_PER_COL
    ids = torch.randint(0, ROWS_PER_COL, (tokens, N_COLS), generator=generator)
    return (ids + column_base).to(device)


def _same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    return torch.equal(
        a.contiguous().view(torch.int16), b.contiguous().view(torch.int16)
    )


def _run(rank: int, port: int, cache_root: str) -> None:
    # One Triton cache a rank, so the compiled variants of each kernel can be counted.
    os.environ["TRITON_CACHE_DIR"] = os.path.join(cache_root, f"rank{rank}")
    from sglang.kernels.ops.embeddings.engram_gather import engram_gather
    from sglang.srt.layers.communication.engram_exchange import (
        EngramPeerExchange,
        TableShard,
    )

    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=WORLD_SIZE,
    )
    try:
        generator = torch.Generator().manual_seed(0)
        rows = N_COLS * ROWS_PER_COL
        weight = (torch.randn(rows, DIM, generator=generator) * 0.5).to(
            torch.float8_e4m3fn
        )
        scale = torch.randint(115, 125, (rows, DIM // BLOCK), generator=generator)
        weight, scale = weight.to(device), scale.to(torch.uint8).to(device)
        cols_per_rank = N_COLS // WORLD_SIZE
        row_lo = rank * cols_per_rank * ROWS_PER_COL
        row_hi = row_lo + cols_per_rank * ROWS_PER_COL
        shard = TableShard(
            weight_ptr=weight.data_ptr() + row_lo * DIM,
            scale_ptr=scale.data_ptr() + row_lo * (DIM // BLOCK),
            row_lo=row_lo,
            row_hi=row_hi,
            dim=DIM,
            block_size=BLOCK,
        )

        def broadcast(obj):
            box = [obj]
            dist.broadcast_object_list(box, src=0)
            return box[0]

        def reference(ids):
            out = torch.empty(ids.numel(), DIM, dtype=torch.bfloat16, device=device)
            engram_gather(
                weight.data_ptr(), scale.data_ptr(), ids.reshape(-1), out, DIM, BLOCK
            )
            return out.view(ids.shape[0], N_COLS, DIM)

        # A lost peer word gives up in seconds and raises in check() instead of hanging.
        exchange = EngramPeerExchange(
            rank=rank,
            world=WORLD_SIZE,
            broadcast=broadcast,
            max_rows=MAX_ROWS,
            n_cols=N_COLS,
            dim=DIM,
            max_spins=1 << 24,
        )
        for seed, sizes in enumerate(SIZES):
            ids = _ids(seed, rank, sizes[rank], device)
            got = exchange.lookup(ids, sizes=sizes, shard=shard)
            torch.cuda.synchronize()
            exchange.check()
            assert _same_bits(got, reference(ids)), (rank, sizes)

        # Exchange numbers are 32 bits in the LL words and skip 0, the zeroed window.
        exchange._ctrl[0] = 2**32 - 3
        torch.cuda.synchronize()
        dist.barrier()
        for seed, sizes in enumerate(WRAP_SIZES, start=50):
            ids = _ids(seed, rank, sizes[rank], device)
            got = exchange.lookup(ids, sizes=sizes, shard=shard)
            torch.cuda.synchronize()
            exchange.check()
            assert _same_bits(got, reference(ids)), (rank, "wrap", sizes)
        assert int(exchange._ctrl[0]) == 2, int(exchange._ctrl[0])

        sizes = [GRAPH_TOKENS] * WORLD_SIZE
        ids = _ids(len(SIZES), rank, GRAPH_TOKENS, device)
        sink = torch.empty(
            GRAPH_TOKENS, N_COLS, DIM, dtype=torch.bfloat16, device=device
        )
        sink.copy_(exchange.lookup(ids, sizes=sizes, shard=shard))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            sink.copy_(exchange.lookup(ids, sizes=sizes, shard=shard))
        for replay in range(3):
            # The exchange number lives on the device, so every replay is a new exchange.
            ids.copy_(_ids(100 + replay, rank, GRAPH_TOKENS, device))
            graph.replay()
            torch.cuda.synchronize()
            exchange.check()
            assert _same_bits(sink, reference(ids)), (rank, replay)

        # Batch sizes are runtime arguments: a size-dependent constexpr would build a
        # kernel per size, stalling the rank on every new prefill size in a server.
        cache = os.environ["TRITON_CACHE_DIR"]
        for kernel, expected in (("publish", 1), ("gather", 1), ("unpack", 1)):
            name = f"_engram_exchange_{kernel}_kernel"
            variants = glob.glob(os.path.join(cache, "*", f"{name}.json"))
            assert len(variants) == expected, (rank, name, len(variants))
        dist.barrier()
    finally:
        dist.destroy_process_group()


class TestEngramExchange(CustomTestCase):
    @unittest.skipUnless(
        is_hip() and torch.cuda.device_count() >= WORLD_SIZE and _mori_cco_available(),
        "needs four ROCm GPUs and MORI cco",
    )
    def test_lookup_matches_whole_table_gather(self):
        port = _get_open_port()
        context = multiprocessing.get_context("spawn")
        with tempfile.TemporaryDirectory() as cache_root:
            processes = [
                context.Process(target=_run, args=(rank, port, cache_root))
                for rank in range(WORLD_SIZE)
            ]
            for process in processes:
                process.start()
            deadline = time.monotonic() + 600
            for process in processes:
                process.join(max(0, deadline - time.monotonic()))
            if any(process.is_alive() for process in processes):
                for process in processes:
                    if process.is_alive():
                        process.terminate()
                        process.join()
                self.fail("engram exchange test timed out")
        for rank, process in enumerate(processes):
            self.assertEqual(process.exitcode, 0, f"rank {rank} failed")


if __name__ == "__main__":
    unittest.main()
