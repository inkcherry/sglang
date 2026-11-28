"""Engram lookup across DP-attention ranks without a collective.

With per-rank table shards every rank owns `cols_per_rank` hash columns, and under
DP attention every rank has its own tokens. The collective path gathers all ranks'
ids, lets every rank look up its columns of every token into a zero-filled global
buffer, and reduce-scatters it: two library collectives a layer, and 3/4 of the
bytes are zeros.

Here the ranks exchange through one MORI cco symmetric window instead, in three
launches of LL words, which need no fence (see
`kernels/ops/communication/engram_exchange.py`): a rank pushes each owner its ids of
the owner's columns; every owner looks them up with the arithmetic of
`engram_gather` and pushes the rows into the requester's slot; the requester waits
for them and unpacks them. The rows are the bytes the collective path returns.

Every rank must call `lookup` the same number of times with the same `sizes`.
"""

import logging
from typing import Callable, Optional

import torch

from sglang.kernels.ops.communication import engram_exchange as kernels
from sglang.kernels.ops.communication.engram_exchange import TableShard, WindowLayout

logger = logging.getLogger(__name__)

__all__ = ["EngramPeerExchange", "TableShard", "get_peer_exchange"]

# One rank's address space in the cco flat mapping; the window is far smaller.
_PER_RANK_VMM = 4 << 30
# A wait gives up after this many polls, records the exchange in the error word
# and lets the stream go on; `check` then raises. Arbitrary: tens of seconds,
# far above the skew of ranks within one forward step.
_MAX_SPINS = 1 << 27


class EngramPeerExchange:
    def __init__(
        self,
        *,
        rank: int,
        world: int,
        broadcast: Callable[[object], object],
        max_rows: int,
        n_cols: int,
        dim: int,
        max_spins: int = _MAX_SPINS,
    ):
        """Collective. `broadcast(obj)` returns rank 0's `obj` on every rank;
        `max_rows` bounds one rank's tokens in a lookup."""
        assert n_cols % world == 0, (n_cols, world)
        self.rank, self.world, self.max_rows = rank, world, max_rows
        self.n_cols, self.dim = n_cols, dim
        self._max_spins = max_spins
        self._layout, self._ll_rows = self._open_window(broadcast)
        self._out = torch.empty(
            max_rows * n_cols, dim, dtype=torch.bfloat16, device="cuda"
        )
        self._ctrl = torch.zeros(kernels.CTRL_WORDS, dtype=torch.int64, device="cuda")
        self._ctrl[kernels.SEQ] = 1
        # Host memory the kernels write when a wait gives up: readable without a
        # device sync, so every eager lookup checks it.
        self._err = torch.zeros(1, dtype=torch.int64, pin_memory=True)
        self._arena.zero()
        torch.cuda.synchronize()
        self._comm.barrier()
        logger.info(
            "engram peer exchange: rank %d of %d, %d rows a rank, window %.0f MiB",
            rank,
            world,
            max_rows,
            self._arena.total_bytes / 2**20,
        )

    def _open_window(
        self, broadcast: Callable[[object], object]
    ) -> tuple[WindowLayout, torch.Tensor]:
        """Collective: the cco communicator and the symmetric window of the ranks.
        Returns the window layout and this rank's `rows` region as int64 LL words."""
        try:
            import mori.cco.cco as cco_raw
            from mori.cco import Communicator
            from mori.ops.dispatch_combine_v2.symm_arena import SymmArena
            from mori.tensor_utils import from_gpu_ptr
        except ImportError as exc:
            raise ImportError(
                "Engram lookup 'peer_exchange' needs a MORI build with cco and "
                "dispatch_combine_v2.symm_arena"
            ) from exc

        rank, world = self.rank, self.world
        uid = broadcast(Communicator.get_unique_id() if rank == 0 else None)
        self._comm = Communicator.init(world, rank, uid, per_rank_vmm=_PER_RANK_VMM)
        rows = self.max_rows * self.n_cols
        # LL words (int64): ids one a row, rows two bf16 a word.
        self._arena = SymmArena(
            self._comm, [("ids", rows * 8), ("rows", rows * self.dim * 4)]
        )
        requirements = cco_raw.DevCommRequirements()
        requirements.gda_connection_type = cco_raw.GDA_CONNECTION_NONE
        self._dev = self._comm.create_dev_comm(requirements)
        if self._dev.lsa_size != world or self._dev.lsa_rank != rank:
            raise RuntimeError(
                f"engram peer exchange needs all {world} ranks in one load/store team "
                f"in tp order, got rank {self._dev.lsa_rank} of {self._dev.lsa_size}"
            )
        ids_off, rows_off = self._arena.offset("ids"), self._arena.offset("rows")
        base = self._arena.local_ptr("ids") - ids_off
        assert self._arena.local_ptr("rows") == base + rows_off
        layout = WindowLayout(
            base=base,
            stride=self._dev.per_rank_size,
            ids_off=ids_off,
            rows_off=rows_off,
            rank=rank,
            world=world,
            cols_per_rank=self.n_cols // world,
            n_cols=self.n_cols,
            max_rows=self.max_rows,
        )
        ll_rows = from_gpu_ptr(base + rows_off, (rows * self.dim // 2,), torch.int64)
        return layout, ll_rows

    def lookup(
        self, indices: torch.Tensor, sizes: list[int], shard: TableShard
    ) -> torch.Tensor:
        """indices [n, n_cols] int64 ids of this rank's tokens (n <= sizes[rank]),
        looked up in every rank's `shard`. Returns [n, n_cols, dim] bf16, valid until
        the next lookup."""
        n, mine = indices.shape[0], sizes[self.rank]
        assert n <= mine and max(sizes) <= self.max_rows, (n, sizes, self.max_rows)
        assert indices.dtype == torch.int64 and indices.is_contiguous()
        if not torch.cuda.is_current_stream_capturing():
            self.check()
        err_addr = self._err.data_ptr()
        kernels.publish(
            layout=self._layout, ctrl=self._ctrl, idx=indices, n=n, mine=mine
        )
        kernels.gather(
            layout=self._layout,
            ctrl=self._ctrl,
            err_addr=err_addr,
            shard=shard,
            sizes=sizes,
            max_spins=self._max_spins,
        )
        out = self._out[: n * self.n_cols]
        kernels.unpack(
            ctrl=self._ctrl,
            err_addr=err_addr,
            ll=self._ll_rows,
            out=out,
            words=out.numel() // 2,
            max_spins=self._max_spins,
        )
        return out.view(n, self.n_cols, self.dim)

    def check(self) -> None:
        """Raise if a wait of an earlier lookup on this rank gave up (a rank left the
        exchange). Reads host memory, no device sync."""
        failed = int(self._err.item())
        if failed:
            raise RuntimeError(
                f"engram peer exchange: rank {self.rank} gave up waiting for the "
                f"other ranks in exchange {failed}"
            )


_exchange: Optional[EngramPeerExchange] = None


def get_peer_exchange(
    *,
    rank: int,
    world: int,
    broadcast: Callable[[object], object],
    max_rows: int,
    n_cols: int,
    dim: int,
) -> EngramPeerExchange:
    """The process's exchange, created on the first call (collective); every Engram
    layer of the model shares it."""
    global _exchange
    if _exchange is None:
        _exchange = EngramPeerExchange(
            rank=rank,
            world=world,
            broadcast=broadcast,
            max_rows=max_rows,
            n_cols=n_cols,
            dim=dim,
        )
    have = (_exchange.rank, _exchange.world, _exchange.max_rows, _exchange.n_cols)
    assert have + (_exchange.dim,) == (rank, world, max_rows, n_cols, dim), have
    return _exchange
