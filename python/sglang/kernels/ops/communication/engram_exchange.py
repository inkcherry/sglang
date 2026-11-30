"""Kernels of the Engram peer exchange (`srt/layers/communication/engram_exchange.py`).

Every rank owns one region of a symmetric window; rank p's copy of an offset sits
(p - me) * stride bytes from this rank's. Everything that crosses GPUs is a
low-latency (LL) word: an int64 whose high half is the exchange number and whose
low half is the payload, stored in one piece. A reader polls a word until its high
half is the current exchange, so no fence, flag or counter crosses GPUs; on gfx1250
an agent- or system-scope fence writes back the whole L2. A word a reader polls is
stored once in that exchange by its single writer and not again before it is read.

Exchange numbers cycle through 1 .. 2**32 - 1 (0 is the zeroed window). A word left
unwritten for a whole cycle and read again at the very number of its last write
would pass as current: one chance in 2**32, after 2**32 - 1 exchanges.

A lookup is three launches:

  publish  push this rank's ids of the columns rank p owns into p's `ids` slot [me];
  gather   for every requester p: wait for p's ids, look them up in the local
           table shard and push the rows, two bf16 a word, into p's `rows`;
  unpack   wait for this rank's rows and write them out as plain bf16; the last
           program starts the next exchange.

LL doubles the bytes on the wire; a plain-row variant (one fence and one done word
a program) measured slower at every size on gfx1250, 16 to 16384 tokens a rank.
"""

import msgspec
import triton
import triton.language as tl

from sglang.kernels.ops.embeddings.engram_gather import _E8M0_ZERO

# int64 words of the local control tensor
SEQ = 0  # the exchange in flight, 1 .. 2**32 - 1
DONE = 1  # unpack programs done with the current exchange
CTRL_WORDS = 2
MAX_WORLD = 8
LOW_BITS = 0xFFFFFFFF
# Triton kernels can only read module globals declared constexpr.
_SEQ = tl.constexpr(SEQ)
_DONE = tl.constexpr(DONE)
_LOW = tl.constexpr(LOW_BITS)
# Polls of words a peer stores: th:TH_LOAD_BYPASS scope:SCOPE_SYS, the system-scope
# load MORI's own waits use.
_FROM_PEER = tl.constexpr(".cv")

# Tokens a publish program pushes, rows a gather program looks up, LL words an
# unpack program reads. Arbitrary.
PUB_TOKENS = 64
GATHER_ROWS = 16
UNPACK_WORDS = 2048


class TableShard(msgspec.Struct, frozen=True, kw_only=True):
    """This rank's rows [row_lo, row_hi) of an Engram table: `dim` fp8 e4m3 values
    a row at `weight_ptr`, one e8m0 scale per `block_size` values at `scale_ptr`;
    device or mapped host memory."""

    weight_ptr: int
    scale_ptr: int
    row_lo: int
    row_hi: int
    dim: int
    block_size: int


class WindowLayout(msgspec.Struct, frozen=True, kw_only=True):
    """Where the exchange regions of the ranks sit: region offset `off` of rank p at
    base + (p - rank) * stride + off. `ids` holds LL words [src rank][max_rows]
    [cols_per_rank], `rows` LL words of two bf16 each."""

    base: int
    stride: int
    ids_off: int
    rows_off: int
    rank: int
    world: int
    cols_per_rank: int
    n_cols: int
    max_rows: int


@triton.jit
def _i64_ptr(addr):
    return addr.to(tl.pointer_type(tl.int64))


@triton.jit
def _poll(ptr, mask, seq, err_addr, max_spins):
    # LL words at `ptr` (this GPU's memory), polled until all carry `seq`. A wait that
    # gives up records the exchange in the host word at `err_addr` and goes on with
    # what it has: a trap would leave the GPU to a reset.
    w = tl.load(ptr, mask=mask, other=0, cache_modifier=_FROM_PEER, volatile=True)
    spins = 0
    stale = tl.max(((((w >> 32) & _LOW) != seq) & mask).to(tl.int32), axis=None)
    while (stale != 0) & (spins < max_spins):
        w = tl.load(ptr, mask=mask, other=0, cache_modifier=_FROM_PEER, volatile=True)
        stale = tl.max(((((w >> 32) & _LOW) != seq) & mask).to(tl.int32), axis=None)
        spins += 1
    if spins >= max_spins:
        tl.store(_i64_ptr(err_addr), seq, cache_modifier=".wt")
    return w


@triton.jit
def _bf16_bits(
    w_ptr,
    s_ptr,
    local,
    owned,
    offs,
    DIM: tl.constexpr,
    BLK: tl.constexpr,
    E8M0_ZERO: tl.constexpr,
):
    # bf16 bits (in int64) of table rows `local` at columns `offs`; zeros where not owned.
    # The arithmetic of _engram_gather_kernel, so the rows match the collective path.
    row, mask = local[:, None], owned[:, None]
    w = w_ptr.to(tl.int64).to(tl.pointer_type(tl.float8e4nv))
    s = s_ptr.to(tl.int64).to(tl.pointer_type(tl.uint8))
    vals = tl.load(w + row * DIM + offs, mask=mask, other=0.0).to(tl.float32)
    exps = tl.load(s + row * (DIM // BLK) + offs // BLK, mask=mask, other=0).to(
        tl.int32
    )
    scale = (exps << 23).to(tl.float32, bitcast=True)
    scale = tl.where(exps == 0, E8M0_ZERO, scale)
    vals = tl.where(mask, vals * scale, 0.0).to(tl.bfloat16)
    return vals.to(tl.uint16, bitcast=True).to(tl.int64)


# Batch sizes vary per call; a constexpr or specialized size compiles a kernel per shape.
@triton.jit(do_not_specialize=["n", "mine"])
def _engram_exchange_publish_kernel(
    idx_ptr,
    ctrl,
    n,
    mine,
    base,
    stride,
    ids_off,
    ME: tl.constexpr,
    K: tl.constexpr,
    K_POW2: tl.constexpr,
    N_COLS: tl.constexpr,
    MAX_ROWS: tl.constexpr,
    CHUNK: tl.constexpr,
):
    # idx [n, N_COLS] int64; rank p's slot [me] gets [mine, K] words, padded tokens id 0.
    p = tl.program_id(0).to(tl.int64)
    tok = tl.program_id(1) * CHUNK + tl.arange(0, CHUNK)[:, None]
    j = tl.arange(0, K_POW2)[None, :]
    seq = tl.load(ctrl + _SEQ)
    v = tl.load(idx_ptr + tok * N_COLS + p * K + j, mask=(tok < n) & (j < K), other=0)
    word = (seq << 32) | (v & _LOW)
    dst = _i64_ptr(base + (p - ME) * stride + ids_off) + (ME * MAX_ROWS + tok) * K + j
    tl.store(dst, word, mask=(tok < mine) & (j < K))


# Per-rank token counts arrive as scalars: no host-to-device copy per lookup, and a
# CUDA graph captures them with the batch shape it was built for.
@triton.jit
def _size_of(p, s0, s1, s2, s3, s4, s5, s6, s7):
    size = tl.where(p == 0, s0, tl.where(p == 1, s1, tl.where(p == 2, s2, s3)))
    return tl.where(
        p < 4,
        size,
        tl.where(p == 4, s4, tl.where(p == 5, s5, tl.where(p == 6, s6, s7))),
    )


@triton.jit
def _owned_ids(ids, valid, seq, err_addr, max_spins, row_lo, row_hi):
    # Wait for a block of LL ids; ids outside this shard come out as zeros, as in
    # the collective path.
    idx = _poll(ids, valid, seq, err_addr, max_spins) & _LOW
    owned = valid & (idx >= row_lo) & (idx < row_hi)
    return tl.where(owned, idx - row_lo, 0), owned


@triton.jit(do_not_specialize=["s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7"])
def _engram_exchange_gather_kernel(
    w_ptr,
    s_ptr,
    ctrl,
    err_addr,
    row_lo,
    row_hi,
    base,
    stride,
    ids_off,
    rows_off,
    max_spins,
    s0,
    s1,
    s2,
    s3,
    s4,
    s5,
    s6,
    s7,
    ME: tl.constexpr,
    K: tl.constexpr,
    N_COLS: tl.constexpr,
    MAX_ROWS: tl.constexpr,
    DIM: tl.constexpr,
    BLK: tl.constexpr,
    ROWS: tl.constexpr,
    E8M0_ZERO: tl.constexpr,
):
    # Program (b, p): rows [b * ROWS, (b + 1) * ROWS) of requester p's [size_p, K].
    b = tl.program_id(0)
    p = tl.program_id(1).to(tl.int64)
    size = _size_of(p, s0, s1, s2, s3, s4, s5, s6, s7)
    row = b * ROWS + tl.arange(0, ROWS).to(tl.int64)
    valid = row < size * K
    if b * ROWS < size * K:
        seq = tl.load(ctrl + _SEQ)
        ids = _i64_ptr(base + ids_off) + p * MAX_ROWS * K + row
        local, owned = _owned_ids(ids, valid, seq, err_addr, max_spins, row_lo, row_hi)
        half = tl.arange(0, DIM // 2)[None, :]
        even = _bf16_bits(w_ptr, s_ptr, local, owned, 2 * half, DIM, BLK, E8M0_ZERO)
        odd = _bf16_bits(w_ptr, s_ptr, local, owned, 2 * half + 1, DIM, BLK, E8M0_ZERO)
        word = (seq << 32) | (odd << 16) | even
        dst = (row // K) * N_COLS + ME * K + row % K
        rows = _i64_ptr(base + (p - ME) * stride + rows_off)
        tl.store(rows + dst[:, None] * (DIM // 2) + half, word, mask=valid[:, None])


# Batch sizes vary per call; a constexpr or specialized size compiles a kernel per shape.
@triton.jit(do_not_specialize=["words", "nprog"])
def _engram_exchange_unpack_kernel(
    ll_ptr, out_ptr, ctrl, err_addr, words, max_spins, nprog, BLOCK: tl.constexpr
):
    # LL words [words] of this rank's rows -> out, two bf16 a word.
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = i < words
    seq = tl.load(ctrl + _SEQ)
    w = _poll(ll_ptr + i, mask, seq, err_addr, max_spins)
    out = out_ptr.to(tl.pointer_type(tl.int32))
    tl.store(out + i, (w & _LOW).to(tl.int32), mask=mask)
    # The last program starts the next exchange; every program has read SEQ by now.
    if tl.atomic_add(ctrl + _DONE, 1, sem="relaxed", scope="gpu") == nprog - 1:
        tl.store(ctrl + _DONE, 0)
        tl.store(ctrl + _SEQ, tl.where(seq == _LOW, 1, seq + 1))


def publish(*, layout: WindowLayout, ctrl, idx, n: int, mine: int) -> None:
    """Push this rank's ids (`idx` [n, n_cols] int64, padded to `mine` tokens, ids
    below 2**32) to the ranks owning their columns."""
    k = layout.cols_per_rank
    _engram_exchange_publish_kernel[
        (layout.world, max(triton.cdiv(mine, PUB_TOKENS), 1))
    ](
        idx,
        ctrl,
        n,
        mine,
        layout.base,
        layout.stride,
        layout.ids_off,
        ME=layout.rank,
        K=k,
        K_POW2=triton.next_power_of_2(k),
        N_COLS=layout.n_cols,
        MAX_ROWS=layout.max_rows,
        CHUNK=PUB_TOKENS,
    )


def gather(
    *,
    layout: WindowLayout,
    ctrl,
    err_addr: int,
    shard: TableShard,
    sizes: list[int],
    max_spins: int,
) -> None:
    """Look up every requester's ids in this rank's `shard` and push the rows into
    the requesters' windows. `sizes[p]` is rank p's token count; up to MAX_WORLD
    ranks, `shard.dim` a power of two and a multiple of `shard.block_size`."""
    assert len(sizes) == layout.world <= MAX_WORLD, (sizes, layout.world)
    assert shard.row_hi <= LOW_BITS, shard.row_hi
    padded = list(sizes) + [0] * (MAX_WORLD - layout.world)
    blocks = triton.cdiv(max(sizes) * layout.cols_per_rank, GATHER_ROWS)
    if blocks:
        _engram_exchange_gather_kernel[(blocks, layout.world)](
            shard.weight_ptr,
            shard.scale_ptr,
            ctrl,
            err_addr,
            shard.row_lo,
            shard.row_hi,
            layout.base,
            layout.stride,
            layout.ids_off,
            layout.rows_off,
            max_spins,
            *padded,
            ME=layout.rank,
            K=layout.cols_per_rank,
            N_COLS=layout.n_cols,
            MAX_ROWS=layout.max_rows,
            DIM=shard.dim,
            BLK=shard.block_size,
            ROWS=GATHER_ROWS,
            E8M0_ZERO=_E8M0_ZERO,
        )


def unpack(*, ctrl, err_addr: int, ll, out, words: int, max_spins: int) -> None:
    """Wait for `words` LL words of this rank's rows, write them to `out` (bf16,
    2 * words values), then start the next exchange. Runs one program at least."""
    nprog = max(triton.cdiv(words, UNPACK_WORDS), 1)
    _engram_exchange_unpack_kernel[(nprog,)](
        ll, out, ctrl, err_addr, words, max_spins, nprog, BLOCK=UNPACK_WORDS
    )
