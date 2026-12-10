# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2025-2026 FlyDSL Project Contributors

"""Ping-pong PA decode tile kernel for gfx950 BF16 / FP8 linear KV.

One CTA owns a task's full query block (``query_length * 16`` rows of one KV
head) and streams 64-token K/V tiles into an LDS ring by async DMA. Its waves
split the block into row blocks of ``M_TILES`` 16-row tiles and each tile's
tokens into token slots of 16, 32 or 64 tokens; wave ``w`` owns row block
``w % ROW_BLOCKS`` and token slot ``w // ROW_BLOCKS``, so the waves sharing a
SIMD work on the same rows. Each wave keeps its own online softmax, P stays in
registers (the QK accumulator layout is PV's B operand), and the token slots
merge through LDS at the end, into the shared reducer's partial layout or, for
window and direct-output launches, into normalized output.
Query lengths that do not fill the last row block pad it. Uniform padded rows
are computed but never stored; varlen padded queries repeat the last valid one
and the reducer drops them.
"""

import os
from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.typing import T

from aiter.ops.flydsl.aot_launch import aot_factory

from .pa_decode.op_lds import PaDecodeLds
from .pa_decode.traits import KV_COMPUTE_BLOCK, LOG2E, WAVE
from .tensor_shim import buf_base_i64, buf_copy_store, ptr_buf_tensor
from .utils import afn_rcp_f32 as _rcp
from .utils import any_lane, lds_dma_16b, no_packed_fp32_attrs
from .utils import pin_vector as _pin
from .utils import uniform_i32 as _uni
from .utils import uniform_i64 as _uni64

TILE = 64
# Scores may exceed the row's reference max by 2**RESCALE_LOG2 before P is
# rescaled; BF16 P and f32 l and O hold that range.
RESCALE_LOG2 = 8.0
MX_RESCALE_LOG2 = 16.0


def _permlane_swap(op, a, b):
    pair_ty = llvm.StructType.get_literal([T.i32, T.i32])
    pair = op(
        pair_ty,
        fx.as_ir_value(a),
        fx.as_ir_value(b),
        False,
        False,
    )
    return (
        fx.Int32(llvm.extractvalue(T.i32, pair, [0])),
        fx.Int32(llvm.extractvalue(T.i32, pair, [1])),
    )


def _row_max4(x):
    xb = fx.Float32(x).bitcast(fx.Int32)
    a, b = _permlane_swap(fx.rocdl.permlane16_swap, xb, xb)
    x16 = fx.maxnumf(a.bitcast(fx.Float32), b.bitcast(fx.Float32))
    x16b = x16.bitcast(fx.Int32)
    c, d = _permlane_swap(fx.rocdl.permlane32_swap, x16b, x16b)
    return fx.maxnumf(c.bitcast(fx.Float32), d.bitcast(fx.Float32))


def _row_max2_h(x):
    xb = fx.Float32(x).bitcast(fx.Int32)
    c, d = _permlane_swap(fx.rocdl.permlane32_swap, xb, xb)
    return fx.maxnumf(c.bitcast(fx.Float32), d.bitcast(fx.Float32))


def pingpong_layout(query_length):
    """(M_TILES, ROW_BLOCKS, CHUNKS): 16-row tiles per wave, row blocks, and
    16-token chunks per wave; a 64-token tile has 64 // (16 * CHUNKS) slots."""
    if query_length == 1:
        return 1, 1, 1
    if query_length == 2:
        return 2, 1, 1
    if query_length <= 4:
        return 2, 2, 1
    if query_length <= 8:
        return 2, 4, 2
    # Prefill blocks: each wave covers all 64 tokens of a tile for 32 rows.
    return 2, 8, 4


@aot_factory("pa_decode_pingpong")
@cache
def compile_pa_decode_pingpong(
    *,
    head_dim,
    value_dim,
    query_group_size,
    query_length,
    block_size,
    softmax_scale,
    varlen=False,
    window=0,
    sink_dtype=None,
    seq_query_length=0,
    direct_output=False,
    pair_ctas=False,
    kv_dtype="bf16",
    qk_fp8=False,
    pv_mx=0,
    fp8_experiment="",
    fp8_stages=0,
    pipeline=False,
):
    """The tile kernel's launch for one geometry.

    ``window`` > 0 (keys a query sees, its own included) builds a launch with
    one CTA per sequence and KV head and no plan: it reads each sequence's
    context from an int32 array in place of the work info and writes
    normalized output, folding in ``sink_dtype`` ("f32", "bf16", "f16" or
    None) per-head sink logits. Uniform window launches with
    ``seq_query_length`` (a multiple of ``query_length``) queries per sequence
    run each sequence as that many over ``query_length`` CTAs.

    ``varlen`` reads an int32 [num_seqs, 4] query map of (first query row,
    block-table row, valid queries, unused) per work-info sequence; queries at
    or past the valid count repeat the last one and the reducer drops them.
    Without it sequence s owns query rows [s * QLEN, (s + 1) * QLEN).

    ``direct_output`` (varlen, plans with one task per pseudo-sequence) writes
    normalized rows to a contiguous [tokens, heads, DV] output passed in the
    launch's ``out``, so no reducer runs.

    ``pair_ctas`` (planned launches) gives each CTA two adjacent work slots and
    runs a sequence's adjacent tasks as one range.
    """
    assert kv_dtype in ("bf16", "fp8"), f"unsupported kv_dtype: {kv_dtype}"
    IS_FP8 = kv_dtype == "fp8"
    pv_mx_int = int(pv_mx)
    assert pv_mx_int in (0, 1, 2, 3, 4), (
        f"pv_mx must be 0, 1, 2, 3, or 4, got {pv_mx}"
    )
    assert IS_FP8 or not qk_fp8, "qk_fp8 requires kv_dtype='fp8'"
    assert IS_FP8 or not pv_mx_int, "pv_mx requires kv_dtype='fp8'"
    assert IS_FP8 or not fp8_experiment, "fp8_experiment requires kv_dtype='fp8'"
    assert IS_FP8 or fp8_stages == 0, "fp8_stages requires kv_dtype='fp8'"
    assert IS_FP8 or not pipeline, "pipeline requires kv_dtype='fp8'"
    assert fp8_stages in (0, 2, 3, 4, 5), (
        f"fp8_stages must be 0, 2, 3, 4, or 5, got {fp8_stages}"
    )
    exp_flags = {f.strip() for f in fp8_experiment.split(",") if f.strip()}
    unknown_exp = exp_flags - {"skip_v_convert", "skip_k_convert", "skip_v_dma"}
    assert not unknown_exp, f"unknown fp8_experiment: {sorted(unknown_exp)}"
    skip_v_convert = "skip_v_convert" in exp_flags
    skip_k_convert = "skip_k_convert" in exp_flags
    skip_v_dma = "skip_v_dma" in exp_flags
    assert not (qk_fp8 and skip_k_convert), "qk_fp8 cannot be combined with skip_k_convert"
    assert block_size % TILE == 0 and block_size & (block_size - 1) == 0
    # Windows and varlen query blocks reuse KV across CTAs, so keep it cacheable.
    dma_aux = 0 if window or varlen else 2
    # Direct window output is written once: stream it past the reused KV.
    OAUX = 2 if window else 0
    M, R, CH = pingpong_layout(query_length)
    if window and varlen and query_length == 8:
        # Four waves on two 40 KiB stages fit two CTAs per CU, so one CTA's Q
        # load and output store overlap the other's tiles.
        M, R, CH = 2, 4, 4
    if IS_FP8 and pv_mx_int and CH >= 2:
        if pv_mx_int in (3, 4):
            PV_MX = pv_mx_int if (qk_fp8 and CH == 2) else (2 if CH == 2 else 1)
        elif pv_mx_int == 2 and CH == 2:
            PV_MX = 2
        else:
            PV_MX = 1
    else:
        PV_MX = 0
    if PV_MX in (2, 3, 4):
        assert M == 2, f"pv_mx={PV_MX} requires M == 2, got {M}"
    assert not (PV_MX and skip_v_convert), "pv_mx cannot be combined with skip_v_convert"
    if PV_MX == 4:
        dec_lsum = os.environ.get("AITER_FLYDSL_FP8_DEC_LSUM", "lane").strip().lower()
        assert dec_lsum in ("lane", "mfma"), (
            f"AITER_FLYDSL_FP8_DEC_LSUM must be 'lane' or 'mfma', got {dec_lsum!r}"
        )
        dec_order = os.environ.get("AITER_FLYDSL_FP8_DEC_ORDER", "pipe").strip().lower()
        assert dec_order in ("pipe", "orig"), (
            f"AITER_FLYDSL_FP8_DEC_ORDER must be 'pipe' or 'orig', got {dec_order!r}"
        )
        LSUM_MFMA = dec_lsum == "mfma"
        ORDER_PIPE = dec_order == "pipe"
    else:
        LSUM_MFMA = False
        ORDER_PIPE = False
    EXPCODE = (PV_MX in (3, 4)) and (
        os.environ.get("AITER_FLYDSL_FP8_DEC_EXPCODE", "0") == "1"
    )
    PIPE = (PV_MX == 4 and ORDER_PIPE) or (bool(pipeline) and PV_MX == 3)
    assert PIPE or fp8_stages <= 4, "fp8_stages=5 requires pipeline=True with pv_mx=3"
    SLOT_TOKENS = 16 * CH
    S = TILE // SLOT_TOKENS
    NWAVES = R * S
    # Staggered prefill: two groups of one wave per SIMD, alternating tiles.
    stagger = NWAVES == 8 and S == 1
    assert not (IS_FP8 and stagger), "fp8 KV is not supported with staggered prefill"
    D = head_dim
    DV = value_dim
    GQA = query_group_size
    QLEN = query_length
    ROWS = QLEN * GQA
    assert R * M * 16 >= ROWS, "layout must cover every query row"
    DIRECT = bool(direct_output) and bool(varlen) and not window
    PAIR = bool(pair_ctas) and not (window or DIRECT)

    K_ROW = D if IS_FP8 else D * 2
    V_ROW = DV if IS_FP8 else DV * 2
    V_BF16_ROW = DV * 2
    K_CPR = D // 16 if IS_FP8 else D // 8
    V_CPR = DV // 16 if IS_FP8 else DV // 8
    K_STAGE = TILE * K_ROW
    V_FP8_STAGE = TILE * V_ROW if IS_FP8 else 0
    V_STAGE = 0 if PV_MX else TILE * V_BF16_ROW
    STAGE = K_STAGE + V_FP8_STAGE + V_STAGE
    MERGE_O = M * 16 * DV * 4
    MERGE_RB = MERGE_O + 2 * M * 16 * 4
    # Four 40 KiB D192/V128 stages fill gfx950's 160 KiB LDS; a window's few
    # tiles gain nothing from a deeper ring, which the stagger still needs.
    # For pipeline=True (pv_mx=3), pick the largest stage count in (5, 4, 3)
    # that fits in 160 KiB LDS and has a valid issuer split.
    if PIPE and fp8_stages == 0:
        stages = 0
        for s_cand in (5, 4, 3):
            lead_cand = max(s_cand - 2, 2)
            lds_cand = max(s_cand * STAGE, (S - 1) * R * MERGE_RB)
            has_issuers = any(
                NWAVES % d == 0 for d in range(lead_cand, s_cand)
            )
            if lds_cand <= 160 * 1024 and has_issuers:
                stages = s_cand
                break
        assert stages >= 3, "no valid stage count fits in 160 KiB LDS for pipeline"
    else:
        stages = (
            fp8_stages
            if (IS_FP8 and fp8_stages > 0)
            else (4 if stagger else 2 if window else 3)
        )
    assert not (PIPE and stages < 3), (
        f"pipeline requires stages >= 3, got {stages}"
    )
    # Waves form ISSUERS groups that take turns per tile; a group's previous
    # tile is its only one in flight when it waits, so vmcnt(0) covers exactly
    # that tile.
    if PIPE:
        LEAD = max(stages - 2, 2)
        valid_issuers = [d for d in range(LEAD, stages) if NWAVES % d == 0]
        assert valid_issuers, (
            f"no valid issuer count in [{LEAD}, {stages}) splits NWAVES ({NWAVES})"
        )
        ISSUERS = max(valid_issuers)
    else:
        ISSUERS = 2 if stagger else stages - 1
        LEAD = stages - 1
    GROUP_WAVES = NWAVES // ISSUERS
    assert GROUP_WAVES * ISSUERS == NWAVES, (
        f"issuer groups ({ISSUERS}) must split NWAVES ({NWAVES}) evenly"
        + (
            f" (invalid fp8_stages={fp8_stages} for m{M}r{R}c{CH})"
            if IS_FP8 and fp8_stages > 0
            else ""
        )
    )
    K_WAVE_COPIES = TILE * K_CPR // WAVE
    V_WAVE_COPIES = TILE * V_CPR // WAVE
    assert K_WAVE_COPIES * WAVE == TILE * K_CPR
    assert V_WAVE_COPIES * WAVE == TILE * V_CPR
    K_EXACT = K_WAVE_COPIES % GROUP_WAVES == 0
    V_EXACT = V_WAVE_COPIES % GROUP_WAVES == 0
    K_COPIES = K_WAVE_COPIES // GROUP_WAVES if K_EXACT else -(-K_WAVE_COPIES // GROUP_WAVES)
    V_COPIES = V_WAVE_COPIES // GROUP_WAVES if V_EXACT else -(-V_WAVE_COPIES // GROUP_WAVES)
    KK = D // 32
    NB = DV // 16
    NB32 = DV // 32
    TILES_PER_PLAN = KV_COMPUTE_BLOCK // TILE
    # Merge scratch per (token slot > 0, row block): O [M][16 rows][DV] f32,
    # then m and l per row.
    total_bytes = max(stages * STAGE, (S - 1) * R * MERGE_RB)
    if PV_MX in (2, 3, 4):
        assert total_bytes >= NWAVES * 32 * 32 * 4, (
            f"total LDS {total_bytes} bytes too small for 32x32 O epilogue"
        )
    assert total_bytes <= 160 * 1024, (
        f"total LDS {total_bytes} bytes exceeds 160 KiB "
        f"(stages={stages}, stage_bytes={STAGE}, merge_bytes={(S - 1) * R * MERGE_RB})"
    )
    scale_log2 = float(softmax_scale) * LOG2E

    @fx.struct
    class SharedStorage:
        buf: fx.Array[fx.Int32, total_bytes // 4, 16]

    class _LdsTraits:
        # This kernel owns its linear-cache DMA and LDS layout; PaDecodeLds is
        # used only for allocation and typed addressing.
        nhd_layout = False

    kernel_name = (
        f"pa_decode_pingpong_kv{kv_dtype}_d{D}_v{DV}_bs{block_size}_gqa{GQA}_mtp{QLEN}"
        f"_m{M}r{R}c{CH}_s{stages}"
    )
    # Online-softmax state: [m (1 for pv_mx in (3, 4), else M), l (1 for pv_mx in (3, 4), else M),
    # O (NB32 for pv_mx in (2, 3, 4), else M * NB)].
    STATE = (2 if PV_MX in (3, 4) else 2 * M) + (NB32 if PV_MX in (2, 3, 4) else M * NB)
    if varlen:
        kernel_name += "_varlen"
    if DIRECT:
        kernel_name += "_direct"
    if PAIR:
        kernel_name += "_pair"
    if window:
        kernel_name += f"_sw{window}" + (f"_sink{sink_dtype}" if sink_dtype else "")
    SPLIT = max(seq_query_length // query_length, 1) if window and not varlen else 1
    if SPLIT > 1:
        kernel_name += f"_qs{SPLIT}"
    if IS_FP8 and qk_fp8:
        kernel_name += "_qk8"
    if PV_MX == 4:
        kernel_name += "_mx32g"
        kernel_name += "_lm" if LSUM_MFMA else "_ll"
        kernel_name += "_op" if ORDER_PIPE else "_oo"
        if EXPCODE:
            kernel_name += "_ec"
    elif PV_MX == 3:
        kernel_name += "_mx32qk"
        if EXPCODE:
            kernel_name += "_ec"
    elif PV_MX == 2:
        kernel_name += "_pvmx32"
    elif PV_MX:
        kernel_name += "_pvmx"
    if PIPE and PV_MX != 4:
        kernel_name += "_pp"
    if IS_FP8 and fp8_experiment:
        kernel_name += f"_x{fp8_experiment.replace(',', '-')}"
    if IS_FP8 and fp8_stages > 0:
        kernel_name += f"_st{fp8_stages}"
    SINK_T = {"f32": fx.Float32, "bf16": fx.BFloat16, "f16": fx.Float16, None: None}[
        sink_dtype
    ]

    @flyc.jit
    def _task(
        pmax_ptr: fx.Pointer,
        psum_ptr: fx.Pointer,
        pout_ptr: fx.Pointer,
        query_ptr: fx.Pointer,
        key_cache_ptr: fx.Pointer,
        value_cache_ptr: fx.Pointer,
        block_tables_ptr: fx.Pointer,
        query_map_ptr: fx.Pointer,
        max_blocks_per_seq: fx.Int32,
        stride_q_row: fx.Int32,
        stride_q_head: fx.Int32,
        seq: fx.Int32,
        start: fx.Int32,
        end: fx.Int32,
        context: fx.Int32,
        slot: fx.Int32,
        work_capacity: fx.Int32,
        out_ptr: fx.Pointer,
        sinks_ptr: fx.Pointer,
        num_kv_heads: fx.Int32,
        k_descale_ptr: fx.Pointer,
        v_descale_ptr: fx.Pointer,
    ):
        lds = PaDecodeLds(_LdsTraits, SharedStorage)
        lds.allocate()
        kv_h = fx.Int32(fx.block_idx.y)
        # Uniform, so the per-tile DMA address math stays on the SALU. The
        # window launch passes it: grid_dim is a dependent dispatch-packet load.
        # Passing it to planned launches too measured no gain.
        n_kv = _uni(num_kv_heads) if const_expr(window) else _uni(gpu.grid_dim.y)
        tid = fx.Int32(fx.thread_idx.x)
        warp = _uni(tid // WAVE)
        lane = tid % WAVE
        # Explicit MFMA operand-B lane coordinates: a lane is (four 16-lane
        # groups, one row within a group). Keeping these scalars avoids
        # materializing a layout transform in the staggered schedule.
        g = lane // 16
        l16 = lane % 16
        h = lane // 32
        n32 = lane % 32
        ts = warp // R
        rb = warp % R
        issuer = warp // GROUP_WAVES
        group_warp = warp % GROUP_WAVES
        grp = issuer
        neg_inf = fx.Float32(float("-inf"))
        zero = fx.Float32(0.0)
        if const_expr(IS_FP8):
            k_descale_f32 = _uni(
                fx.Int32(
                    fx.ptr_load(
                        fx.recast_iter(fx.Int32, k_descale_ptr),
                        result_type=fx.Vector.make_type(1, fx.Int32),
                    )[0]
                )
            ).bitcast(fx.Float32)
            v_descale_f32 = _uni(
                fx.Int32(
                    fx.ptr_load(
                        fx.recast_iter(fx.Int32, v_descale_ptr),
                        result_type=fx.Vector.make_type(1, fx.Int32),
                    )[0]
                )
            ).bitcast(fx.Float32)
        else:
            k_descale_f32 = fx.Float32(1.0)
            v_descale_f32 = fx.Float32(1.0)
        # Query of each of the wave's M tiles; padded tiles reuse the last query.
        queries = [rb * M + m for m in range_constexpr(M)]
        if const_expr(varlen):
            qmap = fx.ptr_load(
                fx.add_offset(fx.recast_iter(fx.Int32, query_map_ptr), seq * 4),
                result_type=fx.Vector.make_type(4, fx.Int32),
            )
            first_row = _uni(fx.Int32(qmap[0]))
            table_seq = _uni(fx.Int32(qmap[1]))
            valid = _uni(fx.Int32(qmap[2]))
        else:
            first_row = seq * QLEN
            table_seq = seq // SPLIT if const_expr(SPLIT > 1) else seq
            valid = QLEN

        # Q: B operand of QK. For bf16/v1, lane (g, l16) holds head l16, dims
        # 32kk + 8g. For qk_fp8, each 128-dim block holds dims 16g..16g+15 in
        # VGPRs 0..3 and 64+16g..64+16g+15 in VGPRs 4..7 (block 1 upper 64 = 0).
        q_buf = ptr_buf_tensor(query_ptr, fx.BFloat16)
        q_tiled = fx.logical_divide(q_buf, fx.make_layout(1, 1))
        q_atom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(), fx.BFloat16)
        q_reg = fx.make_rmem_tensor(fx.make_layout(8, 1), fx.BFloat16)
        q_ops = []
        q_scales = []
        if const_expr(PV_MX in (3, 4)):
            # B operand of 32x32x64 QK: lane (h, n32) holds row n32's fp8 Q
            # bytes 64*kk + 32*h .. +31 across kk = 0..D//64-1 (3 x 8 VGPRs).
            q_idx_lane = rb * M + (n32 // 16)
            if const_expr(varlen):
                q_idx_lane = (q_idx_lane < valid).select(
                    q_idx_lane, fx.max(valid - 1, fx.Int32(0))
                )
            elif const_expr(R * M > QLEN):
                q_idx_lane = (q_idx_lane < QLEN).select(q_idx_lane, QLEN - 1)
            q_row = first_row + q_idx_lane
            head = kv_h * GQA + l16
            base_elem = q_row * stride_q_row + head * stride_q_head + h * 32
            segs = []
            amax = fx.Float32(0.0)
            for seg in range_constexpr(D // 64):
                seg_vals = []
                for chunk in range_constexpr(4):
                    fx.copy(
                        q_atom,
                        fx.slice(
                            q_tiled, (None, base_elem + seg * 64 + chunk * 8)
                        ),
                        q_reg,
                    )
                    f32_vec = fx.Vector(fx.memref_load_vec(q_reg)).to(fx.Float32)
                    for i in range_constexpr(8):
                        v = fx.Float32(f32_vec[i])
                        amax = fx.maxnumf(amax, fx.absf(v))
                        seg_vals.append(v)
                segs.append(seg_vals)
            amax = _row_max2_h(amax)
            amax_c = fx.maxnumf(amax, fx.Float32(1e-12))
            q_scales.append(amax_c / fx.Float32(448.0))
            inv_qscale = fx.Float32(448.0) / amax_c

            def _pack32(vals):
                words = []
                for w in range_constexpr(8):
                    clipped = []
                    for i in range_constexpr(4):
                        sv = vals[w * 4 + i] * inv_qscale
                        sv = (sv > fx.Float32(448.0)).select(
                            fx.Float32(448.0),
                            (sv < fx.Float32(-448.0)).select(
                                fx.Float32(-448.0), sv
                            ),
                        )
                        clipped.append(sv)
                    lo = fx.rocdl.cvt_pk_fp8_f32(
                        T.i32, clipped[0], clipped[1], fx.Int32(0), False
                    )
                    words.append(
                        fx.Int32(
                            fx.rocdl.cvt_pk_fp8_f32(
                                T.i32, clipped[2], clipped[3], lo, True
                            )
                        )
                    )
                return fx.Vector.from_elements(words, dtype=fx.Int32)

            q_ops = [_pack32(segs[seg]) for seg in range_constexpr(D // 64)]
        else:
            for m in range_constexpr(M):
                q_idx = queries[m]
                if const_expr(varlen):
                    # An empty pseudo-sequence (valid 0) may sit on row 0.
                    q_idx = (q_idx < valid).select(
                        q_idx, fx.max(valid - 1, fx.Int32(0))
                    )
                elif const_expr(R * M > QLEN):
                    q_idx = (q_idx < QLEN).select(q_idx, QLEN - 1)
                q_row = first_row + q_idx
                head = kv_h * GQA + l16
                if const_expr(IS_FP8 and qk_fp8):
                    base_elem = q_row * stride_q_row + head * stride_q_head + g * 16
                    segs = []
                    amax = fx.Float32(0.0)
                    for seg in range_constexpr(3):
                        seg_vals = []
                        for half in range_constexpr(2):
                            fx.copy(
                                q_atom,
                                fx.slice(
                                    q_tiled, (None, base_elem + seg * 64 + half * 8)
                                ),
                                q_reg,
                            )
                            f32_vec = fx.Vector(fx.memref_load_vec(q_reg)).to(
                                fx.Float32
                            )
                            for i in range_constexpr(8):
                                v = fx.Float32(f32_vec[i])
                                amax = fx.maxnumf(amax, fx.absf(v))
                                seg_vals.append(v)
                        segs.append(seg_vals)
                    amax = _row_max4(amax)
                    amax_c = fx.maxnumf(amax, fx.Float32(1e-12))
                    qscale = amax_c / fx.Float32(448.0)
                    inv_qscale = fx.Float32(448.0) / amax_c
                    q_scales.append(qscale)

                    def _pack16(vals):
                        words = []
                        for w in range_constexpr(4):
                            clipped = []
                            for i in range_constexpr(4):
                                sv = vals[w * 4 + i] * inv_qscale
                                sv = (sv > fx.Float32(448.0)).select(
                                    fx.Float32(448.0),
                                    (sv < fx.Float32(-448.0)).select(
                                        fx.Float32(-448.0), sv
                                    ),
                                )
                                clipped.append(sv)
                            lo = fx.rocdl.cvt_pk_fp8_f32(
                                T.i32, clipped[0], clipped[1], fx.Int32(0), False
                            )
                            words.append(
                                fx.Int32(
                                    fx.rocdl.cvt_pk_fp8_f32(
                                        T.i32, clipped[2], clipped[3], lo, True
                                    )
                                )
                            )
                        return words

                    w0 = _pack16(segs[0])
                    w1 = _pack16(segs[1])
                    w2 = _pack16(segs[2])
                    q_ops.append(
                        [
                            fx.Vector.from_elements(w0 + w1, dtype=fx.Int32),
                            fx.Vector.from_elements(
                                w2 + [fx.Int32(0) for _ in range_constexpr(4)],
                                dtype=fx.Int32,
                            ),
                        ]
                    )
                else:
                    row_elem = q_row * stride_q_row + head * stride_q_head + g * 8
                    ops_m = []
                    for kk in range_constexpr(KK):
                        fx.copy(
                            q_atom,
                            fx.slice(q_tiled, (None, row_elem + kk * 32)),
                            q_reg,
                        )
                        ops_m.append(fx.Vector(fx.memref_load_vec(q_reg)))
                    q_ops.append(ops_m)

        k_base = buf_base_i64(key_cache_ptr)
        v_base = buf_base_i64(value_cache_ptr)
        bt = ptr_buf_tensor(block_tables_ptr, fx.Int32)
        k_tok_bytes = n_kv * K_ROW
        v_tok_bytes = n_kv * V_ROW

        t_begin = start * TILES_PER_PLAN
        ctx_tiles = (context + (TILE - 1)) // TILE
        t_end_plan = end * TILES_PER_PLAN
        t_end = (t_end_plan < ctx_tiles).select(t_end_plan, ctx_tiles)
        # Tiles below t_split hold no position past any query's causal bound.
        unmasked = context - (valid - 1)
        unmasked = (unmasked > 0).select(unmasked, 0) // TILE
        t_split = (unmasked < t_end).select(unmasked, t_end)
        t_split = (t_split > t_begin).select(t_split, t_begin)
        if const_expr(window):
            # From the tile of the first query's first visible key, all masked.
            first_key = context - valid - (window - 1)
            t_begin = (first_key > 0).select(first_key, 0) // TILE
            t_end = ctx_tiles
            t_split = t_begin

        # DMA copy i of a stage writes LDS bytes [1024 i, 1024 i + 1024); lane l
        # fetches the global chunk the swizzle stores at chunk 64 i + l. K rows
        # have 24 chunks (bf16) or 12 chunks (fp8), so FlyDSL's power-of-two
        # SwizzleType cannot express this map; V uses the matching explicit map
        # to share one DMA schedule.
        def dma_offsets(copies, cpr, tok_bytes, swizzle, exact):
            offs = []
            for j in range_constexpr(copies):
                wave_idx = (
                    (group_warp * copies + j)
                    if exact
                    else (j * GROUP_WAVES + group_warp)
                )
                pos = wave_idx * WAVE + lane
                tok = pos // cpr
                offs.append(tok * tok_bytes + ((pos % cpr) ^ swizzle(tok)) * 16)
            return offs

        k_voff = dma_offsets(
            K_COPIES,
            K_CPR,
            k_tok_bytes,
            (lambda t: (t >> 1) & 3) if IS_FP8 else (lambda t: (t >> 1) & 7),
            K_EXACT,
        )
        v_voff = dma_offsets(
            V_COPIES,
            V_CPR,
            v_tok_bytes,
            (lambda t: t & 7) if IS_FP8 else (lambda t: (t & 7) << 1),
            V_EXACT,
        )

        def dma_fire(addr, nbytes, voffs, copies, wave_copies, exact, lds_off):
            # The uniform route streams its paged KV non-temporally (aux 2, see
            # dma_aux) and each issuer group waits for its own DMAs with
            # vmcnt(0), so the byte offsets above stay explicit (lds_dma_16b).
            rs = fx.rocdl.get_buffer_rsrc(
                fx.get_iter(ptr_buf_tensor(addr, num_records_bytes=fx.Int64(nbytes)))
            )
            for j in range_constexpr(copies):
                wave_idx = (
                    (group_warp * copies + j)
                    if exact
                    else (j * GROUP_WAVES + group_warp)
                )

                def _emit_dma():
                    dst = fx.to_llvm_ptr(
                        lds.pointer(lds_off + wave_idx * (WAVE * 16), fx.Int32)
                    )
                    lds_dma_16b(rs, dst, voffs[j], dma_aux)

                if const_expr(exact):
                    _emit_dma()
                else:
                    if wave_idx < wave_copies:
                        _emit_dma()

        page_shift = (block_size // TILE).bit_length() - 1
        k_page_bytes32 = _uni(n_kv * (block_size * K_ROW))
        v_page_bytes32 = _uni(n_kv * (block_size * V_ROW))

        def zext(x):
            return fx.Int64(x) & fx.Int64(0xFFFFFFFF)

        def issue(tile, stage):
            # Pages and in-page offsets fit 32 bits unsigned; only the page
            # base needs 64 (a 32 x 32 multiply). K and V share the row and
            # tail math.
            tok0 = tile * TILE
            phys = fx.Int32(
                fx.rocdl.s_buffer_load(
                    fx.get_iter(bt),
                    table_seq * max_blocks_per_seq + (tile >> page_shift),
                )
            )
            row_idx = (tok0 & (block_size - 1)) * n_kv + kv_h
            left = context - tok0
            rows_m1 = ((left < TILE).select(left, TILE) - 1) * n_kv
            stage_off = stage * STAGE

            def fire(base, page_bytes, row, voffs, copies, wave_copies, exact, lds_off):
                addr = _uni64(
                    base + zext(phys) * zext(page_bytes) + zext(row_idx * row)
                )
                # Rows at or past the context read as zero.
                dma_fire(
                    addr,
                    _uni(rows_m1 * row + row),
                    voffs,
                    copies,
                    wave_copies,
                    exact,
                    lds_off,
                )

            fire(
                k_base,
                k_page_bytes32,
                K_ROW,
                k_voff,
                K_COPIES,
                K_WAVE_COPIES,
                K_EXACT,
                stage_off,
            )
            if const_expr(not skip_v_dma):
                fire(
                    v_base,
                    v_page_bytes32,
                    V_ROW,
                    v_voff,
                    V_COPIES,
                    V_WAVE_COPIES,
                    V_EXACT,
                    stage_off + K_STAGE,
                )

        for s in range_constexpr(stages - 1):
            # Group 0 issues one tile later, in its softmax phase.
            lead_s = LEAD - 1 if (stagger and s % 2 == 0) else LEAD
            if const_expr(s < lead_s):  # noqa: SIM102 (static guard of a dynamic if)
                if (issuer == s % ISSUERS) & (t_begin + s < t_end):
                    issue(t_begin + s, s)

        # Loop-invariant LDS read offsets within a stage.
        kq = l16 // 4
        qq = l16 % 4
        # The swizzles see neither the chunk nor bits above 8 chunks (bf16) or
        # 4 chunks (fp8) of a K row, so those become instruction immediates over
        # 2 K and NB V bases.
        k_tok = ts * SLOT_TOKENS + l16
        if const_expr(PV_MX in (3, 4)):
            k_tok32 = ts * SLOT_TOKENS + n32
            swz32 = (n32 >> 1) & 3
            k_lds = [
                k_tok32 * K_ROW + ((2 * h + p) ^ swz32) * 16
                for p in range_constexpr(2)
            ]
            k_imm = [kk * 64 for kk in range_constexpr(D // 64)]
        elif const_expr(IS_FP8):
            swz = (l16 >> 1) & 3
            if const_expr(qk_fp8):
                k_lds = [k_tok * K_ROW + (g ^ swz) * 16]
                k_imm = [c * 16 * K_ROW for c in range_constexpr(CH)]
            else:
                k_lds = [
                    k_tok * K_ROW + ((par * 2 + g // 2) ^ swz) * 16 + (g % 2) * 8
                    for par in range_constexpr(2)
                ]
                k_imm = [
                    [c * 16 * K_ROW + (kk // 2) * 64 for kk in range_constexpr(KK)]
                    for c in range_constexpr(CH)
                ]
        else:
            swz = (l16 >> 1) & 7
            k_lds = [
                k_tok * K_ROW + ((par * 4 + g) ^ swz) * 16 for par in range_constexpr(2)
            ]
            k_imm = [
                [c * 16 * K_ROW + (kk // 2) * 128 for kk in range_constexpr(KK)]
                for c in range_constexpr(CH)
            ]
        if const_expr(PV_MX in (3, 4)):
            def v_tr8_lds_off32_qk(nb32, b):
                """Per-lane LDS byte offset in a stage for ds_read_tr8_b64 of V^T
                at 32-dim block nb32 (read b = 0: j = 0, 1; b = 1: j = 2, 3)."""
                r = l16 >> 1
                tok = ts * SLOT_TOKENS + b * 16 + (r // 4) * 8 + h * 4 + (r % 4)
                nb = nb32 * 2 + (g & 1)
                return (
                    K_STAGE
                    + tok * V_ROW
                    + (nb ^ (tok & 7)) * 16
                    + (l16 & 1) * 8
                )

            v_lds = [
                v_tr8_lds_off32_qk(nb32, b)
                for nb32 in range_constexpr(NB32)
                for b in range_constexpr(2)
            ]
        elif const_expr(PV_MX == 2):
            def v_tr8_lds_off32(nb32, b):
                """Per-lane LDS byte offset in a stage for ds_read_tr8_b64 of V^T
                at 32-dim block nb32 (read b = 0: group 2h's tokens; b = 1: group 2h+1's)."""
                r = l16 >> 1
                tg = 2 * (g // 2) + b
                tok = ts * SLOT_TOKENS + (r // 4) * 16 + tg * 4 + (r % 4)
                nb = nb32 * 2 + (g & 1)
                return (
                    K_STAGE
                    + tok * V_ROW
                    + (nb ^ (tok & 7)) * 16
                    + (l16 & 1) * 8
                )

            v_lds = [
                v_tr8_lds_off32(nb32, b)
                for nb32 in range_constexpr(NB32)
                for b in range_constexpr(2)
            ]
        elif const_expr(PV_MX):
            def v_tr8_lds_off(nb):
                """Per-lane LDS byte offset in a stage for ds_read_b64_tr_b8 of V^T
                at 16-dim block nb (first 8-row block; +32*V_ROW for the second
                when CH == 4)."""
                # [hypothesis] Within each 16-lane group, lane l16 supplies the
                # address of row r = l16 // 2 (token ts*SLOT_TOKENS + (r//4)*16 +
                # 4*g + r%4), bytes 8*(l16%2)..+7 inside swizzled chunk nb ^ (tok & 7).
                r = l16 >> 1
                tok = ts * SLOT_TOKENS + (r // 4) * 16 + g * 4 + (r % 4)
                return (
                    K_STAGE
                    + tok * V_ROW
                    + (nb ^ (tok & 7)) * 16
                    + (l16 & 1) * 8
                )

            v_lds = [v_tr8_lds_off(nb) for nb in range_constexpr(NB)]
            v_imm = [b * 32 * V_ROW for b in range_constexpr(CH // 2)]
        else:
            vswz = ((g * 4 + kq) & 7) << 1
            v_tok = ts * SLOT_TOKENS + g * 4 + kq
            v_lds = [
                K_STAGE
                + V_FP8_STAGE
                + v_tok * V_BF16_ROW
                + ((nb * 2 + qq // 2) ^ vswz) * 16
                + (qq % 2) * 8
                for nb in range_constexpr(NB)
            ]
            v_imm = [c * 16 * V_BF16_ROW for c in range_constexpr(CH)]

        # Raw-score state [m (M), l (M), O (M * NB)]: m is a row-uniform
        # reference, rescaled only when a score exceeds it by RESCALE_LOG2 in
        # the log2 domain; l is per lane.
        if const_expr(PV_MX in (3, 4)):
            l_init = fx.full(16, 0.0, fx.Float32) if const_expr(LSUM_MFMA) else zero
            init = (
                [neg_inf, l_init]
                + [fx.full(16, 0.0, fx.Float32) for _ in range_constexpr(NB32)]
                + [_pin(fx.full(8, 0, fx.Int32))]
                + [_pin(fx.full(8, 0, fx.Int32)) for _ in range_constexpr(2)]
            )
            if const_expr(LSUM_MFMA):
                # Constant all-ones e4m3 (1.0 = 0x38) operand for row-sum l on the matrix core.
                ones_fp8 = _pin(fx.full(8, fx.Int32(0x38383838), fx.Int32))
        elif const_expr(PV_MX == 2):
            init = (
                [neg_inf] * M
                + [zero] * M
                + [fx.full(16, 0.0, fx.Float32) for _ in range_constexpr(NB32)]
                + [_pin(fx.full(8, 0, fx.Int32))]
                + [_pin(fx.full(8, 0, fx.Int32)) for _ in range_constexpr(2)]
            )
        else:
            init = (
                [neg_inf] * M
                + [zero] * M
                + [fx.full(4, 0.0, fx.Float32) for _ in range_constexpr(M * NB)]
            )
            if const_expr(PV_MX):
                # Carry the 8-dword MXFP8 P and V^T operand tuples across tiles so
                # their zero upper dwords are materialized once before the loop.
                init = (
                    init
                    + [_pin(fx.full(8, 0, fx.Int32)) for _ in range_constexpr(M)]
                    + [_pin(fx.full(8, 0, fx.Int32)) for _ in range_constexpr(2)]
                )
        if const_expr(PV_MX in (3, 4)):
            limit_lane = context - valid + (rb * M + (n32 // 16))
            eff_scale_log2 = fx.Float32(scale_log2) * k_descale_f32 * q_scales[0]
            rescale_raw = fx.Float32(RESCALE_LOG2) / eff_scale_log2
        else:
            limit = [context - valid + queries[m] for m in range_constexpr(M)]
            if const_expr(IS_FP8 and qk_fp8):
                eff_scale_log2 = [
                    fx.Float32(scale_log2) * k_descale_f32 * q_scales[m]
                    for m in range_constexpr(M)
                ]
                rescale_raw = [
                    fx.Float32(RESCALE_LOG2) / eff_scale_log2[m]
                    for m in range_constexpr(M)
                ]
            elif const_expr(IS_FP8):
                eff_scale_log2 = fx.Float32(scale_log2) * k_descale_f32
                rescale_raw = fx.Float32(RESCALE_LOG2) / eff_scale_log2
            else:
                eff_scale_log2 = fx.Float32(scale_log2)
                rescale_raw = fx.Float32(RESCALE_LOG2 / scale_log2)

        def eff_scale(m):
            return (
                eff_scale_log2[m]
                if const_expr(IS_FP8 and qk_fp8 and PV_MX not in (3, 4))
                else eff_scale_log2
            )

        def resc_raw(m):
            return (
                rescale_raw[m]
                if const_expr(IS_FP8 and qk_fp8 and PV_MX not in (3, 4))
                else rescale_raw
            )

        def scaled_ref(m_raw, m=0):
            return (m_raw > neg_inf).select(m_raw * eff_scale(m), zero)

        def rescale(st, lmax, rowmax=None):
            if const_expr(PV_MX in (3, 4)):
                rmax = rowmax[0]
                m_new = fx.maxnumf(st[0], rmax)
                corr = fx.Float32(
                    fx.exp2(
                        st[0] * eff_scale(0) - scaled_ref(m_new, 0),
                        fastmath="fast",
                    )
                )
                corr_b = fx.full(16, corr, fx.Float32)
                l_scaled = st[1] * corr_b if const_expr(LSUM_MFMA) else st[1] * corr
                return [m_new, l_scaled] + [
                    st[2 + nb32] * corr_b for nb32 in range_constexpr(NB32)
                ]
            out_m = []
            out_l = []
            corrs = []
            for m in range_constexpr(M):
                if const_expr(rowmax is not None):
                    rmax = rowmax[m]
                else:
                    rmax = _row_max4(lmax[m])
                m_new = fx.maxnumf(st[m], rmax)
                corr = fx.Float32(
                    fx.exp2(
                        st[m] * eff_scale(m) - scaled_ref(m_new, m),
                        fastmath="fast",
                    )
                )
                out_m.append(m_new)
                out_l.append(st[M + m] * corr)
                corrs.append(corr)
            if const_expr(PV_MX == 2):
                lane_corr = ((g & 1) != 0).select(corrs[1], corrs[0])
                corr_b = fx.full(16, lane_corr, fx.Float32)
                out_o = [
                    st[2 * M + nb32] * corr_b for nb32 in range_constexpr(NB32)
                ]
            else:
                out_o = []
                for m in range_constexpr(M):
                    corr_b = fx.full(4, corrs[m], fx.Float32)
                    out_o.extend(
                        st[2 * M + m * NB + nb] * corr_b
                        for nb in range_constexpr(NB)
                    )
            return out_m + out_l + out_o

        def stage_bases(stage):
            stage_off = stage * STAGE
            return [stage_off + b for b in k_lds], [stage_off + b for b in v_lds]

        mma_k32 = fx.make_mma_atom(fx.rocdl.MFMA(16, 16, 32, fx.BFloat16))
        mma_k16 = fx.make_mma_atom(fx.rocdl.MFMA(16, 16, 16, fx.BFloat16))
        if const_expr(IS_FP8 and (qk_fp8 or PV_MX)):
            mma_f8 = fx.make_mma_atom(
                fx.rocdl.cdna4.MFMA_Scale(16, 16, 128, fx.Float8E4M3FN)
            )
            neutral_e8m0 = fx.Int32(0x7F7F7F7F)

            def mfma_fp8(acc, a, b, scale_a=neutral_e8m0, scale_b=neutral_e8m0):
                a_frag = fx.make_rmem_tensor(8, fx.Int32)
                a_frag.store(fx.Vector(a))
                b_frag = fx.make_rmem_tensor(8, fx.Int32)
                b_frag.store(fx.Vector(b))
                c_frag = fx.make_rmem_tensor(4, fx.Float32)
                c_frag.store(fx.Vector(acc))
                fx.gemm(
                    mma_f8,
                    c_frag,
                    a_frag,
                    b_frag,
                    c_frag,
                    scale_a=scale_a,
                    scale_b=scale_b,
                )
                return fx.Vector(c_frag.load())

            if const_expr(PV_MX in (2, 3, 4)):
                mma_f8_32 = fx.make_mma_atom(
                    fx.rocdl.cdna4.MFMA_Scale(32, 32, 64, fx.Float8E4M3FN)
                )

                def mfma_fp8_32(
                    acc, a, b, scale_a=neutral_e8m0, scale_b=neutral_e8m0
                ):
                    a_frag = fx.make_rmem_tensor(8, fx.Int32)
                    a_frag.store(fx.Vector(a))
                    b_frag = fx.make_rmem_tensor(8, fx.Int32)
                    b_frag.store(fx.Vector(b))
                    c_frag = fx.make_rmem_tensor(16, fx.Float32)
                    c_frag.store(fx.Vector(acc))
                    fx.gemm(
                        mma_f8_32,
                        c_frag,
                        a_frag,
                        b_frag,
                        c_frag,
                        scale_a=scale_a,
                        scale_b=scale_b,
                    )
                    return fx.Vector(c_frag.load())

        def mfma(atom, acc, a, b):
            """acc + a b on register fragments; the fragment copies fold away."""
            frags = []
            for value, dtype in ((acc, fx.Float32), (a, fx.BFloat16), (b, fx.BFloat16)):
                t = fx.make_rmem_tensor(len(value), dtype)
                t.store(fx.Vector(value))
                frags.append(t)
            fx.gemm(atom, frags[0], frags[1], frags[2], frags[0])
            return fx.Vector(frags[0].load())

        def qk(stage, k_preloaded=None):
            """S = K Q^T for a stage: lane (g, l16) of chunk c holds token
            slot + 16c + 4g + i, row l16 (or for pv_mx in (3, 4), lane (h, n32) holds
            D[8j + 4h + k][n32])."""
            k_stage, _ = stage_bases(stage)
            if const_expr(PV_MX in (3, 4)):
                def k_chunk32(kk):
                    if const_expr(k_preloaded is not None):
                        return k_preloaded[kk]
                    c0 = lds.load(k_stage[0] + k_imm[kk], fx.Int32, 4)
                    c1 = lds.load(k_stage[1] + k_imm[kk], fx.Int32, 4)
                    return fx.Vector.from_elements(
                        [c0[i] for i in range_constexpr(4)]
                        + [c1[i] for i in range_constexpr(4)],
                        dtype=fx.Int32,
                    )

                s_acc = fx.full(16, 0.0, fx.Float32)
                k_cur = k_chunk32(0)
                n_kk = D // 64
                for kk in range_constexpr(n_kk):
                    k_next = k_chunk32(kk + 1) if kk + 1 < n_kk else None
                    s_acc = mfma_fp8_32(s_acc, k_cur, q_ops[kk])
                    k_cur = k_next
                return [s_acc]
            s_acc = [[None] * CH for _ in range_constexpr(M)]

            def k_chunk(c):
                if const_expr(IS_FP8 and qk_fp8):
                    base = k_stage[0] + k_imm[c]
                    c0 = lds.load(base, fx.Int32, 4)
                    c1 = lds.load(base + 64, fx.Int32, 4)
                    c2 = lds.load(base + 128, fx.Int32, 4)
                    b0 = fx.Vector.from_elements(
                        [c0[i] for i in range_constexpr(4)]
                        + [c1[i] for i in range_constexpr(4)],
                        dtype=fx.Int32,
                    )
                    b1 = fx.Vector.from_elements(
                        [c2[i] for i in range_constexpr(4)]
                        + [fx.Int32(0) for _ in range_constexpr(4)],
                        dtype=fx.Int32,
                    )
                    return [b0, b1]
                if const_expr(IS_FP8):
                    if const_expr(not skip_k_convert):
                        unit_f32 = fx.Float32(1.0)
                    ops = []
                    for kk in range_constexpr(KK):
                        words = lds.load(k_stage[kk % 2] + k_imm[c][kk], fx.Int32, 2)
                        if const_expr(skip_k_convert):
                            i32s = [words[0], words[1], words[0], words[1]]
                        else:
                            i32s = []
                            for w in range_constexpr(2):
                                for hi in (False, True):
                                    pr = fx.Vector(
                                        fx.rocdl.cvt_scalef32_pk_bf16_fp8(
                                            T.vec(2, T.bf16),
                                            words[w].ir_value(),
                                            unit_f32.ir_value(),
                                            hi,
                                        )
                                    )
                                    i32s.append(pr.bitcast(fx.Int32)[0])
                        ops.append(
                            fx.Vector.from_elements(i32s, dtype=fx.Int32).bitcast(
                                fx.BFloat16
                            )
                        )
                    return ops
                return [
                    lds.load(k_stage[kk % 2] + k_imm[c][kk], fx.Int64, 2).bitcast(
                        fx.BFloat16
                    )
                    for kk in range_constexpr(KK)
                ]

            # Chunk c + 1's K reads issue under chunk c's MFMAs.
            k_ops = k_chunk(0)
            qk_steps = 2 if (IS_FP8 and qk_fp8) else KK
            for c in range_constexpr(CH):
                k_next = k_chunk(c + 1) if c + 1 < CH else None
                for m in range_constexpr(M):
                    s_acc[m][c] = fx.full(4, 0.0, fx.Float32)
                for kk in range_constexpr(qk_steps):
                    for m in range_constexpr(M):
                        if const_expr(IS_FP8 and qk_fp8):
                            s_acc[m][c] = mfma_fp8(
                                s_acc[m][c], k_ops[kk], q_ops[m][kk]
                            )
                        else:
                            s_acc[m][c] = mfma(
                                mma_k32, s_acc[m][c], k_ops[kk], q_ops[m][kk]
                            )
                k_ops = k_next
            return [
                s_acc[m][c] for m in range_constexpr(M) for c in range_constexpr(CH)
            ]

        def soft(it, s_flat, state, masked, p_buf=None, k_stage_next=None):
            """Online softmax of one tile's scores: (state with O rescaled, P)."""
            if const_expr(PV_MX in (3, 4)):
                lane_tok = it * TILE + ts * SLOT_TOKENS + 4 * h
                vals = []
                for j in range_constexpr(4):
                    for k in range_constexpr(4):
                        v = fx.Float32(s_flat[0][j * 4 + k])
                        if const_expr(masked):
                            rel = limit_lane - lane_tok
                            tok_off = fx.Int32(8 * j + k)
                            keep = tok_off <= rel
                            if const_expr(window):
                                keep = keep & (tok_off > rel - window)
                            v = keep.select(v, neg_inf)
                        vals.append(v)
                mx = vals[0]
                for v in vals[1:]:
                    mx = fx.maxnumf(mx, v)
                rm = _row_max2_h(mx)
                row_valid = rm > neg_inf
                st = list(state)
                if const_expr(PV_MX == 4):
                    rm_exp = row_valid.select(
                        fx.fma(rm, eff_scale(0), -scaled_ref(state[0], 0)), zero
                    )
                    over = row_valid & (
                        (state[0] <= neg_inf)
                        | (rm_exp > fx.Float32(MX_RESCALE_LOG2))
                    )
                else:
                    over = mx > state[0] + resc_raw(0)
                if any_lane(over):
                    st = rescale(st, [mx], [rm])
                neg_ref = -scaled_ref(st[0], 0)
                sc_l = eff_scale(0)
                x_safe = row_valid.select(fx.fma(rm, sc_l, neg_ref), zero)
                t = x_safe.to(fx.Int32)
                floor_i = t - (t.to(fx.Float32) > x_safe).select(
                    fx.Int32(1), fx.Int32(0)
                )
                s = floor_i + fx.Int32(120)
                s = (s < fx.Int32(1)).select(fx.Int32(1), s)
                s = (s > fx.Int32(254)).select(fx.Int32(254), s)
                s = row_valid.select(s, fx.Int32(127))
                offset = neg_ref + (fx.Int32(127) - s).to(fx.Float32)
                if const_expr(PV_MX == 4 and k_stage_next is not None):
                    k_next_stage, _ = stage_bases(k_stage_next)
                    n_kk = D // 64
                    n_k_reads = 2 * n_kk
                    k_read_at = {
                        (i * len(vals)) // n_k_reads: i
                        for i in range_constexpr(n_k_reads)
                    }
                    k_raw = [None] * n_k_reads
                    if const_expr(EXPCODE):
                        # Schraudolph fp8 e4m3 code of 2^x is ~ 8x + 55.655;
                        # guard !row_valid so 8 * (-inf/unset) doesn't overflow.
                        scale_ec = fx.Float32(8.0) * sc_l
                        offset_ec = row_valid.select(
                            fx.fma(fx.Float32(8.0), offset, fx.Float32(55.655)), zero
                        )
                    p = []
                    for idx, v in enumerate(vals):
                        if const_expr(EXPCODE):
                            p.append(fx.Float32(fx.fma(v, scale_ec, offset_ec)))
                        else:
                            p.append(
                                fx.Float32(
                                    fx.exp2(fx.fma(v, sc_l, offset), fastmath="fast")
                                )
                            )
                        if const_expr(idx in k_read_at):
                            ri = k_read_at[idx]
                            k_raw[ri] = lds.load(
                                k_next_stage[ri % 2] + k_imm[ri // 2], fx.Int32, 4
                            )
                else:
                    if const_expr(EXPCODE):
                        # Schraudolph fp8 e4m3 code of 2^x is ~ 8x + 55.655;
                        # guard !row_valid so 8 * (-inf/unset) doesn't overflow.
                        scale_ec = fx.Float32(8.0) * sc_l
                        offset_ec = row_valid.select(
                            fx.fma(fx.Float32(8.0), offset, fx.Float32(55.655)), zero
                        )
                        p = [
                            fx.Float32(fx.fma(v, scale_ec, offset_ec))
                            for v in vals
                        ]
                    else:
                        p = [
                            fx.Float32(fx.exp2(fx.fma(v, sc_l, offset), fastmath="fast"))
                            for v in vals
                        ]
                if const_expr(EXPCODE):
                    undef_i32 = llvm.mlir_undef(T.i32)
                    p_words = [undef_i32] * 4
                    for b in range_constexpr(4):
                        b_idx = fx.Int32(b).ir_value()
                        for j in range_constexpr(4):
                            p_words[j] = llvm.call_intrinsic(
                                T.i32,
                                "llvm.amdgcn.cvt.pk.u8.f32",
                                [p[4 * j + b].ir_value(), b_idx, p_words[j]],
                                [],
                                [],
                            )
                    p_words = [fx.Int32(w) for w in p_words]
                    if const_expr(not LSUM_MFMA):
                        # Decode each packed fp8 e4m3 code c (c >= 8 -> bitcast((c << 20) + 0x3c000000);
                        # c < 8 -> 0) so lane_sum matches the P that O uses without exp2.
                        c_bias = fx.Int32(0x3C000000)
                        c_min = fx.Int32(8)
                        c_mask = fx.Int32(0xFF)
                        p_vals = []
                        for j in range_constexpr(4):
                            w = p_words[j]
                            for b in range_constexpr(4):
                                c = (
                                    (w & c_mask)
                                    if b == 0
                                    else ((w >> fx.Int32(8 * b)) & c_mask)
                                )
                                v_bits = (c << fx.Int32(20)) + c_bias
                                p_vals.append(
                                    (c >= c_min).select(v_bits.bitcast(fx.Float32), zero)
                                )
                        lane_sum = p_vals[0]
                        for val in p_vals[1:]:
                            lane_sum = lane_sum + val
                        inv_mult = (s << fx.Int32(23)).bitcast(fx.Float32)
                        st[1] = fx.fma(lane_sum, inv_mult, st[1])
                else:
                    if const_expr(PV_MX in (3, 4) and not LSUM_MFMA):
                        lane_sum = p[0]
                        for val in p[1:]:
                            lane_sum = lane_sum + val
                        inv_mult = (s << fx.Int32(23)).bitcast(fx.Float32)
                        st[1] = fx.fma(lane_sum, inv_mult, st[1])
                    p_words = []
                    for j in range_constexpr(4):
                        lo = fx.rocdl.cvt_pk_fp8_f32(
                            T.i32,
                            p[4 * j + 0],
                            p[4 * j + 1],
                            llvm.mlir_undef(T.i32),
                            False,
                        )
                        p_words.append(
                            fx.Int32(
                                fx.rocdl.cvt_pk_fp8_f32(
                                    T.i32, p[4 * j + 2], p[4 * j + 3], lo, True
                                )
                            )
                        )
                p_op = fx.Vector.from_elements(
                    p_words + [p_buf[0][i] for i in range_constexpr(4, 8)],
                    dtype=fx.Int32,
                )
                if const_expr(PV_MX == 4 and k_stage_next is not None):
                    k_preloaded = [
                        fx.Vector.from_elements(
                            [k_raw[2 * kk][i] for i in range_constexpr(4)]
                            + [k_raw[2 * kk + 1][i] for i in range_constexpr(4)],
                            dtype=fx.Int32,
                        )
                        for kk in range_constexpr(D // 64)
                    ]
                    return st, [(p_op, s)], k_preloaded
                return st, [(p_op, s)]
            lane_tok = it * TILE + ts * SLOT_TOKENS + g * 4
            scores = []
            lmax = []
            for m in range_constexpr(M):
                vals = []
                for c in range_constexpr(CH):
                    for i in range_constexpr(4):
                        v = fx.Float32(s_flat[m * CH + c][i])
                        if const_expr(masked):
                            rel = limit[m] - lane_tok
                            keep = fx.Int32(c * 16 + i) <= rel
                            if const_expr(window):
                                keep = keep & (fx.Int32(c * 16 + i) > rel - window)
                            v = keep.select(v, neg_inf)
                        vals.append(v)
                mx = vals[0]
                for v in vals[1:]:
                    mx = fx.maxnumf(mx, v)
                scores.append(vals)
                lmax.append(mx)
            if const_expr(PV_MX):
                rowmax_raw = [_row_max4(lmax[m]) for m in range_constexpr(M)]
            over = lmax[0] > state[0] + resc_raw(0)
            for m in range_constexpr(1, M):
                over = over | (lmax[m] > state[m] + resc_raw(m))
            st = list(state)
            if any_lane(over):
                st = rescale(st, lmax, rowmax_raw if const_expr(PV_MX) else None)

            # One B operand per chunk pair (8 tokens a lane), or the chunk.
            width = 4 if CH == 1 else 8
            p_ops = []
            p_words_all = []
            p_scales_all = []
            neg_refs = [-scaled_ref(st[m], m) for m in range_constexpr(M)]
            for m in range_constexpr(M):
                neg_ref = neg_refs[m]
                sc_m = eff_scale(m)
                if const_expr(PV_MX):
                    # Quantize P per (row l16, wave's 16*CH tokens) to MXFP8
                    # from the raw score max before exp2, folding 2^(127 - s)
                    # into the exp2 offset.
                    rm = rowmax_raw[m]
                    row_valid = rm > neg_inf
                    x_safe = row_valid.select(fx.fma(rm, sc_m, neg_ref), zero)
                    t = x_safe.to(fx.Int32)
                    floor_i = t - (t.to(fx.Float32) > x_safe).select(
                        fx.Int32(1), fx.Int32(0)
                    )
                    s = floor_i + fx.Int32(120)
                    s = (s < fx.Int32(1)).select(fx.Int32(1), s)
                    s = (s > fx.Int32(254)).select(fx.Int32(254), s)
                    s = row_valid.select(s, fx.Int32(127))
                    offset = neg_ref + (fx.Int32(127) - s).to(fx.Float32)
                    p = [
                        fx.Float32(fx.exp2(fx.fma(v, sc_m, offset), fastmath="fast"))
                        for v in scores[m]
                    ]
                    lane_sum = p[0]
                    for val in p[1:]:
                        lane_sum = lane_sum + val
                    inv_mult = (s << fx.Int32(23)).bitcast(fx.Float32)
                    st[M + m] = fx.fma(lane_sum, inv_mult, st[M + m])
                    p_words = []
                    for c in range_constexpr(CH):
                        lo = fx.rocdl.cvt_pk_fp8_f32(
                            T.i32,
                            p[4 * c + 0],
                            p[4 * c + 1],
                            llvm.mlir_undef(T.i32),
                            False,
                        )
                        p_words.append(
                            fx.Int32(
                                fx.rocdl.cvt_pk_fp8_f32(
                                    T.i32, p[4 * c + 2], p[4 * c + 3], lo, True
                                )
                            )
                        )
                    if const_expr(PV_MX == 2):
                        p_words_all.append(p_words)
                        p_scales_all.append(fx.Int32(s))
                    else:
                        p_op = fx.Vector.from_elements(
                            p_words + [p_buf[m][i] for i in range_constexpr(CH, 8)],
                            dtype=fx.Int32,
                        )
                        p_ops.append((p_op, fx.Int32(s)))
                else:
                    p = []
                    for v in scores[m]:
                        e = fx.Float32(
                            fx.exp2(fx.fma(v, sc_m, neg_ref), fastmath="fast")
                        )
                        p.append(e)
                        st[M + m] = st[M + m] + e
                        if const_expr(len(p) % width == 0):
                            p_ops.append(
                                fx.Vector.from_elements(
                                    p[len(p) - width :], dtype=fx.Float32
                                ).to(fx.BFloat16)
                            )
            if const_expr(PV_MX == 2):
                p_swapped = [
                    _permlane_swap(
                        fx.rocdl.permlane16_swap, p_words_all[0][c], p_words_all[1][c]
                    )
                    for c in range_constexpr(CH)
                ]
                p_op = fx.Vector.from_elements(
                    [p_swapped[c][0] for c in range_constexpr(CH)]
                    + [p_swapped[c][1] for c in range_constexpr(CH)]
                    + [p_buf[0][i] for i in range_constexpr(2 * CH, 8)],
                    dtype=fx.Int32,
                )
                p_scale, _ = _permlane_swap(
                    fx.rocdl.permlane16_swap, p_scales_all[0], p_scales_all[1]
                )
                p_ops.append((p_op, p_scale))
            return st, p_ops

        if const_expr(not PV_MX):
            v_tr_atom = fx.make_copy_atom(
                fx.rocdl.cdna4.LDSReadTrans(16, 64), fx.BFloat16
            )
            v_tr_layout = fx.make_layout(4, 1)

        def pv(stage, p_flat, st, v_buf=None):
            """O += P V for a stage; the transpose read gives lane j dim j of
            tokens 4g + k, k = 0..3, in its 16-lane group."""
            _, v_stage = stage_bases(stage)
            pairs = max(CH // 2, 1)

            if const_expr(PV_MX in (2, 3, 4)):
                num_ml = 2 if PV_MX in (3, 4) else 2 * M
                o_acc = [st[num_ml + nb32] for nb32 in range_constexpr(NB32)]
                v_buf = list(v_buf)

                def v_parts32(nb32):
                    words = []
                    for b in range_constexpr(2):
                        raw = fx.rocdl.ds_read_tr8_b64(
                            fx.Vector.make_type(2, fx.Int32),
                            lds.pointer(v_stage[nb32 * 2 + b], fx.Int32).llvm_ptr,
                        ).result
                        v = fx.Vector(raw)
                        words.append(v[0])
                        words.append(v[1])
                    slot_i = nb32 % 2
                    v_buf[slot_i] = fx.Vector.from_elements(
                        words + [v_buf[slot_i][i] for i in range_constexpr(4, 8)],
                        dtype=fx.Int32,
                    )
                    return v_buf[slot_i]

                p_op, p_scale = p_flat[0]
                v_cur = v_parts32(0)
                for nb32 in range_constexpr(NB32):
                    v_op = v_cur
                    v_cur = v_parts32(nb32 + 1) if nb32 + 1 < NB32 else None
                    o_acc[nb32] = mfma_fp8_32(
                        o_acc[nb32],
                        v_op,
                        p_op,
                        scale_a=neutral_e8m0,
                        scale_b=p_scale,
                    )
                if const_expr(LSUM_MFMA):
                    l_acc = mfma_fp8_32(
                        st[1],
                        ones_fp8,
                        p_op,
                        scale_a=neutral_e8m0,
                        scale_b=p_scale,
                    )
                    return [st[0], l_acc] + o_acc + v_buf
                return st[:num_ml] + o_acc + v_buf

            o_acc = [
                [st[2 * M + m * NB + nb] for nb in range_constexpr(NB)]
                for m in range_constexpr(M)
            ]

            if const_expr(PV_MX):
                v_buf = list(v_buf)

                def v_parts(nb):
                    words = []
                    for b in range_constexpr(CH // 2):
                        raw = fx.rocdl.ds_read_tr8_b64(
                            fx.Vector.make_type(2, fx.Int32),
                            lds.pointer(v_stage[nb] + v_imm[b], fx.Int32).llvm_ptr,
                        ).result
                        v = fx.Vector(raw)
                        words.append(v[0])
                        words.append(v[1])
                    slot_i = nb % 2
                    v_buf[slot_i] = fx.Vector.from_elements(
                        words + [v_buf[slot_i][i] for i in range_constexpr(CH, 8)],
                        dtype=fx.Int32,
                    )
                    return v_buf[slot_i]

                v_cur = v_parts(0)
                for nb in range_constexpr(NB):
                    v_op = v_cur
                    v_cur = v_parts(nb + 1) if nb + 1 < NB else None
                    for m in range_constexpr(M):
                        p_op, p_scale = p_flat[m]
                        o_acc[m][nb] = mfma_fp8(
                            o_acc[m][nb],
                            v_op,
                            p_op,
                            scale_a=neutral_e8m0,
                            scale_b=p_scale,
                        )
            else:
                def v_parts(nb):
                    parts = []
                    for c in range_constexpr(CH):
                        v_reg = fx.make_rmem_tensor(v_tr_layout, fx.BFloat16)
                        v_src = lds.pointer(v_stage[nb] + v_imm[c], fx.BFloat16)
                        fx.copy(v_tr_atom, fx.make_view(v_src, v_tr_layout), v_reg)
                        parts.append(fx.Vector(v_reg.load()))
                    return parts

                v_cur = v_parts(0)
                for nb in range_constexpr(NB):
                    parts = v_cur
                    v_cur = v_parts(nb + 1) if nb + 1 < NB else None
                    for m in range_constexpr(M):
                        if const_expr(CH > 1):
                            for j in range_constexpr(CH // 2):
                                v_op = fx.Vector.from_elements(
                                    [
                                        parts[2 * j + c][i]
                                        for c in range_constexpr(2)
                                        for i in range_constexpr(4)
                                    ],
                                    dtype=fx.BFloat16,
                                )
                                o_acc[m][nb] = mfma(
                                    mma_k32, o_acc[m][nb], v_op, p_flat[m * pairs + j]
                                )
                        else:
                            o_acc[m][nb] = mfma(
                                mma_k16, o_acc[m][nb], parts[0], p_flat[m]
                            )
            out = st[: 2 * M] + [
                o_acc[m][nb] for m in range_constexpr(M) for nb in range_constexpr(NB)
            ]
            if const_expr(PV_MX):
                out = out + v_buf
            return out

        V_CVT_CHUNKS = (TILE * V_CPR) // (NWAVES * WAVE)
        if const_expr(IS_FP8 and not PV_MX):
            assert V_CVT_CHUNKS * NWAVES * WAVE == TILE * V_CPR

        def convert_v(stage):
            stage_off = stage * STAGE
            v_fp8_base = stage_off + K_STAGE
            v_bf16_base = stage_off + K_STAGE + V_FP8_STAGE
            unit_f32 = fx.Float32(1.0)
            for ci in range_constexpr(V_CVT_CHUNKS):
                chunk_idx = ci * (NWAVES * WAVE) + tid
                tok = chunk_idx // V_CPR
                vc = chunk_idx % V_CPR
                src_off = v_fp8_base + tok * V_ROW + (vc ^ (tok & 7)) * 16
                raw = lds.load(src_off, fx.Int32, 4)
                dst_off = (
                    v_bf16_base
                    + tok * V_BF16_ROW
                    + ((vc * 2) ^ ((tok & 7) << 1)) * 16
                )
                for half in range_constexpr(2):
                    i32s = []
                    for w in range_constexpr(2):
                        word = raw[half * 2 + w]
                        for hi in (False, True):
                            pr = fx.Vector(
                                fx.rocdl.cvt_scalef32_pk_bf16_fp8(
                                    T.vec(2, T.bf16),
                                    word.ir_value(),
                                    unit_f32.ir_value(),
                                    hi,
                                )
                            )
                            i32s.append(pr.bitcast(fx.Int32)[0])
                    lds.store(
                        dst_off + half * 16,
                        fx.Int32,
                        fx.Vector.from_elements(i32s, dtype=fx.Int32),
                    )

        def step(it, state, masked):
            rel = it - t_begin
            stage = rel % stages
            if issuer == rel % ISSUERS:
                fx.rocdl.s_waitcnt(vmcnt=0)
            gpu.barrier()
            nxt = it + (stages - 1)
            nxt_stage = (rel + (stages - 1)) % stages
            # Tile it + ISSUERS has tile it's issuers.
            if (issuer == rel % ISSUERS) & (nxt < t_end):
                issue(nxt, nxt_stage)
            if const_expr(IS_FP8 and not PV_MX and not skip_v_convert):
                convert_v(stage)
                gpu.barrier()
            s_flat = qk(stage)
            if const_expr(PV_MX):
                p_buf_n = 1 if const_expr(PV_MX in (2, 3, 4)) else M
                st, p_flat = soft(
                    it, s_flat, state[:STATE], masked, state[STATE : STATE + p_buf_n]
                )
                out_st = pv(
                    stage, p_flat, st, state[STATE + p_buf_n : STATE + p_buf_n + 2]
                )
                return out_st[:STATE] + [p_op for p_op, _ in p_flat] + out_st[STATE:]
            st, p_flat = soft(it, s_flat, state, masked)
            return pv(stage, p_flat, st)

        def smod(x):
            return x & (stages - 1) if stages & (stages - 1) == 0 else x % stages

        def stagger_step(it, carry, masked):
            # Group 1 runs one phase behind group 0: each phase X (softmax of
            # tile i) pairs with the other group's phase Y (PV of tile i, QK of
            # tile i + 1). Tile i + LEAD reuses tile i - 1's stage once group
            # 1's PV of it ends; a group waits for its tile two slots before
            # the first QK, when that tile is its only one in flight.
            rel = it - t_begin
            state = carry[:STATE]
            s_flat = carry[STATE:]
            nxt = it + LEAD

            def gated(group, rpar, bound, fn):
                c = (grp == group) & ((rel & 1) == rpar)
                if const_expr(bound is not None):
                    c = c & bound
                if c:
                    fn()

            gated(1, (1 - LEAD) % 2, nxt < t_end, lambda: issue(nxt, smod(rel + LEAD)))
            # Group 0's tile i + LEAD - 1 takes tile i - 2's stage, free since
            # group 1's PV of it in the previous slot.
            gated(
                0,
                (1 - LEAD) % 2,
                nxt - 1 < t_end,
                lambda: issue(nxt - 1, smod(rel + LEAD - 1)),
            )
            st, p_flat = soft(it, s_flat, state, masked)
            p_flat = [_pin(p) for p in p_flat]
            sums = _pin(fx.Vector.from_elements(st[M : 2 * M], dtype=fx.Float32))
            st = st[:M] + [sums[m] for m in range_constexpr(M)] + st[2 * M :]
            gated(0, 1, None, lambda: fx.rocdl.s_waitcnt(vmcnt=0))
            gpu.barrier()
            # The last tile's lookahead QK reads a stale stage; it is unused.
            state = pv(smod(rel), p_flat, st)
            s_next = qk(smod(rel + 1))
            # One MFMA wave a SIMD: keep LDS reads 8 MFMAs ahead.
            lead_reads = 8
            n_ds = (NB + KK) * CH
            n_mfma = M * NB * max(CH // 2, 1) + M * KK * CH
            fx.rocdl.sched_dsrd(lead_reads)
            for _ in range_constexpr(n_ds - lead_reads):
                fx.rocdl.sched_mfma(1)
                fx.rocdl.sched_dsrd(1)
            fx.rocdl.sched_mfma(n_mfma - (n_ds - lead_reads))
            gated(1, 1, None, lambda: fx.rocdl.s_waitcnt(vmcnt=0))
            gpu.barrier()
            return list(state) + list(s_next)

        def pipe_step(it, carry, masked):
            # Software-pipelined pv_mx in (3, 4) tile loop:
            # - pv_mx == 4: soft(t) interleaves K(t+1) LDS reads, then QK(t+1),
            #   then PV(t) + l(t) MFMA, so soft(t+1) never waits on QK(t+1) and
            #   QK(t+1) never waits on K LDS reads.
            # - pv_mx == 3: QK(t+1), soft(t), PV(t).
            rel = it - t_begin
            state = carry[: STATE + 3]
            s_cur = carry[STATE + 3 :]
            if issuer == (rel + 1) % ISSUERS:
                fx.rocdl.s_waitcnt(vmcnt=0)
            gpu.barrier()
            nxt = it + LEAD
            nxt_stage = smod(rel + LEAD)
            if (issuer == (rel + LEAD) % ISSUERS) & (nxt < t_end):
                issue(nxt, nxt_stage)
            if const_expr(PV_MX == 4):
                st, p_flat, k_preloaded = soft(
                    it,
                    s_cur,
                    state[:STATE],
                    masked,
                    state[STATE : STATE + 1],
                    k_stage_next=smod(rel + 1),
                )
                s_next = qk(smod(rel + 1), k_preloaded=k_preloaded)
            else:
                s_next = qk(smod(rel + 1))
                st, p_flat = soft(
                    it, s_cur, state[:STATE], masked, state[STATE : STATE + 1]
                )
            out_st = pv(
                smod(rel), p_flat, st, state[STATE + 1 : STATE + 3]
            )
            return (
                out_st[:STATE]
                + [p_op for p_op, _ in p_flat]
                + out_st[STATE:]
                + list(s_next)
            )

        if const_expr(stagger):
            # Prologue: tile 0 ready for group 0's QK, then group 1 falls one
            # phase behind.
            if grp == 0:
                fx.rocdl.s_waitcnt(vmcnt=0)
            gpu.barrier()
            if grp == 1:
                gpu.barrier()
            s0 = qk(0)
            if grp == 1:
                fx.rocdl.s_waitcnt(vmcnt=0)
            gpu.barrier()
            carry = list(init) + list(s0)
            for tile_i, c_in in range(t_begin, t_split, 1, init=carry):
                c_mid = yield stagger_step(fx.Int32(tile_i), c_in, False)
            for tile_i, c_in in range(t_split, t_end, 1, init=c_mid):
                c_out = yield stagger_step(fx.Int32(tile_i), c_in, True)
            results = c_out[:STATE]
            if grp == 0:
                gpu.barrier()
        elif const_expr(PIPE):
            if issuer == 0:
                fx.rocdl.s_waitcnt(vmcnt=0)
            gpu.barrier()
            s0 = qk(0)
            carry = list(init) + list(s0)
            t_loop_end = t_end - 1
            t_loop_split = (t_split < t_loop_end).select(t_split, t_loop_end)
            for tile_i, c_in in range(t_begin, t_loop_split, 1, init=carry):
                c_mid = yield pipe_step(fx.Int32(tile_i), c_in, False)
            for tile_i, c_in in range(t_loop_split, t_loop_end, 1, init=c_mid):
                c_out = yield pipe_step(fx.Int32(tile_i), c_in, True)

            def _pipe_epilogue():
                state_last = c_out[: STATE + 3]
                s_last = c_out[STATE + 3 :]
                st_last, p_last = soft(
                    t_loop_end,
                    s_last,
                    state_last[:STATE],
                    True,
                    state_last[STATE : STATE + 1],
                )
                out_last = pv(
                    smod(t_loop_end - t_begin),
                    p_last,
                    st_last,
                    state_last[STATE + 1 : STATE + 3],
                )
                return (
                    out_last[:STATE]
                    + [p_op for p_op, _ in p_last]
                    + out_last[STATE:]
                )

            results = init
            if t_begin < t_end:
                results = _pipe_epilogue()
        else:
            for tile_i, state in range(t_begin, t_split, 1, init=init):
                interior = yield step(fx.Int32(tile_i), state, False)
            for tile_i, state in range(t_split, t_end, 1, init=interior):
                results = yield step(fx.Int32(tile_i), state, True)

        final = results
        fx.rocdl.s_waitcnt(vmcnt=0)
        gpu.barrier()

        if const_expr(PV_MX in (3, 4)):
            m_row = final[0] * eff_scale(0)
            l_row = (
                fx.Float32(final[1][0])
                if const_expr(LSUM_MFMA)
                else final[1] + fx.Float32(fx.gpu.shuffle_xor(final[1], 32, WAVE))
            )
            m_swap = fx.Float32(fx.gpu.shuffle_xor(m_row, 16, WAVE))
            l_swap = fx.Float32(fx.gpu.shuffle_xor(l_row, 16, WAVE))
            is_m1 = (g & 1) != 0
            m_fin = [is_m1.select(m_swap, m_row), is_m1.select(m_row, m_swap)]
            l_fin = [is_m1.select(l_swap, l_row), is_m1.select(l_row, l_swap)]
        else:
            m_fin = [final[m] * eff_scale(m) for m in range_constexpr(M)]
            l_fin = []
            for m in range_constexpr(M):
                lr = final[M + m]
                for sh in (16, 32):
                    lr = lr + fx.Float32(fx.gpu.shuffle_xor(lr, sh, WAVE))
                l_fin.append(lr)
        if const_expr(PV_MX in (2, 3, 4)):
            # Convert O from 32x32x64 accumulator layout to per-(m, nb16) layout
            # once per task via free LDS stage buffers (4 KiB per wave, 32 KiB total).
            num_ml = 2 if PV_MX in (3, 4) else 2 * M
            o_fin = [[None] * NB for _ in range_constexpr(M)]
            wave_o_base = warp * (32 * 32 * 4)
            for nb32 in range_constexpr(NB32):
                o_vec = final[num_ml + nb32]
                for j in range_constexpr(4):
                    lds.store(
                        wave_o_base
                        + (n32 * 32 + ((j * 2 + h) ^ (n32 & 7)) * 4) * 4,
                        fx.Float32,
                        fx.Vector.from_elements(
                            [o_vec[j * 4 + k] for k in range_constexpr(4)],
                            dtype=fx.Float32,
                        ),
                    )
                gpu.barrier()
                for m in range_constexpr(M):
                    row32 = m * 16 + l16
                    for sub in range_constexpr(2):
                        o_fin[m][nb32 * 2 + sub] = lds.load(
                            wave_o_base
                            + (row32 * 32 + ((sub * 4 + g) ^ (row32 & 7)) * 4) * 4,
                            fx.Float32,
                            4,
                        )
        else:
            o_fin = [
                [final[2 * M + m * NB + nb] for nb in range_constexpr(NB)]
                for m in range_constexpr(M)
            ]

        def scratch(slot_i):
            return ((slot_i - 1) * R + rb) * MERGE_RB

        def write_partial():
            base = scratch(ts)
            for m in range_constexpr(M):
                for nb in range_constexpr(NB):
                    lds.store(
                        base + ((m * 16 + l16) * DV + nb * 16 + g * 4) * 4,
                        fx.Float32,
                        o_fin[m][nb],
                    )
                # Every lane group holds the row's m and l; duplicate stores agree.
                lds.store(
                    base + MERGE_O + (m * 16 + l16) * 4,
                    fx.Float32,
                    fx.Vector.from_elements([m_fin[m]], dtype=fx.Float32),
                )
                lds.store(
                    base + MERGE_O + M * 64 + (m * 16 + l16) * 4,
                    fx.Float32,
                    fx.Vector.from_elements([l_fin[m]], dtype=fx.Float32),
                )

        def merge_store():
            partial = kv_h * work_capacity + slot
            # Per-partial resources: padded rows land past them and are dropped.
            pout_t = ptr_buf_tensor(
                _uni64(buf_base_i64(pout_ptr) + fx.Int64(partial) * (ROWS * DV * 2)),
                fx.BFloat16,
                unit_elems=4,
                num_records_bytes=ROWS * DV * 2,
            )
            if const_expr(window or DIRECT):
                # The sequence's valid query rows of out; padded rows drop.
                row_bytes = n_kv * (GQA * DV * 2)
                pout_t = ptr_buf_tensor(
                    _uni64(
                        buf_base_i64(out_ptr)
                        + fx.Int64(first_row) * fx.Int64(row_bytes)
                    ),
                    fx.BFloat16,
                    unit_elems=4,
                    num_records_bytes=fx.Int64(_uni(valid * row_bytes)),
                )
            pmax_t = ptr_buf_tensor(
                _uni64(buf_base_i64(pmax_ptr) + fx.Int64(partial) * (ROWS * 4)),
                fx.Float32,
                num_records_bytes=ROWS * 4,
            )
            psum_t = ptr_buf_tensor(
                _uni64(buf_base_i64(psum_ptr) + fx.Int64(partial) * (ROWS * 4)),
                fx.Float32,
                num_records_bytes=ROWS * 4,
            )
            for m in range_constexpr(M):
                ms = [m_fin[m]]
                ls = [l_fin[m]]
                for j in range_constexpr(1, S):
                    base = scratch(j)
                    ms.append(
                        lds.load(base + MERGE_O + (m * 16 + l16) * 4, fx.Float32, 1)[0]
                    )
                    ls.append(
                        lds.load(
                            base + MERGE_O + M * 64 + (m * 16 + l16) * 4, fx.Float32, 1
                        )[0]
                    )
                mm = ms[0]
                for v in ms[1:]:
                    mm = fx.maxnumf(mm, v)
                if const_expr(SINK_T is not None):
                    # The sink is one more zero-value logit of the row.
                    sink = fx.Float32(
                        fx.ptr_load(
                            fx.add_offset(
                                fx.recast_iter(SINK_T, sinks_ptr), kv_h * GQA + l16
                            ),
                            result_type=fx.Vector.make_type(1, SINK_T),
                        )[0]
                    ) * fx.Float32(LOG2E)
                    mm = fx.maxnumf(mm, sink)
                safe = (mm > neg_inf).select(mm, zero)
                ws = [fx.Float32(fx.exp2(v - safe, fastmath="fast")) for v in ms]
                lt = ls[0] * ws[0]
                for j in range_constexpr(1, S):
                    lt = lt + ls[j] * ws[j]
                if const_expr(SINK_T is not None):
                    lt = lt + fx.Float32(fx.exp2(sink - safe, fastmath="fast"))
                inv = (lt > zero).select(_rcp(lt), zero)
                wb = [fx.full(4, w * inv, fx.Float32) for w in ws]
                row = queries[m] * GQA + l16
                if const_expr(window or DIRECT):
                    # Row of query q, head h in out [tokens, KV heads * GQA, DV].
                    row = (queries[m] * n_kv + kv_h) * GQA + l16
                if const_expr(IS_FP8):
                    v_scale = fx.full(4, v_descale_f32, fx.Float32)
                for nb in range_constexpr(NB):
                    o = o_fin[m][nb] * wb[0]
                    for j in range_constexpr(1, S):
                        o1 = lds.load(
                            scratch(j) + ((m * 16 + l16) * DV + nb * 16 + g * 4) * 4,
                            fx.Float32,
                            4,
                        )
                        o = o + o1 * wb[j]
                    if const_expr(IS_FP8):
                        o = o * v_scale
                    buf_copy_store(
                        pout_t,
                        row * (DV // 4) + nb * 4 + g,
                        o.to(fx.BFloat16),
                        fx.BFloat16,
                        unit_elems=4,
                        cache_modifier=OAUX,
                    )
                if const_expr(not (window or DIRECT)):
                    buf_copy_store(
                        pmax_t,
                        row,
                        fx.Float32(mm * fx.Float32(1.0 / LOG2E)),
                        fx.Float32,
                    )
                    buf_copy_store(psum_t, row, fx.Float32(lt), fx.Float32)

        if const_expr(S > 1):
            if ts > 0:
                write_partial()
            gpu.barrier()
            if ts == 0:
                merge_store()
        else:
            merge_store()
        # The next task's ring fill reuses the merge scratch.
        gpu.barrier()

    @flyc.jit
    def _run_planned(
        pmax_ptr: fx.Pointer,
        psum_ptr: fx.Pointer,
        pout_ptr: fx.Pointer,
        query_ptr: fx.Pointer,
        key_cache_ptr: fx.Pointer,
        value_cache_ptr: fx.Pointer,
        block_tables_ptr: fx.Pointer,
        max_blocks_per_seq: fx.Int32,
        stride_q_row: fx.Int32,
        stride_q_head: fx.Int32,
        work_info_ptr: fx.Pointer,
        work_capacity: fx.Int32,
        query_map_ptr: fx.Pointer,
        out_ptr: fx.Pointer,
        k_descale_ptr: fx.Pointer,
        v_descale_ptr: fx.Pointer,
    ):
        work = fx.recast_iter(fx.Int32, work_info_ptr)

        def load_task(slot):
            return fx.ptr_load(
                fx.add_offset(work, slot * 4),
                result_type=fx.Vector.make_type(4, fx.Int32),
            )

        if const_expr(PAIR):
            # Slots 2x and 2x + 1; a sequence's adjacent tasks run as one range.
            first = fx.Int32(fx.block_idx.x) * 2
            second = first + 1
            has_second = second < work_capacity
            ta = load_task(first)
            tb = load_task(has_second.select(second, first))
            a_start = fx.Int32(ta[1])
            a_end = fx.Int32(ta[2])
            b_start = fx.Int32(tb[1])
            b_end = fx.Int32(tb[2])
            fuse = (
                has_second
                & (fx.Int32(ta[0]) == fx.Int32(tb[0]))
                & (a_end == b_start)
                & (a_start < a_end)
                & (b_start < b_end)
            )
            # One _task call site (it owns the LDS allocation): run 0 is the
            # first slot or the fused range, run 1 the unfused second slot.
            no_work = fx.Int32(0)
            second_live = has_second & ~fuse
            first_end = fuse.select(b_end, a_end)
            second_start = second_live.select(b_start, no_work)
            second_end = second_live.select(b_end, no_work)
            for run_i in range(0, 2, 1):
                is_first = fx.Int32(run_i) == 0
                start = is_first.select(a_start, second_start)
                end = is_first.select(first_end, second_end)
                if start < end:
                    _task(
                        pmax_ptr,
                        psum_ptr,
                        pout_ptr,
                        query_ptr,
                        key_cache_ptr,
                        value_cache_ptr,
                        block_tables_ptr,
                        query_map_ptr,
                        max_blocks_per_seq,
                        stride_q_row,
                        stride_q_head,
                        is_first.select(fx.Int32(ta[0]), fx.Int32(tb[0])),
                        start,
                        end,
                        is_first.select(fx.Int32(ta[3]), fx.Int32(tb[3])),
                        is_first.select(first, second),
                        work_capacity,
                        out_ptr,
                        pout_ptr,
                        fx.Int32(0),
                        k_descale_ptr,
                        v_descale_ptr,
                    )
            if fuse:
                # Zero weight and zero output: the reducer scales output by weight.
                tid = fx.Int32(fx.thread_idx.x)
                partial = fx.Int32(fx.block_idx.y) * work_capacity + second
                row = partial * ROWS + tid % ROWS
                fx.ptr_store(
                    fx.Vector.from_elements(
                        [fx.Float32(float("-inf"))], dtype=fx.Float32
                    ),
                    fx.add_offset(fx.recast_iter(fx.Float32, pmax_ptr), row),
                )
                fx.ptr_store(
                    fx.Vector.from_elements([fx.Float32(0.0)], dtype=fx.Float32),
                    fx.add_offset(fx.recast_iter(fx.Float32, psum_ptr), row),
                )
                pout = fx.recast_iter(fx.BFloat16, pout_ptr)
                chunks = ROWS * DV // 8
                for j in range_constexpr(-(-chunks // (NWAVES * WAVE))):
                    idx = j * NWAVES * WAVE + tid
                    # Overflow lanes rewrite the last chunk with the same zeros.
                    idx = (idx < chunks).select(idx, chunks - 1)
                    fx.ptr_store(
                        fx.full(8, 0.0, fx.BFloat16),
                        fx.add_offset(pout, partial * (ROWS * DV) + idx * 8),
                    )
        else:
            slot = fx.Int32(fx.block_idx.x)
            task = load_task(slot)
            start = fx.Int32(task[1])
            end = fx.Int32(task[2])
            if start < end:
                _task(
                    pmax_ptr,
                    psum_ptr,
                    pout_ptr,
                    query_ptr,
                    key_cache_ptr,
                    value_cache_ptr,
                    block_tables_ptr,
                    query_map_ptr,
                    max_blocks_per_seq,
                    stride_q_row,
                    stride_q_head,
                    fx.Int32(task[0]),
                    start,
                    end,
                    fx.Int32(task[3]),
                    slot,
                    work_capacity,
                    out_ptr,
                    pout_ptr,
                    fx.Int32(0),
                    k_descale_ptr,
                    v_descale_ptr,
                )

    @flyc.jit
    def _run_window(
        out_ptr: fx.Pointer,
        query_ptr: fx.Pointer,
        key_cache_ptr: fx.Pointer,
        value_cache_ptr: fx.Pointer,
        block_tables_ptr: fx.Pointer,
        max_blocks_per_seq: fx.Int32,
        stride_q_row: fx.Int32,
        stride_q_head: fx.Int32,
        contexts_ptr: fx.Pointer,
        sinks_ptr: fx.Pointer,
        query_map_ptr: fx.Pointer,
        num_kv_heads: fx.Int32,
        k_descale_ptr: fx.Pointer,
        v_descale_ptr: fx.Pointer,
    ):
        seq = fx.Int32(fx.block_idx.x)
        context = _uni(
            fx.Int32(
                fx.ptr_load(
                    fx.add_offset(
                        fx.recast_iter(fx.Int32, contexts_ptr),
                        seq // SPLIT if const_expr(SPLIT > 1) else seq,
                    ),
                    result_type=fx.Vector.make_type(1, fx.Int32),
                )[0]
            )
        )
        if const_expr(SPLIT > 1):
            # Query block j of a sequence ends SPLIT - 1 - j blocks early.
            context = context - (SPLIT - 1 - seq % SPLIT) * QLEN
        # Unguarded, so the loads overlap: an empty pseudo-sequence runs no
        # tiles and its zero-record output resource drops the stores.
        _task(
            out_ptr,
            out_ptr,
            out_ptr,
            query_ptr,
            key_cache_ptr,
            value_cache_ptr,
            block_tables_ptr,
            query_map_ptr,
            max_blocks_per_seq,
            stride_q_row,
            stride_q_head,
            seq,
            fx.Int32(0),
            fx.Int32(0),
            context,
            fx.Int32(0),
            fx.Int32(0),
            out_ptr,
            sinks_ptr,
            num_kv_heads,
            k_descale_ptr,
            v_descale_ptr,
        )

    def _grid_x(work_capacity):
        # Outside the JIT rewriter, which would make the branch dynamic.
        return (work_capacity + 1) // 2 if PAIR else work_capacity

    if IS_FP8:

        @flyc.kernel(name=kernel_name, known_block_size=(NWAVES * WAVE, 1, 1))
        def pa_decode_pingpong_kernel(
            pmax_ptr: fx.Pointer,
            psum_ptr: fx.Pointer,
            pout_ptr: fx.Pointer,
            query_ptr: fx.Pointer,
            key_cache_ptr: fx.Pointer,
            value_cache_ptr: fx.Pointer,
            block_tables_ptr: fx.Pointer,
            max_blocks_per_seq: fx.Int32,
            stride_q_row: fx.Int32,
            stride_q_head: fx.Int32,
            work_info_ptr: fx.Pointer,
            work_capacity: fx.Int32,
            query_map_ptr: fx.Pointer,
            out_ptr: fx.Pointer,
            k_descale_ptr: fx.Pointer,
            v_descale_ptr: fx.Pointer,
        ):
            _run_planned(
                pmax_ptr,
                psum_ptr,
                pout_ptr,
                query_ptr,
                key_cache_ptr,
                value_cache_ptr,
                block_tables_ptr,
                max_blocks_per_seq,
                stride_q_row,
                stride_q_head,
                work_info_ptr,
                work_capacity,
                query_map_ptr,
                out_ptr,
                k_descale_ptr,
                v_descale_ptr,
            )

        @flyc.jit
        def pa_decode_pingpong_launch(
            pmax: fx.Pointer,
            psum: fx.Pointer,
            pout: fx.Pointer,
            query: fx.Pointer,
            key_cache: fx.Pointer,
            value_cache: fx.Pointer,
            block_tables: fx.Pointer,
            out: fx.Pointer,
            max_blocks_per_seq: fx.Int32,
            num_kv_heads: fx.Int32,
            stride_q_row: fx.Int32,
            stride_q_head: fx.Int32,
            work_info: fx.Pointer,
            work_capacity: fx.Int32,
            query_map: fx.Pointer,
            k_descale: fx.Pointer,
            v_descale: fx.Pointer,
            stream: fx.Stream = fx.Stream(None),  # noqa: B008
        ):
            pa_decode_pingpong_kernel(
                pmax,
                psum,
                pout,
                query,
                key_cache,
                value_cache,
                block_tables,
                max_blocks_per_seq,
                stride_q_row,
                stride_q_head,
                work_info,
                work_capacity,
                query_map,
                out,
                k_descale,
                v_descale,
                # Packed FP32 softmax VALU stalls behind the sibling wave's MFMAs.
                value_attrs=no_packed_fp32_attrs(),
            ).launch(
                grid=(_grid_x(work_capacity), num_kv_heads, 1),
                block=(NWAVES * WAVE, 1, 1),
                stream=stream,
            )

        @flyc.kernel(name=kernel_name, known_block_size=(NWAVES * WAVE, 1, 1))
        def pa_decode_pingpong_window_kernel(
            out_ptr: fx.Pointer,
            query_ptr: fx.Pointer,
            key_cache_ptr: fx.Pointer,
            value_cache_ptr: fx.Pointer,
            block_tables_ptr: fx.Pointer,
            max_blocks_per_seq: fx.Int32,
            stride_q_row: fx.Int32,
            stride_q_head: fx.Int32,
            contexts_ptr: fx.Pointer,
            sinks_ptr: fx.Pointer,
            query_map_ptr: fx.Pointer,
            num_kv_heads: fx.Int32,
            k_descale_ptr: fx.Pointer,
            v_descale_ptr: fx.Pointer,
        ):
            _run_window(
                out_ptr,
                query_ptr,
                key_cache_ptr,
                value_cache_ptr,
                block_tables_ptr,
                max_blocks_per_seq,
                stride_q_row,
                stride_q_head,
                contexts_ptr,
                sinks_ptr,
                query_map_ptr,
                num_kv_heads,
                k_descale_ptr,
                v_descale_ptr,
            )

        @flyc.jit
        def pa_decode_pingpong_window_launch(
            out: fx.Pointer,
            query: fx.Pointer,
            key_cache: fx.Pointer,
            value_cache: fx.Pointer,
            block_tables: fx.Pointer,
            max_blocks_per_seq: fx.Int32,
            stride_q_row: fx.Int32,
            stride_q_head: fx.Int32,
            contexts: fx.Pointer,
            sinks: fx.Pointer,
            query_map: fx.Pointer,
            num_seqs: fx.Int32,
            num_kv_heads: fx.Int32,
            k_descale: fx.Pointer,
            v_descale: fx.Pointer,
            stream: fx.Stream = fx.Stream(None),  # noqa: B008
        ):
            pa_decode_pingpong_window_kernel(
                out,
                query,
                key_cache,
                value_cache,
                block_tables,
                max_blocks_per_seq,
                stride_q_row,
                stride_q_head,
                contexts,
                sinks,
                query_map,
                num_kv_heads,
                k_descale,
                v_descale,
                # Packed FP32 softmax VALU stalls behind the sibling wave's MFMAs.
                value_attrs=no_packed_fp32_attrs(),
            ).launch(
                grid=(num_seqs, num_kv_heads, 1),
                block=(NWAVES * WAVE, 1, 1),
                stream=stream,
            )

    else:

        @flyc.kernel(name=kernel_name, known_block_size=(NWAVES * WAVE, 1, 1))
        def pa_decode_pingpong_kernel(
            pmax_ptr: fx.Pointer,
            psum_ptr: fx.Pointer,
            pout_ptr: fx.Pointer,
            query_ptr: fx.Pointer,
            key_cache_ptr: fx.Pointer,
            value_cache_ptr: fx.Pointer,
            block_tables_ptr: fx.Pointer,
            max_blocks_per_seq: fx.Int32,
            stride_q_row: fx.Int32,
            stride_q_head: fx.Int32,
            work_info_ptr: fx.Pointer,
            work_capacity: fx.Int32,
            query_map_ptr: fx.Pointer,
            out_ptr: fx.Pointer,
        ):
            _run_planned(
                pmax_ptr,
                psum_ptr,
                pout_ptr,
                query_ptr,
                key_cache_ptr,
                value_cache_ptr,
                block_tables_ptr,
                max_blocks_per_seq,
                stride_q_row,
                stride_q_head,
                work_info_ptr,
                work_capacity,
                query_map_ptr,
                out_ptr,
                out_ptr,
                out_ptr,
            )

        @flyc.jit
        def pa_decode_pingpong_launch(
            pmax: fx.Pointer,
            psum: fx.Pointer,
            pout: fx.Pointer,
            query: fx.Pointer,
            key_cache: fx.Pointer,
            value_cache: fx.Pointer,
            block_tables: fx.Pointer,
            out: fx.Pointer,
            max_blocks_per_seq: fx.Int32,
            num_kv_heads: fx.Int32,
            stride_q_row: fx.Int32,
            stride_q_head: fx.Int32,
            work_info: fx.Pointer,
            work_capacity: fx.Int32,
            query_map: fx.Pointer,
            stream: fx.Stream = fx.Stream(None),  # noqa: B008
        ):
            pa_decode_pingpong_kernel(
                pmax,
                psum,
                pout,
                query,
                key_cache,
                value_cache,
                block_tables,
                max_blocks_per_seq,
                stride_q_row,
                stride_q_head,
                work_info,
                work_capacity,
                query_map,
                out,
                # Packed FP32 softmax VALU stalls behind the sibling wave's MFMAs.
                value_attrs=no_packed_fp32_attrs(),
            ).launch(
                grid=(_grid_x(work_capacity), num_kv_heads, 1),
                block=(NWAVES * WAVE, 1, 1),
                stream=stream,
            )

        @flyc.kernel(name=kernel_name, known_block_size=(NWAVES * WAVE, 1, 1))
        def pa_decode_pingpong_window_kernel(
            out_ptr: fx.Pointer,
            query_ptr: fx.Pointer,
            key_cache_ptr: fx.Pointer,
            value_cache_ptr: fx.Pointer,
            block_tables_ptr: fx.Pointer,
            max_blocks_per_seq: fx.Int32,
            stride_q_row: fx.Int32,
            stride_q_head: fx.Int32,
            contexts_ptr: fx.Pointer,
            sinks_ptr: fx.Pointer,
            query_map_ptr: fx.Pointer,
            num_kv_heads: fx.Int32,
        ):
            _run_window(
                out_ptr,
                query_ptr,
                key_cache_ptr,
                value_cache_ptr,
                block_tables_ptr,
                max_blocks_per_seq,
                stride_q_row,
                stride_q_head,
                contexts_ptr,
                sinks_ptr,
                query_map_ptr,
                num_kv_heads,
                out_ptr,
                out_ptr,
            )

        @flyc.jit
        def pa_decode_pingpong_window_launch(
            out: fx.Pointer,
            query: fx.Pointer,
            key_cache: fx.Pointer,
            value_cache: fx.Pointer,
            block_tables: fx.Pointer,
            max_blocks_per_seq: fx.Int32,
            stride_q_row: fx.Int32,
            stride_q_head: fx.Int32,
            contexts: fx.Pointer,
            sinks: fx.Pointer,
            query_map: fx.Pointer,
            num_seqs: fx.Int32,
            num_kv_heads: fx.Int32,
            stream: fx.Stream = fx.Stream(None),  # noqa: B008
        ):
            pa_decode_pingpong_window_kernel(
                out,
                query,
                key_cache,
                value_cache,
                block_tables,
                max_blocks_per_seq,
                stride_q_row,
                stride_q_head,
                contexts,
                sinks,
                query_map,
                num_kv_heads,
                # Packed FP32 softmax VALU stalls behind the sibling wave's MFMAs.
                value_attrs=no_packed_fp32_attrs(),
            ).launch(
                grid=(num_seqs, num_kv_heads, 1),
                block=(NWAVES * WAVE, 1, 1),
                stream=stream,
            )

    launch = pa_decode_pingpong_window_launch if window else pa_decode_pingpong_launch
    launch.compile_hints["fastmath"] = "contract"
    if NWAVES == 8:
        launch.compile_hints["waves_per_eu"] = 2
    return launch
