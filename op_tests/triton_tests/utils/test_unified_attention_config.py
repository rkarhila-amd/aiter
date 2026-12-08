from types import SimpleNamespace

import pytest
import torch

from aiter.ops.triton.utils import unified_attention_utils as config_utils
from aiter.ops.triton.utils.types import e4m3_dtype
from aiter.ops.triton.utils.unified_attention_utils import (
    get_unified_attention_config,
)


def _mimo_params(**overrides):
    # MiMo-V2.6 full attention on one TP8 rank of an MI355X: Q/K head 192, V head
    # 128, 16 query heads on one KV head, a BF16 KV cache of 1-token pages
    params = SimpleNamespace(
        head_size=192,
        head_size_v=128,
        max_seqlen_q=1,
        max_seqlen_k=60000,
        sliding_window=0,
        shuffled_kv_cache=False,
        q_dtype=torch.bfloat16,
        kv_cache_dtype=torch.bfloat16,
        block_size=1,
        num_sms=256,
        num_2d_prgms=16,
        num_queries_per_kv=16,
    )
    for name, value in overrides.items():
        setattr(params, name, value)
    return params


def _config(op, params):
    return get_unified_attention_config(op, params, backend="triton", arch="gfx950")


def _packaged(op, key, params):
    """The named gfx950 entry, with TILE_SIZE and NUM_SEGMENTS derived for params."""
    table, _, _ = config_utils._load(op, "triton", "gfx950")
    leaf = config_utils.compute_tile_params({**table[key]}, params.block_size)
    return config_utils.compute_segment_params(leaf, params)


def test_gfx950_mimo_decode_configs():
    sliding = _mimo_params(sliding_window=128)
    full = _mimo_params()
    assert _config("attn_2d", sliding) == _packaged(
        "attn_2d", "D_LEQ_192.Q_LEQ_1.SW", sliding
    )
    for op in ("attn_3d", "kv_split"):
        assert _config(op, full) == _packaged(op, "D_LEQ_192", full)


# DFLASH verify, 8 query tokens per sequence: 15 sequences at 60k context and 4
# at 128k (num_2d_prgms = tokens + sequences)
_VERIFY_60K = {"max_seqlen_q": 8, "num_2d_prgms": 135}
_VERIFY_128K = {"max_seqlen_q": 8, "max_seqlen_k": 131072, "num_2d_prgms": 36}
_PREFILL_32K = {"max_seqlen_q": 32768, "max_seqlen_k": 32768, "num_2d_prgms": 32769}


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("shape", [_VERIFY_60K, _VERIFY_128K])
def test_gfx950_mimo_verify_configs(shape, dtype):
    params = _mimo_params(**shape, q_dtype=dtype, kv_cache_dtype=dtype)
    for op in ("attn_3d", "kv_split"):
        assert _config(op, params) == _packaged(
            op, "D_LEQ_192.HS.Q_GEQ_2.DT_bf16_bf16", params
        )


def test_gfx950_mimo_verify_split_follows_the_batch():
    def segments(shape):
        return _config("kv_split", _mimo_params(**shape))["NUM_SEGMENTS"]

    assert segments(_VERIFY_60K) < segments(_VERIFY_128K)
    # a page as long as the context leaves one segment, which the 3D grid stores
    # straight into the output (test_triton_unified_attn_single_segment)
    single = {
        "max_seqlen_q": 8,
        "max_seqlen_k": 1024,
        "block_size": 1024,
        "num_2d_prgms": 11,
    }
    assert segments(single) == 1


def test_gfx950_mimo_prefill_config():
    params = _mimo_params(**_PREFILL_32K)
    assert _config("attn_2d", params) == _packaged(
        "attn_2d", "D_LEQ_192.HS.Q_GEQ_256.DT_bf16_bf16", params
    )


# The head-192 verify and prefill entries are tuned for the 128 + 64 split QK
# dot, which runs only at Q/K head 192 with an unshuffled BF16/FP16 cache and no
# sliding window. Every other lookup must resolve as before: decode to the
# D_LEQ_192 entries, prefill at heads 129-256 to the D_LEQ_256 defaults. The
# lookup keys D on the wider head, so a 192-wide V must not select them either.
@pytest.mark.parametrize(
    "op, overrides, key",
    [
        ("attn_3d", {}, "D_LEQ_192"),
        ("kv_split", {}, "D_LEQ_192"),
        ("attn_3d", {**_VERIFY_60K, "head_size": 160}, "D_LEQ_192"),
        ("kv_split", {**_VERIFY_60K, "head_size": 160}, "D_LEQ_192"),
        (
            "attn_2d",
            {**_PREFILL_32K, "head_size": 160},
            "D_LEQ_256.Q_GEQ_256.DT_bf16_any",
        ),
        ("attn_3d", {**_VERIFY_60K, "head_size": 160, "head_size_v": 192}, "D_LEQ_192"),
        (
            "kv_split",
            {**_VERIFY_60K, "head_size": 160, "head_size_v": 192},
            "D_LEQ_192",
        ),
        (
            "attn_2d",
            {**_PREFILL_32K, "head_size": 160, "head_size_v": 192},
            "D_LEQ_256.Q_GEQ_256.DT_bf16_any",
        ),
        ("attn_3d", {**_VERIFY_60K, "sliding_window": 128}, "D_LEQ_192"),
        ("kv_split", {**_VERIFY_60K, "sliding_window": 128}, "D_LEQ_192"),
        ("attn_3d", {**_VERIFY_60K, "shuffled_kv_cache": True}, "D_LEQ_192"),
        (
            "kv_split",
            {**_VERIFY_60K, "q_dtype": e4m3_dtype, "kv_cache_dtype": e4m3_dtype},
            "D_LEQ_192",
        ),
        (
            "attn_2d",
            {**_PREFILL_32K, "sliding_window": 128},
            "D_LEQ_256.Q_GEQ_256.SW.DT_bf16_any",
        ),
        (
            "attn_2d",
            {**_PREFILL_32K, "shuffled_kv_cache": True, "block_size": 64},
            "D_LEQ_256.Q_GEQ_256.SHUF.DT_bf16_any",
        ),
        (
            "attn_2d",
            {**_PREFILL_32K, "q_dtype": e4m3_dtype, "kv_cache_dtype": e4m3_dtype},
            "D_LEQ_256.Q_GEQ_256.DT_fp8_fp8",
        ),
    ],
)
def test_gfx950_head_192_entries_leave_other_lookups(op, overrides, key):
    params = _mimo_params(**overrides)
    assert _config(op, params) == _packaged(op, key, params)
