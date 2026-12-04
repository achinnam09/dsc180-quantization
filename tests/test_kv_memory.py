import pytest
import torch

from evaluation.kv_memory import cache_bits, tensor_bits
from quantization.kivi_cache import KIVILayer

SHAPE = (28, 8, 128)  # Qwen3-1.7B: layers, KV heads, channels


def test_bf16_cache_size():
    # 4096 tokens x 28 layers x 8 heads x 128 channels x (K + V) x 2 bytes = 448 MiB
    assert cache_bits(4096, "bf16", *SHAPE) / (8 * 2**20) == 448


def test_kivi2_hand_count():
    n = 4200  # 4096 keys quantized (32 blocks of 128), 104 in the residual; 4072 values quantized
    keys = 4096 * 3 + 104 * 16
    values = 4072 * 3 + 128 * 16
    assert tensor_bits(n, "channel", 2) == keys
    assert tensor_bits(n, "token", 2) == values
    ratio = cache_bits(n, "bf16", *SHAPE) / cache_bits(n, "kivi2", *SHAPE)
    assert ratio == pytest.approx(2 * n * 16 / (keys + values))
    assert round(ratio, 1) == 4.8


def test_kivi4_ratio_and_limits():
    n = 4200
    assert round(cache_bits(n, "bf16", *SHAPE) / cache_bits(n, "kivi4", *SHAPE), 1) == 3.0
    big = 10**7  # residual becomes negligible: 16 / (b + 1)
    assert cache_bits(big, "bf16", *SHAPE) / cache_bits(big, "kivi2", *SHAPE) == pytest.approx(16 / 3, rel=1e-4)
    assert cache_bits(big, "bf16", *SHAPE) / cache_bits(big, "kivi4", *SHAPE) == pytest.approx(16 / 5, rel=1e-4)


def test_short_cache_is_not_compressed():
    # Under R tokens everything is still in the full-precision residual.
    assert cache_bits(100, "kivi2", *SHAPE) == cache_bits(100, "bf16", *SHAPE)


@pytest.mark.parametrize("key_mode,value_mode", [("channel", "token"), ("channel", "channel"),
                                                 ("token", "token"), ("token", "channel")])
def test_counts_match_streaming_cache(key_mode, value_mode):
    """The formula's quantized-token counts equal the cache's after prefill + decoding."""
    layer = KIVILayer(bits=2, key_mode=key_mode, value_mode=value_mode)
    prefill, decode = 300, 170
    layer.update(torch.randn(1, 1, prefill, 32), torch.randn(1, 1, prefill, 32))
    for _ in range(decode):
        layer.update(torch.randn(1, 1, 1, 32), torch.randn(1, 1, 1, 32))
    n = prefill + decode
    for mode, num_quantized in [(key_mode, layer.num_quantized_keys),
                                (value_mode, layer.num_quantized_values)]:
        expected = num_quantized * 3 + (n - num_quantized) * 16
        assert tensor_bits(n, mode, 2) == expected
