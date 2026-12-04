"""Theoretical KV-cache memory of the LongBench runs.

Our cache uses fake quantization (it stores the dequantized values in bf16), so
memory savings cannot be measured. This script counts the bits that the cache
of each prompt would take if it were stored the way KIVI stores it:

    quantized element:  b bits, plus its share of the group's scale and zero
                        point (16 bits each, shared by G elements):
                        b + 32/G bits, i.e. b + 1 for G = 32
    residual element:   16 bits (full precision)

How many tokens are quantized comes from `quantized_length` in the cache
itself: keys or values quantized per channel keep the newest n % R tokens in
full precision, and per token keep the newest R. Per (layer, KV head, channel),
a cache of n tokens therefore takes, for KIVI at b bits with R = 128,

    keys:   (n - n % R)(b + 1) + (n % R) * 16 bits
    values: (n - R)(b + 1) + R * 16 bits          (n >= R)

against 2 * n * 16 bits in bf16. Multiply by layers x KV heads x channels
(28 x 8 x 128 for Qwen3-1.7B) for the whole cache.

n is the cache length when generation ends: the prompt (`input_tokens` in each
record) plus the generated answer. The number of generated tokens is not stored,
so the answer is re-tokenized; this can be off by about one token.

Only bf16, KIVI 4-bit and KIVI 2-bit, exact prefill (the cache stored is the
same in both prefill settings). Reads
results/longbench/subset_n<N>_exactprefill/<config>/<task>.jsonl
and writes
    results/kv_memory.csv          one row per prompt and config
    results/kv_memory_summary.csv  per config
    figures/kv_memory_table.png    the summary as a table

Needs only the tokenizer and model config (no GPU):
    uv run python src/evaluation/kv_memory.py
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from evaluation.longbench_figures import (  # noqa: E402
    CONFIG_LABELS, TASKS, draw_table)
from quantization.kivi_cache import quantized_length  # noqa: E402

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
MODEL_NAME = "Qwen/Qwen3-1.7B"

BF16_BITS = 16
GROUP_SIZE = 32
RESIDUAL_LENGTH = 128
MIB = 8 * 2**20  # bits per MiB

# Memory is reported for KIVI only: the other 2-bit layouts are accuracy
# baselines and store the same b + 1 bits per quantized number. Exact prefill
# only: the prefill setting changes what attention sees, not what is stored.
CONFIGS = ["bf16", "kivi4", "kivi2"]
SETTING = "exactprefill"

# name -> (bits, key mode, value mode); same layouts as inference/kivi_generate.py.
LAYOUTS = {
    "bf16": (16, "none", "none"),
    "kivi4": (4, "channel", "token"),
    "kivi2": (2, "channel", "token"),
    "channel2": (2, "channel", "channel"),
    "token2": (2, "token", "token"),
    "tokchan2": (2, "token", "channel"),
}


def tensor_bits(n, mode, bits, group_size=GROUP_SIZE, residual_length=RESIDUAL_LENGTH):
    """Bits for one channel of one cache tensor (K or V) holding n tokens."""
    if mode == "none" or bits >= BF16_BITS:
        return n * BF16_BITS
    q = quantized_length(mode, n, residual_length)
    per_quantized = bits + 2 * BF16_BITS / group_size  # value + share of scale and zero point
    return q * per_quantized + (n - q) * BF16_BITS


def cache_bits(n, config, n_layers, n_kv_heads, head_dim, **kw):
    """Bits for the whole KV cache (keys and values, all layers and heads) at n tokens."""
    bits, key_mode, value_mode = LAYOUTS[config]
    per_channel = tensor_bits(n, key_mode, bits, **kw) + tensor_bits(n, value_mode, bits, **kw)
    return per_channel * n_layers * n_kv_heads * head_dim


def model_shape():
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(MODEL_NAME)
    head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    return cfg.num_hidden_layers, cfg.num_key_value_heads, head_dim


def load_tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODEL_NAME)


def prompt_rows(n, tokenizer, shape):
    """One row per (config, task, prompt)."""
    rows = []
    run = RESULTS / "longbench" / f"subset_n{n}_{SETTING}"
    for config in CONFIGS:
        for task in TASKS:
            with open(run / config / f"{task}.jsonl") as f:
                records = [json.loads(line) for line in f if line.strip()]
            for r in records:
                generated = len(tokenizer(r["pred"], add_special_tokens=False)["input_ids"])
                tokens = r["input_tokens"] + generated
                bf16 = cache_bits(tokens, "bf16", *shape)
                quant = cache_bits(tokens, config, *shape)
                rows.append(dict(config=config, task=task, index=r["index"],
                                 input_tokens=r["input_tokens"], generated_tokens=generated,
                                 cache_tokens=tokens, bf16_mib=bf16 / MIB,
                                 cache_mib=quant / MIB, ratio=bf16 / quant))
    return rows


def summarize(rows):
    """Per config: mean length and memory; ratio of total bf16 to total quantized."""
    out = []
    for config in CONFIGS:
        sel = [r for r in rows if r["config"] == config]
        ratios = [r["ratio"] for r in sel]
        out.append(dict(
            config=config, prompts=len(sel),
            mean_cache_tokens=np.mean([r["cache_tokens"] for r in sel]),
            mean_bf16_mib=np.mean([r["bf16_mib"] for r in sel]),
            mean_cache_mib=np.mean([r["cache_mib"] for r in sel]),
            ratio=sum(r["bf16_mib"] for r in sel) / sum(r["cache_mib"] for r in sel),
            min_ratio=min(ratios), max_ratio=max(ratios)))
    return out


def write_csv(path, rows, fmt):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (fmt.format(v) if isinstance(v, float) else v) for k, v in r.items()})


def plot_table(path, summary):
    columns = ["Configuration", "Mean cache\n(tokens)", "Mean memory\n(MiB)", "Compression\n(x)"]
    rows = [(CONFIG_LABELS[s["config"]],
             [f"{s['mean_cache_tokens']:,.0f}", f"{s['mean_cache_mib']:.0f}", f"{s['ratio']:.2f}"])
            for s in summary]
    note = ("Theoretical: b bits per quantized number, plus a 16-bit scale and zero point per group of 32;\n"
            "residual tokens in bf16. Compression = total bf16 memory / total KIVI memory.")
    draw_table(path, "KV-cache memory at the end of generation (240 prompts, exact prefill)", columns,
               [(None, rows)], note=note, col_w=1.45)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--n", type=int, default=30, help="prompts per task in the runs to read")
    args = parser.parse_args()

    shape = model_shape()
    rows = prompt_rows(args.n, load_tokenizer(), shape)
    summary = summarize(rows)
    write_csv(RESULTS / "kv_memory.csv", rows, "{:.4f}")
    write_csv(RESULTS / "kv_memory_summary.csv", summary, "{:.3f}")
    plot_table(FIGURES / "kv_memory_table.png", summary)

    print(f"model: {shape[0]} layers x {shape[1]} KV heads x {shape[2]} channels")
    print(f"{'config':9} {'tokens':>7} {'bf16 MiB':>9} {'MiB':>7} {'ratio':>6} {'min':>5} {'max':>5}")
    for s in summary:
        print(f"{s['config']:9} {s['mean_cache_tokens']:7.0f} {s['mean_bf16_mib']:9.1f} "
              f"{s['mean_cache_mib']:7.1f} {s['ratio']:6.2f} {s['min_ratio']:5.2f} {s['max_ratio']:5.2f}")


if __name__ == "__main__":
    main()
