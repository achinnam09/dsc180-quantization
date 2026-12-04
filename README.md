# dsc180-quantization

Experiments on **low-bit KV-cache quantization** for large language models, done for UCSD DSC 180A (Section D39).

The project reimplements and tests [KIVI](https://arxiv.org/abs/2402.02750) on **Qwen3-1.7B** with **LongBench** prompts. KIVI's main claim is:

> The **key** cache should be quantized **per channel**, and the **value** cache **per token**.

We test it in two ways:

1. **Offline:** save the real Q/K/V tensors from one prompt, quantize them, and measure how much error each method adds to attention.
2. **During generation:** run the model with a quantized KV cache, so the error passes through every layer and generated token, and score its answers on 240 LongBench prompts with LongBench's official metrics.

Only the KV cache is quantized. The model weights stay in bf16.

## Quick start

Requirements: [uv](https://docs.astral.sh/uv/getting-started/installation/). It installs Python 3.13 (`.python-version`) and the exact package versions in `uv.lock`.

```bash
git clone https://github.com/achinnam09/dsc180-quantization.git
cd dsc180-quantization
uv sync --frozen
uv run pytest        # no model or dataset download; under a minute
```

Run every command in this README from the repository root. Everything runs on a CUDA GPU, Apple Silicon (MPS) or CPU; only the LongBench generation is slow without a GPU. The scripts in `scripts/` are optional conveniences for a remote GPU machine; the `uv run` commands below reproduce every result on their own.

## Commands

| Target | Command | Needs | Writes |
|---|---|---|---|
| Unit tests | `uv run pytest` | nothing | nothing |
| Data | `uv run python src/inference/pull_cache.py` | model + data download | `kv_snapshots/layer.pt` (~390 MB) |
| Offline errors | `uv run python src/quantization/main.py` | the Data target | `results/error_summary.csv`, `figures/error*.png`, `figures/kv_magnitudes.png` |
| LongBench generation | see [below](#longbench-generation) | model + data download; a GPU in practice | `results/longbench/subset_n30_*/` |
| LongBench tables and figures | `uv run python src/evaluation/longbench_figures.py` | the LongBench runs (committed) | `results/longbench_*.csv`, `figures/longbench_*.png` |
| KV-cache memory | `uv run python src/evaluation/kv_memory.py` | the exact-prefill run (committed); tokenizer download | `results/kv_memory*.csv`, `figures/kv_memory_table.png` |

The Data target must run before Offline errors, and LongBench generation before its tables, figures and memory analysis. Because the LongBench predictions are committed, these can be rebuilt without running the model.

### Data and model

Nothing needs to be downloaded by hand. The first command that needs them downloads these from Hugging Face (no account or token required) into `~/.cache/huggingface`, or into `$HF_HOME` if it is set:

| What | Source | Revision used for our results |
|---|---|---|
| Model (~4 GB) | [`Qwen/Qwen3-1.7B`](https://huggingface.co/Qwen/Qwen3-1.7B) | `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` |
| Dataset (`data.zip`) | [`zai-org/LongBench`](https://huggingface.co/datasets/zai-org/LongBench) | `5e628be450b7e67fb7ae6e201bd6d8f7056f7672` |

The code loads the latest revision; it does not pin these.

### Offline errors

```bash
uv run python src/inference/pull_cache.py    # 1. save Q/K/V for one prompt
uv run python src/quantization/main.py       # 2. quantize, measure errors, plot
```

Outputs:

- `results/error_summary.csv`: mean and std of each metric per method
- `results/head_errors.csv`: one row per (method, layer, head, position); about 18 MB, gitignored
- `figures/error_comparison.png`, `errors_by_layer.png`, `errors_by_position.png`, `kv_magnitudes.png`

Running `main.py` overwrites these files.

### LongBench generation

30 prompts from each of KIVI's 8 LongBench tasks (240 prompts), 6 cache configurations, two prefill settings:

```bash
# Exact prefill attention (KIVI paper): main result
uv run python src/evaluation/run_longbench.py --n 30 --run-name subset_n30_exactprefill --exact-prefill

# Prefill attention reads the quantized cache (stricter)
uv run python src/evaluation/run_longbench.py --n 30 --run-name subset_n30_quantprefill

# Tables and figures from both runs (no model needed)
uv run python src/evaluation/longbench_figures.py

# Theoretical KV-cache memory (tokenizer only, no model weights)
uv run python src/evaluation/kv_memory.py
```

The defaults are KIVI's 8 tasks and all 6 configurations. On an NVIDIA RTX 5000 Ada (32 GB) each run took about 75 minutes.

Each run directory contains `args.json` (settings), `run.log` (one line per prompt), `scores.json`, and `<config>/<task>.jsonl` (one prediction per line, with its score).

- Re-running the same command skips finished prompts, so an interrupted run resumes. **Use a new `--run-name` whenever you change a setting**, or old and new predictions will be mixed.
- Add `--score-only` to re-score a finished run without generating.
- `--tasks`, `--configs`, `--n`, `--seed` and `--max-length` change what runs; `--help` lists every option.
- **Without a GPU**, try a small run first, e.g. `--n 2 --tasks trec triviaqa --run-name small_test`.

`longbench_figures.py` writes:

- `results/longbench_scores.csv`: task scores (0–100) for every configuration and prefill setting
- `results/longbench_bf16_correct.csv`: the [bf16-correct](#prompts-bf16-got-right) counts per task
- `figures/longbench_average.png`, `longbench_table_exactprefill.png`, `longbench_table_quantprefill.png`, `longbench_table_bf16_correct.png`

`--threshold` (default 0.5) sets the per-prompt score that counts as "right" for the bf16-correct table.

`kv_memory.py` computes the [theoretical cache memory](#kv-cache-memory) of every exact-prefill prompt for bf16, KIVI 4-bit and KIVI 2-bit, and writes:

- `results/kv_memory.csv`: one row per prompt and configuration (prompt tokens, generated tokens, memory, compression)
- `results/kv_memory_summary.csv` and `figures/kv_memory_table.png`: the averages per configuration

Use `--n` if the run used a different number of prompts per task.

### Running on a remote GPU machine

We ran the LongBench generation on a JupyterHub GPU server on [NRP Nautilus](https://nrp.ai/). Two optional scripts automate it:

- `scripts/setup.sh`: clones the repo, installs uv and the packages, and checks the GPU. It writes `$PERSIST/.kivi_env` (paths for uv and the Hugging Face cache).
- `scripts/run_kivi_tests.sh`: runs the unit tests, a one-prompt smoke test, then both LongBench runs (exact prefill first), and prints the score tables.

```bash
# In a terminal on the GPU machine. NRP's JupyterHub home is only 5 GB, so the
# ~10 GB environment and model cache go to /tmp (rebuilt by re-running setup.sh
# if the server restarts); the repo and results stay in the home directory.
U=https://raw.githubusercontent.com/achinnam09/dsc180-quantization/main/scripts/setup.sh
curl -fsSL "$U" -o ~/setup.sh
CACHE_DIR=/tmp/kivi bash ~/setup.sh

# Start everything in the background and follow the log
source ~/.kivi_env && cd ~/dsc180-quantization
mkdir -p logs && nohup bash scripts/run_kivi_tests.sh > logs/kivi_tests_$(date +%m%d_%H%M).log 2>&1 &
tail -f logs/kivi_tests_*.log
```

`run_kivi_tests.sh` runs these stages in order. Choose some with `STAGES`, and the prompts per task with `N`:

| Stage | What it runs |
|---|---|
| `pytest` | Unit tests |
| `smoke` | One Qasper prompt, 5 configurations |
| `exact` | LongBench subset, exact prefill attention |
| `quant` | LongBench subset, quantized prefill attention |

```bash
STAGES="pytest smoke" bash scripts/run_kivi_tests.sh
N=5 STAGES="exact" bash scripts/run_kivi_tests.sh
```

On NRP JupyterHub, keep the browser tab open while the run is going: the server shuts down about an hour after the tab disconnects. If it stops, re-run the same command and finished prompts are skipped.

To copy the results back, pack them on the server, download the file from the JupyterLab file browser (right-click, Download), and unpack it in your local clone:

```bash
# On the server (exclude JupyterLab's autosave copies)
tar czf ~/kivi_results.tar.gz --exclude='.ipynb_checkpoints' results/longbench logs
# On your machine, from the repo root
tar xzf ~/Downloads/kivi_results.tar.gz
```

### Reproducibility

- **Offline errors:** no randomness; the prompt is fixed (`multifieldqa_en` #0).
- **Generation:** greedy decoding. `--seed` (default 0) fixes which prompts are selected, so every configuration sees the same prompts.
- **Hardware:** bf16 arithmetic differs slightly between GPUs and between CUDA and MPS, so borderline answers can change. The offline results are from an M2 MacBook (MPS); the LongBench results are from an NVIDIA RTX 5000 Ada (CUDA).

## Configuration

| File | Settings |
|---|---|
| `pull_cache.py` | `LONGBENCH_TASK`, `SAMPLE_INDEX`, `MAX_CONTEXT_TOKENS` (constants at the top) |
| `main.py` | `BITS`, `GROUP_SIZE`, `RESIDUAL_LENGTH`, `NUM_QUERY_TOKENS` (constants at the top) |
| `kivi_generate.py` | `MODEL_NAME`, `CONFIGS` |
| `run_longbench.py`, `longbench_figures.py`, `kv_memory.py` | Command-line options in `--help` |

Cache configurations (`CONFIGS` in `kivi_generate.py`), all with `G=32` and `R=128`:

| Name | Keys | Values | Bits |
|---|---|---|---|
| `bf16` | not quantized | not quantized | 16 (baseline) |
| `kivi4` | per channel | per token | 4 |
| `kivi2` | per channel | per token | 2 |
| `channel2` | per channel | per channel | 2 |
| `token2` | per token | per token | 2 |
| `tokchan2` | per token | per channel | 2 |

## Repository layout

```
src/
  inference/
    pull_cache.py           # Run Qwen3-1.7B on a LongBench prompt; save Q/K/V per layer
    kivi_generate.py        # Model, LongBench loading, cache configs (make_cache)
  quantization/
    quantize.py             # Offline (numpy) per-channel / per-token quantizers
    metrics.py              # Relative-error metrics
    main.py                 # Offline experiment: errors over the last 100 positions, CSVs, figures
    visualize.py            # Offline plots
    kivi_cache.py           # KIVICache: the quantized cache used during generation
  evaluation/
    run_longbench.py        # LongBench generation and scoring
    longbench_metrics.py    # Official LongBench metrics
    longbench_figures.py    # LongBench score tables, bf16-correct table, average-score figure
    kv_memory.py            # Theoretical KV-cache memory of the LongBench runs (KIVI vs bf16)
    config/                 # Official LongBench prompt templates and max generation lengths
scripts/                    # Optional: remote GPU setup and full run
tests/                      # pytest unit tests
figures/                    # Generated plots and tables
results/                    # Generated CSVs and LongBench runs (predictions)
kv_snapshots/               # (gitignored) tensors from pull_cache.py
```

## Background

While generating text, a transformer stores the keys (K) and values (V) of all previous tokens so it doesn't have to compute them again. For long contexts this **KV cache** can use more memory than the model weights. Quantizing it to 2 bits cuts the codes to 1/8 of bf16. Counting each group's scale and zero point (16-bit, `G=32`), it is about 3 bits per element, or about 5× smaller.

KIVI's observation:

- **Keys** have a few **outlier channels**: certain dimensions are much larger than the rest across *every* token. With one scale per token, those outliers inflate the scale and wipe out the precision of the other channels. Giving each channel its own scale avoids this.
- **Values** have no consistent channel outliers. Their error matters through the attention output `A·V`, which mixes tokens together, so quantizing **per token** keeps each token's error contained.
- The most recent tokens (the *residual*, up to **R**) stay in full precision.

## Method

### Quantization

All quantizers use **asymmetric uniform (min/max) quantization**, with a zero point `z = min` and a scale `s = (max − min) / (2^bits − 1)`:

```
q   = clip(round((X − z) / s), 0, 2^bits − 1)
X̂   = q · s + z
```

| Scheme | KIVI uses it for | Grouping | Full-precision residual |
|---|---|---|---|
| Per channel | Keys | Groups of `G` tokens; each channel gets its own scale in a group | Trailing `l mod R` tokens |
| Per token | Values | Each token gets its own scale over groups of `G` channels | Last `R` tokens |

Defaults: `bits=2`, `G=32`, `R=128`.

Everything here is *fake quantization* (quantize, then dequantize right away and store the result in bf16). It measures the effect on accuracy exactly, but **does not reduce memory use or speed up generation**; memory savings can only be computed, not measured, from this code.

### Offline experiment

`main.py` compares per-token, per-channel and KIVI quantization. For each of the last 100 positions `t` of the prompt, it quantizes the cache as it would be at that step (tokens `0..t`) and scores it with that position's query. Results are averaged over positions, query heads and all 28 layers. Qwen3 uses grouped-query attention, so each KV head is scored against every query head that shares it.

Every metric is a norm-ratio relative error, `‖X − X̂‖ / ‖X‖`:

| Metric | Compares | Quantized |
|---|---|---|
| `key_reconstruction_error` | `K` and `K̂` | K |
| `attention_score_error` | `A = softmax(QKᵀ/√d)` and `Â` | K |
| `key_output_error` | `A·V` and `Â·V` | K |
| `value_reconstruction_error` | `V` and `V̂` | V |
| `attention_output_error` | `A·V` and `A·V̂` | V |
| `combined_output_error` | `A·V` and `Â·V̂` | both |

### Quantized cache during generation

`KIVICache` quantizes post-RoPE keys and values, as KIVI does.

- **Prefill:** the prompt enters the cache at once and everything outside the residual is quantized. With `--exact-prefill`, prefill attention reads the exact K/V and only later tokens see the quantized cache, as in the KIVI paper. Without it, prefill attention already reads the quantized cache, so every prompt token's hidden state carries quantization error.
- **Decode:** keys collect in a residual and are quantized per channel once it reaches `R` tokens. Values leave a sliding window of `R` tokens one at a time and are quantized per token.

### LongBench protocol

Following KIVI and the official LongBench code: official prompt templates and maximum generation lengths, prompts longer than 4,096 tokens truncated in the middle, Qwen3's chat template (thinking disabled) except for the few-shot and code tasks, and greedy decoding. Each task's score is the mean per-prompt score × 100:

| Task | Type | Metric |
|---|---|---|
| Qasper | Question answering on a paper | Word-level F1 |
| QMSum | Query-based meeting summary | ROUGE-L |
| MultiNews | Multi-document news summary | ROUGE-L |
| TREC | Few-shot question classification | Classification accuracy |
| TriviaQA | Few-shot trivia QA | Word-level F1 |
| SAMSum | Few-shot dialogue summary | ROUGE-L |
| LCC | Code completion | Edit similarity |
| RepoBench-P | Repository-level code completion | Edit similarity |

## Results

### Offline errors

2 bits, `multifieldqa_en` #0 (1,699 tokens), mean over the last 100 positions, all query heads and layers:

| Metric | Per-token | Per-channel | KIVI |
|---|---|---|---|
| Key reconstruction | 0.495 | 0.177 | 0.177 |
| Attention score (K quantized) | 1.017 | 0.206 | 0.206 |
| Attention output (K quantized) | 1.551 | 0.239 | 0.239 |
| Value reconstruction | 0.409 | 0.357 | 0.409 |
| Attention output (V quantized) | 0.219 | 1.803 | 0.219 |
| **Attention output (both quantized)** | 1.696 | 1.808 | **0.366** |

KIVI has about 5× less combined attention-output error than either single scheme.

![Error comparison](figures/error_comparison.png)

### LongBench

240 prompts (30 per task), average over the 8 tasks (0–100):

| Config | Exact prefill (KIVI paper) | Quantized prefill |
|---|---|---|
| `bf16` | 45.27 | 45.27 |
| `kivi4` | 45.22 | 44.95 |
| `kivi2` | 43.50 | 37.36 |
| `channel2` | 42.29 | 24.49 |
| `token2` | 14.98 | 8.14 |
| `tokchan2` | 15.20 | 7.75 |

![Average LongBench score](figures/longbench_average.png)

Per-task scores: [`figures/longbench_table_exactprefill.png`](figures/longbench_table_exactprefill.png), [`figures/longbench_table_quantprefill.png`](figures/longbench_table_quantprefill.png), and `results/longbench_scores.csv`.

- **KIVI 4-bit is nearly lossless** in both settings.
- **KIVI 2-bit is the best 2-bit layout** in both settings, and quantizing keys per token collapses accuracy, as KIVI predicts.
- **Quantized prefill widens every gap.** KIVI 2-bit loses most on the code tasks (LCC, RepoBench-P). Per-channel values look harmless with exact prefill but fail with quantized prefill: with exact prefill, the prompt's hidden states never see quantization error.

#### Prompts bf16 got right

Restricted to the 86 prompts where bf16 scores at least 0.5, the number each configuration also gets right (score ≥ 0.5). QMSum and MultiNews are left out because bf16 never reaches 0.5 on them.

| Config | Exact prefill | Quantized prefill |
|---|---|---|
| `kivi4` | 82/86 (95%) | 82/86 (95%) |
| `kivi2` | 77/86 (90%) | 51/86 (59%) |
| `channel2` | 71/86 (83%) | 31/86 (36%) |
| `token2` | 15/86 (17%) | 2/86 (2%) |
| `tokchan2` | 16/86 (19%) | 0/86 (0%) |

Per task: [`figures/longbench_table_bf16_correct.png`](figures/longbench_table_bf16_correct.png) and `results/longbench_bf16_correct.csv`.

### KV-cache memory

Our cache is simulated (stored in bf16), so memory is computed, not measured. For each exact-prefill prompt, the cache length n is the prompt plus the generated answer (re-tokenized, so within about one token). Per layer, KV head and channel, with `R = 128`:

- bf16: `2 · n · 16` bits
- a quantized number costs `b + 1` bits: `b` for the code, plus its share of the group's 16-bit scale and 16-bit zero point (32 bits per `G = 32` numbers)
- KIVI keys: `(n − n mod R)(b + 1) + (n mod R) · 16` (whole blocks of R are quantized; the rest is the residual)
- KIVI values: `(n − R)(b + 1) + R · 16` (all but the newest R tokens are quantized)

Multiplied by 28 layers × 8 KV heads × 128 channels. Compression is total bf16 memory over total KIVI memory, across the 240 prompts:

| Config | Mean cache length | Mean memory | Compression |
|---|---|---|---|
| `bf16` | 3,696 tokens | 404 MiB | 1.00× |
| `kivi4` | 3,698 tokens | 133 MiB | 3.04× |
| `kivi2` | 3,704 tokens | 84 MiB | 4.82× |

For long caches, compression approaches `16 / (b + 1)`: 5.33× at 2 bits and 3.2× at 4 bits. Shorter caches are compressed less, because the full-precision residual is a larger share of them. The other 2-bit layouts store the same `b + 1` bits per quantized number, so they need about the same memory as KIVI 2-bit while being much less accurate. These figures assume ideal bit packing and leave out the model weights, so they are not comparable to KIVI's measured peak-memory reduction (2.6×).

### Limitations

- **Simulated quantization:** accuracy is exact, but memory use and speed are those of the bf16 cache; the memory savings above are computed, not measured.
- **Sample size:** 30 prompts per task, so differences of 1–2 points are within noise.
- **Lexical metrics:** F1 and ROUGE-L reward matching the reference's wording, so absolute scores on the open-ended tasks are low even for bf16. Compare each configuration to bf16, which is scored the same way.

## References

- Liu et al., *KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache*, ICML 2024. [arXiv:2402.02750](https://arxiv.org/abs/2402.02750). Official code: [jy-yuan/KIVI](https://github.com/jy-yuan/KIVI)
- Bai et al., *LongBench: A Bilingual, Multitask Benchmark for Long Context Understanding*, 2023. [arXiv:2308.14508](https://arxiv.org/abs/2308.14508). Prompts, generation lengths and metrics are ported from the [official code](https://github.com/THUDM/LongBench) (MIT license).
- [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B)
