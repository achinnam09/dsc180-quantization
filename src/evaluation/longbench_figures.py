"""Tables and figures for the LongBench subset runs (both prefill settings).

Reads the per-prompt predictions written by run_longbench.py,
    results/longbench/subset_n<N>_{exactprefill,quantprefill}/<config>/<task>.jsonl
and writes
    results/longbench_scores.csv        task scores, 0-100 (same numbers as scores.json)
    results/longbench_bf16_correct.csv  the bf16-correct filter (see below)
    figures/longbench_average.png       average score per config, both prefill settings
    figures/longbench_table_exactprefill.png   score table, exact prefill (KIVI paper)
    figures/longbench_table_quantprefill.png   score table, quantized prefill
    figures/longbench_table_bf16_correct.png   the bf16-correct filter, both settings

bf16-correct filter (mentor's suggestion): keep only the prompts that bf16 got
right, i.e. whose bf16 score is at least --threshold (default 0.5), and report
the share of them each config still gets right (score >= the same threshold).
bf16 is 100% by definition. Scores are continuous (F1, ROUGE-L, edit
similarity), so "right" needs a threshold; for TREC and TriviaQA nearly every
score is 0 or 1. QMSum and MultiNews (ROUGE-L of long summaries) never reach 0.5
and drop out of the filtered table.

Runs on any machine (no GPU, no model):
    uv run python src/evaluation/longbench_figures.py
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Write image files without needing a display.
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

TASKS = ["qasper", "qmsum", "multi_news", "trec", "triviaqa", "samsum", "lcc", "repobench-p"]
TASK_LABELS = {
    "qasper": "Qasper", "qmsum": "QMSum", "multi_news": "MultiNews", "trec": "TREC",
    "triviaqa": "TriviaQA", "samsum": "SAMSum", "lcc": "LCC", "repobench-p": "RepoBench-P",
}
# KIVI first, then the other 2-bit layouts: the paper's comparison.
CONFIGS = ["bf16", "kivi4", "kivi2", "channel2", "token2", "tokchan2"]
CONFIG_LABELS = {
    "bf16": "bf16 (no quantization)",
    "kivi4": "KIVI 4-bit",
    "kivi2": "KIVI 2-bit",
    "channel2": "2-bit, K & V per-channel",
    "token2": "2-bit, K & V per-token",
    "tokchan2": "2-bit, K per-token, V per-channel",
}
SETTINGS = {
    "exactprefill": "Exact prefill (KIVI paper)",
    "quantprefill": "Quantized prefill (stricter)",
}
SETTING_COLORS = {"exactprefill": "#257de0", "quantprefill": "#f47230"}
TEXT = "#191919"
TEXT_SECONDARY = "#666666"


def load_run(run_dir):
    """{config: {task: {index: score in [0, 1]}}} from a run's .jsonl files."""
    run = {}
    for config in CONFIGS:
        run[config] = {}
        for task in TASKS:
            path = run_dir / config / f"{task}.jsonl"
            if not path.exists():
                raise FileNotFoundError(f"{path} is missing; did the run finish?")
            records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
            run[config][task] = {r["index"]: r["score"] for r in records}
    return run


def task_scores(run):
    """{config: {task: score 0-100, 'average': ...}}, as LongBench (and scores.json) computes it."""
    table = {}
    for config, by_task in run.items():
        row = {t: round(100 * np.mean(list(by_task[t].values())), 2) for t in TASKS}
        row["average"] = round(float(np.mean([row[t] for t in TASKS])), 2)
        table[config] = row
    return table


def bf16_correct(run, threshold):
    """Per task: the prompts bf16 got right, and how many each config still gets right.

    Returns {config: {task: (n_bf16_correct, n_still_correct, mean score on those prompts)}}.
    """
    keep = {t: [i for i, s in run["bf16"][t].items() if s >= threshold] for t in TASKS}
    out = {}
    for config, by_task in run.items():
        out[config] = {}
        for t in TASKS:
            scores = [by_task[t][i] for i in keep[t]]
            out[config][t] = (len(scores), sum(s >= threshold for s in scores),
                              float(np.mean(scores)) if scores else float("nan"))
    return out


def retention_table(filtered):
    """{config: {task: (n_still_correct, n_bf16_correct), 'total': pooled over all tasks}}.

    The total pools every bf16-correct prompt (each prompt counts once), so tasks
    with more bf16-correct prompts weigh more.
    """
    table = {}
    for config, by_task in filtered.items():
        row = {t: (c, n) for t, (n, c, _) in by_task.items()}
        row["total"] = (sum(c for c, _ in row.values()), sum(n for _, n in row.values()))
        table[config] = row
    return table


def fmt_retention(cell):
    """'86% (19/22)'; '-' if bf16 got no prompt right."""
    correct, n = cell
    return f"{100 * correct / n:.0f}% ({correct}/{n})" if n else "-"


def plot_average(tables, path):
    """Grouped bars: average LongBench score per config, one bar per prefill setting."""
    fig, ax = plt.subplots(figsize=(10, 4.8))
    x = np.arange(len(CONFIGS))
    width = 0.38
    for k, (setting, label) in enumerate(SETTINGS.items()):
        values = [tables[setting][c]["average"] for c in CONFIGS]
        offset = (k - 0.5) * width
        ax.bar(x + offset, values, width - 0.04, color=SETTING_COLORS[setting], label=label)
        for xi, v in zip(x + offset, values):
            ax.text(xi, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=9, color=TEXT)
    bf16 = tables["exactprefill"]["bf16"]["average"]
    ax.axhline(bf16, color=TEXT_SECONDARY, linestyle="--", linewidth=1, zorder=0)
    ax.text(len(CONFIGS) - 0.5, bf16 + 0.8, f"bf16 = {bf16:.1f}", ha="right", va="bottom",
            fontsize=9, color=TEXT_SECONDARY)
    ax.set_xticks(x)
    ax.set_xticklabels([CONFIG_LABELS[c].replace(", ", ",\n") for c in CONFIGS], fontsize=9)
    ax.set_ylabel("Average LongBench score (8 tasks, 0-100)")
    ax.set_ylim(0, max(bf16 * 1.2, 50))
    ax.set_title("Qwen3-1.7B on LongBench (30 prompts per task): KV-cache quantization",
                 loc="left", fontsize=11, pad=30)
    _style(ax)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def draw_table(path, title, columns, blocks, note=None, col_w=1.1):
    """Save a plain table as an image.

    columns: header strings (first one heads the row labels; "\\n" for two lines).
    blocks: [(section title or None, [(row label, [cell strings])])]; each
    section title is a full-width row above its rows. The last column (the
    average) is bold. `note` goes under the table in small grey text.
    """
    first_w, row_h, head_h, pad = 3.0, 0.34, 0.55, 0.25
    n_rows = sum(len(rows) + (title_ is not None) for title_, rows in blocks)
    width = 2 * pad + first_w + col_w * (len(columns) - 1)
    height = 0.55 + head_h + row_h * n_rows + (0.45 if note else 0.15)
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)  # y grows downward, in inches
    ax.axis("off")

    def col_x(j):  # center of column j (j >= 1); column 0 is left-aligned
        return pad + first_w + col_w * (j - 0.5)

    left, right = pad, width - pad
    ax.text(left, 0.3, title, fontsize=12, fontweight="bold", color=TEXT, va="center")
    y = 0.55
    ax.text(left, y + head_h / 2, columns[0], fontsize=10, fontweight="bold", color=TEXT, va="center")
    for j, label in enumerate(columns[1:], start=1):
        ax.text(col_x(j), y + head_h / 2, label, fontsize=10, fontweight="bold", color=TEXT,
                ha="center", va="center", linespacing=1.1)
    y += head_h
    ax.plot([left, right], [y, y], color=TEXT, linewidth=1.2)
    for section, rows in blocks:
        if section is not None:
            ax.add_patch(plt.Rectangle((left, y), right - left, row_h, color="#f0f0f0", linewidth=0))
            ax.text(left + 0.08, y + row_h / 2, section, fontsize=10, fontweight="bold",
                    color=TEXT, va="center")
            y += row_h
        for label, cells in rows:
            ax.text(left + 0.08, y + row_h / 2, label, fontsize=10, color=TEXT, va="center")
            for j, cell in enumerate(cells, start=1):
                ax.text(col_x(j), y + row_h / 2, cell, fontsize=10, color=TEXT, ha="center",
                        va="center", fontweight="bold" if j == len(cells) else "normal")
            y += row_h
            ax.plot([left, right], [y, y], color="#dddddd", linewidth=0.6)
    ax.plot([left, right], [y, y], color=TEXT, linewidth=1.2)
    if note:
        ax.text(left, y + 0.25, note, fontsize=8.5, color=TEXT_SECONDARY, va="center")
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color("#bbbbbb")
    ax.spines["bottom"].set_color("#bbbbbb")
    ax.tick_params(colors=TEXT_SECONDARY)
    ax.yaxis.grid(True, color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)


def write_scores_csv(tables, path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["prefill", "config"] + TASKS + ["average"])
        for setting, table in tables.items():
            for c in CONFIGS:
                w.writerow([setting, c] + [f"{table[c][t]:.2f}" for t in TASKS + ["average"]])


def write_filtered_csv(filtered, path, threshold):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["prefill", "config", "task", "threshold", "n_bf16_correct",
                    "n_still_correct", "pct_still_correct", "mean_score_on_bf16_correct"])
        for setting, by_config in filtered.items():
            for c in CONFIGS:
                for t in TASKS:
                    n, k, mean = by_config[c][t]
                    w.writerow([setting, c, t, threshold, n, k,
                                f"{100 * k / n:.1f}" if n else "",
                                f"{100 * mean:.2f}" if n else ""])


def print_table(name, table, fmt):
    print(f"\n{name}")
    print(f"{'config':<10}" + "".join(f"{t[:11]:>12}" for t in TASKS) + f"{'average':>10}")
    for c in CONFIGS:
        cells = "".join(f"{'-' if np.isnan(table[c][t]) else fmt(table[c][t]):>12}" for t in TASKS)
        print(f"{c:<10}{cells}{fmt(table[c]['average']):>10}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=30, help="prompts per task of the runs to read")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="per-prompt score (0-1) that counts as 'right' for the bf16-correct filter")
    args = parser.parse_args()

    runs = {s: load_run(RESULTS / "longbench" / f"subset_n{args.n}_{s}") for s in SETTINGS}
    # bf16 never touches the quantized cache, so both runs must agree on it.
    assert runs["exactprefill"]["bf16"] == runs["quantprefill"]["bf16"], "bf16 differs between runs"

    scores = {s: task_scores(r) for s, r in runs.items()}
    filtered = {s: bf16_correct(r, args.threshold) for s, r in runs.items()}
    retention = {s: retention_table(f) for s, f in filtered.items()}

    FIGURES.mkdir(exist_ok=True)
    write_scores_csv(scores, RESULTS / "longbench_scores.csv")
    write_filtered_csv(filtered, RESULTS / "longbench_bf16_correct.csv", args.threshold)

    plot_average(scores, FIGURES / "longbench_average.png")

    header = ["Config"] + [TASK_LABELS[t] for t in TASKS] + ["Average"]
    for s, label in SETTINGS.items():
        rows = [(CONFIG_LABELS[c], [f"{scores[s][c][t]:.1f}" for t in TASKS + ["average"]])
                for c in CONFIGS]
        draw_table(FIGURES / f"longbench_table_{s}.png",
                   f"LongBench scores (0-100), {label}: Qwen3-1.7B, 30 prompts per task",
                   header, [(None, rows)])

    # Tasks where bf16 got no prompt right have nothing to compare; leave them out.
    n_kept = {t: filtered["exactprefill"]["bf16"][t][0] for t in TASKS}
    kept = [t for t in TASKS if n_kept[t]]
    dropped = [TASK_LABELS[t] for t in TASKS if not n_kept[t]]
    n_total = sum(n_kept.values())
    header = (["Config"] + [f"{TASK_LABELS[t]}\n(n={n_kept[t]})" for t in kept]
              + [f"All tasks\n(n={n_total})"])
    blocks = [(label, [(CONFIG_LABELS[c], [fmt_retention(retention[s][c][t]) for t in kept + ["total"]])
                       for c in CONFIGS])
              for s, label in SETTINGS.items()]
    note = (f"Each cell: % (count) of the prompts bf16 got right (score >= {args.threshold}) that the "
            f"config also gets right. All tasks = pooled over the {n_total} prompts.")
    if dropped:
        note += f" {', '.join(dropped)} left out: bf16 never scores >= {args.threshold} there."
    draw_table(FIGURES / "longbench_table_bf16_correct.png",
               "Prompts bf16 got right: how many each config still gets right", header, blocks, note,
               col_w=1.45)

    for s, label in SETTINGS.items():
        print_table(f"LongBench scores, {label}", scores[s], lambda v: f"{v:.2f}")
    print(f"\nbf16-correct prompts per task (score >= {args.threshold}): {n_kept} "
          f"(total {sum(n_kept.values())})")
    for s, label in SETTINGS.items():
        print(f"\nbf16-correct prompts still right, {label}")
        for c in CONFIGS:
            cells = "  ".join(f"{t}={fmt_retention(retention[s][c][t])}" for t in kept + ["total"])
            print(f"  {c:<9} {cells}")
    print(f"\nWrote {RESULTS / 'longbench_scores.csv'}, {RESULTS / 'longbench_bf16_correct.csv'}")
    print(f"Wrote {FIGURES}/longbench_average.png and longbench_table_{{exactprefill,quantprefill,bf16_correct}}.png")


if __name__ == "__main__":
    main()
