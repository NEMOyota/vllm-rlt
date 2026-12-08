"""Regenerate the six figures from the published aggregate CSVs, without a GPU."""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"
COLORS = ["#32679A", "#B96829", "#17917D", "#8452A0", "#515B68"]
RTX = ["Colocated TP2", "Dual TP2", "Colocated TP4", "RLT tmpfs PD", "Native offload PD"]
H100 = ["Colocated TP1", "RLT tmpfs PD", "RLT NIXL PD", "Native NIXL PD"]
SHAPES = {"short": "128/128", "prefill": "4096/128", "decode": "1024/512"}


def read(name):
    with (ROOT / "data" / name).open() as stream:
        return list(csv.DictReader(stream))


def bars(ax, rows, keys, names, labels, ylabel, colors):
    x = np.arange(len(rows))
    width = 0.83 / len(keys)
    for i, (k, name, color) in enumerate(zip(keys, names, colors, strict=True)):
        ax.bar(x + (i - (len(keys) - 1) / 2) * width,
               [float(row[k]) for row in rows], width, label=name, color=color)
    ax.set_xticks(x, labels)
    ax.set_ylim(bottom=0)
    ax.set_ylabel(ylabel)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.22)
    ax.spines[["right", "top"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9, ncols=min(3, len(keys)))


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=160)
    plt.close(fig)


def main():
    r = read("rtx3080/rtx3080-comparison.csv")
    h = read("h100/h100-lite-comparison.csv")
    t = read("transport/h100-transport-derived.csv")
    rl = [f"{v['input']}/{v['output']}\nC{v['c']}" for v in r]
    hl = [f"{SHAPES[v['shape']]}\nC{v['c']}" for v in h]
    for name, title, rows, keys, legends, labels, colors in [
        ("rtx-throughput", "RTX 3080 · five deployments", r,
         [a + "_tok_s" for a in "ABCDE"], RTX, rl, COLORS),
        ("rtx-pd", "RTX 3080 · four-GPU host-mediated PD", r,
         ["D_tok_s", "E_tok_s"], RTX[3:], rl, COLORS[3:]),
        ("h100-throughput", "H100 SXM · four deployments", h,
         [a + "_output_toks_s" for a in "ABCD"], H100, hl, COLORS[:4]),
    ]:
        fig, ax = plt.subplots(figsize=(11, 4.8), layout="constrained")
        ax.set_title(title)
        bars(ax, rows, keys, legends, labels, "Output tokens/s", colors)
        save(fig, name)
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.5), layout="constrained")
    for ax, (m, p) in zip(axes.flat, [(m, p) for m in ("ttft", "tpot") for p in ("50", "95")]):
        ax.set_title(f"H100 · {m.upper()} P{p}")
        bars(ax, h, [f"{a}_{m}_p{p}_ms" for a in "ABCD"], H100, hl, "Milliseconds", COLORS[:4])
    save(fig, "h100-latency")
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), layout="constrained")
    tl = [f"{SHAPES[v['shape']]}\nC{v['c']}" for v in t]
    for ax, p in zip(axes, ("50", "95")):
        ax.set_title(f"H100 · client-visible P first token to D first token (P{p})")
        bars(ax, t, [f"{b}_t0_t1_p{p}_ms" for b in ("tmpfs", "nixl")],
             H100[1:3], tl, "Milliseconds", COLORS[1:3])
    save(fig, "h100-handoff")
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), layout="constrained")
    for ax, title, rows, k, labels, legend, color in [
        (axes[0], "RTX 3080 · native offloading reference", r, "D_over_E", rl, "RLT tmpfs / native", COLORS[3]),
        (axes[1], "H100 · native NIXL reference", h, "C_over_D", hl, "RLT NIXL / native", COLORS[2]),
    ]:
        ax.set_title(title)
        bars(ax, rows, [k], [legend], labels, "Output throughput ratio", [color])
        ax.axhline(1, color="#333333", linestyle="--", linewidth=1)
        ax.set_ylim(0, max(1.15, ax.get_ylim()[1]))
    save(fig, "native-ratio")


if __name__ == "__main__":
    main()
