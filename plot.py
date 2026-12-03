"""Learning curves and a summary table from $RESULTS_DIR/<task>/results.jsonl.

    python plot.py          # writes results/figures/*.png and results/summary.md

Per task, one panel against the number of training rows (log scale): the main metric (RMSE, or PR-AUC for
the binary tasks) on the whole test set. The per-group metrics stay in the result files and the summary table. The
headline compares TabPFN-3.5 at its row limit with TabPFN-4 on all rows. No timing panel: the TabPFN fits
run on Prior Labs' servers, so their wall clock says little about the models.
"""

from __future__ import annotations

import json
import os
from itertools import pairwise
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, MaxNLocator, NullFormatter

# Colour carries identity only for the two TabPFN models (validated slots 1 and 2); the gradient-boosting curve
# is grey context. Everything that explains the figure goes into the caption (figures/captions.md), not the plot.
BLUE, ORANGE, GREY, INK, INK_2, BAND = "#257de0", "#f47230", "#a3a3a3", "#1f1f1f", "#7a7a7a", "#257de0"
STYLE = {"tabpfn4": (BLUE, "o", 8.5), "tabpfn35": (ORANGE, "D", 6.5), "tabpfn35api": (ORANGE, "D", 6.5),
         "hgb": (GREY, "o", 3.5)}
SHORT = {"tabpfn4": "TabPFN-4", "tabpfn35": "TabPFN-3.5", "tabpfn35api": "TabPFN-3.5", "hgb": "GBDT"}
SOURCE = {"tabpfn4": "through the Prior Labs API", "tabpfn35": "open weights on an {gpu}",
          "tabpfn35api": "the Plus version through the Prior Labs API"}
TITLES = {"motor": "Electric motor: magnet temperature",
          "motor_tnn": "Electric motor: magnet temperature, Kirchgässner split",
          "hot_gearbox": "Wind farm: gearbox oil temperature", "hot_power": "Wind farm: power output",
          "hot_stop": "Wind farm: turbine stop within the next hour",
          "ncmapss_rul": "N-CMAPSS DS02, remaining useful life", "ncmapss_fault": "N-CMAPSS DS02, degraded engine",
          "higgs": "HIGGS: signal vs background"}
FONT = ["Avenir Next", "Helvetica Neue", "DejaVu Sans"]


def load(results: Path) -> pd.DataFrame:
    rows = [json.loads(line) for f in sorted(results.glob("*/results.jsonl")) for line in f.open()]
    if not rows:
        raise FileNotFoundError(f"no results under {results}")
    # a rerun of the same fit replaces the earlier line
    return pd.DataFrame(rows).drop_duplicates(["task", "model", "selection", "n_train"], keep="last")


def _rows(v, _=None) -> str:
    return f"{v / 1e6:.2g}M" if v >= 1e6 else f"{v / 1e3:.3g}k" if v >= 1e3 else f"{v:g}"


def _val(v: float, metric: str) -> str:
    if metric == "pr_auc":
        return f"{v:.3f}"
    return f"{v:.2f}" if v < 10 else f"{v:.1f}" if v < 100 else f"{v:.0f}"


CANDIDATES = [((9, 0), "left", "center"), ((7, 8), "left", "bottom"), ((7, -8), "left", "top"),
              ((0, 11), "center", "bottom"), ((0, -11), "center", "top"), ((-9, 0), "right", "center"),
              ((-7, 8), "right", "bottom"), ((-7, -8), "right", "top")]


def _obstacles(ax) -> np.ndarray:
    """Display coordinates densely sampled along every data line of the panel (markers included), with a weight
    per point: a label over the dotted connector costs less than one over a data line."""
    pts = []
    for line in ax.get_lines():
        w = 0.25 if line.get_linestyle() not in ("-", "solid") else 1.0
        xy = ax.transData.transform(np.column_stack(line.get_data()).astype(float))
        for p, q in pairwise(xy):
            n = max(2, int(np.hypot(*(q - p)) / 3))
            seg = np.linspace(p, q, n)
            pts.append(np.column_stack([seg, np.full(n, w)]))
        pts.append(np.column_stack([xy, np.full(len(xy), w)]))
    return np.vstack(pts) if pts else np.empty((0, 3))


def _place(fig, labels: list) -> None:
    """Put each direct label at the first candidate position that touches no line, point or earlier label."""
    fig.canvas.draw()
    placed = []
    for a in labels:  # the order of `labels` is the priority
        ax, obst = a.axes, _obstacles(a.axes)
        frame = ax.get_window_extent()
        scored = []  # no clean spot: take the one with the fewest line points under it, never over a label
        for off, ha, va in CANDIDATES:
            a.xyann = off
            a.set_ha(ha)
            a.set_va(va)
            box = a.get_window_extent(fig.canvas.get_renderer()).padded(3)
            inside = box.x0 >= frame.x0 - 2 and box.y0 >= frame.y0 - 2 and box.y1 <= frame.y1 + 2
            hits = float(obst[(obst[:, 0] > box.x0) & (obst[:, 0] < box.x1)
                              & (obst[:, 1] > box.y0) & (obst[:, 1] < box.y1), 2].sum())
            clash = any(box.overlaps(b) for b in placed)
            scored.append((clash, not inside, hits, (off, ha, va)))
            if inside and not hits and not clash:
                break
        off, ha, va = min(scored, key=lambda s: s[:3])[3]
        a.xyann = off
        a.set_ha(ha)
        a.set_va(va)
        placed.append(a.get_window_extent(fig.canvas.get_renderer()).padded(3))


def _pfn35(d: pd.DataFrame) -> str | None:
    """The TabPFN-3.5 run to draw: the open-weights curve when there is one, else the API fit."""
    return next((m for m in ("tabpfn35", "tabpfn35api") if m in set(d.model)), None)


def _panel(ax, d: pd.DataFrame, col: str, metric: str) -> list:
    pfn35, xmin, xmax = _pfn35(d), d.n_train.min(), d.n_train.max()
    labels, models = [], [m for m in ("hgb", pfn35, "tabpfn4") if m in set(d.model)]
    limit = d[d.model == pfn35].n_train.max() if pfn35 else None
    if limit and xmax > limit * 1.05:  # training rows TabPFN-3.5 cannot take
        ax.axvspan(limit, xmax, color=BAND, alpha=0.07, linewidth=0, zorder=0)
    if pfn35 and "tabpfn4" in models:  # TabPFN-3.5 at its limit -> TabPFN-4 on all rows
        a = d[d.model == pfn35].dropna(subset=[col]).iloc[-1]
        b = d[d.model == "tabpfn4"].dropna(subset=[col]).iloc[-1]
        ax.plot([a.n_train, b.n_train], [a[col], b[col]], color=INK_2, linewidth=0.9, linestyle=(0, (1, 2.5)), zorder=1)
    for m in models:
        colour, marker, size = STYLE[m]
        g = d[d.model == m].dropna(subset=[col])
        ax.plot(g.n_train, g[col], color=colour, marker=marker, markersize=size, linewidth=1.1 if m == "hgb" else 1.8,
                markeredgecolor="white", markeredgewidth=1.2, zorder=2 if m == "hgb" else 3, clip_on=False)
        last = g.iloc[-1]
        text = SHORT[m] if m == "hgb" else f"{SHORT[m]}  {_val(last[col], metric)}"
        labels.append(ax.annotate(text, (last.n_train, last[col]), xytext=(9, 0), textcoords="offset points",
                                  va="center", fontsize=8.5, color=INK_2 if m == "hgb" else INK,
                                  fontweight="demibold" if m == "tabpfn4" else "normal"))
    ax.set_xscale("log")
    ax.set_xlim(xmin / 1.5, xmax * 6)  # room on the right for the direct labels
    decades = [10.0 ** k for k in range(3, 9) if xmin / 1.01 <= 10.0 ** k <= xmax * 1.01]
    if not decades or xmax > decades[-1] * 2:  # mark the full training set when it is not a power of ten
        decades.append(xmax)
    ax.set_xticks(decades)
    ax.xaxis.set_major_formatter(FuncFormatter(_rows))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(axis="x", which="minor", length=0)
    ax.yaxis.set_major_locator(MaxNLocator(4))
    ax.margins(y=0.08)
    ax.set_xlabel("training rows", color=INK_2, fontsize=9, labelpad=6)
    # the arrow is part of the label and turns with it: it points the better way in the label's own frame
    ax.set_ylabel({"pr_auc": "PR-AUC  ↑", "rmse": "RMSE  ↓", "mae": "MAE  ↓"}[metric], color=INK_2, fontsize=9,
                  labelpad=6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):  # range frame: the axis lines span the data only
        ax.spines[side].set_position(("outward", 8))
        ax.spines[side].set_color("#c8c8c8")
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors="#c8c8c8", labelcolor=INK_2, labelsize=8.5, length=3, width=0.8)
    return labels


def _frame(ax, d: pd.DataFrame, col: str) -> None:
    ax.figure.canvas.draw()
    lo, hi = ax.get_ylim()
    ticks = [t for t in ax.get_yticks() if lo <= t <= hi]
    vals = d[col].dropna()
    ax.spines["left"].set_bounds(min(ticks[0], vals.min()), max(ticks[-1], vals.max()))
    ax.spines["bottom"].set_bounds(d.n_train.min(), d.n_train.max())


def plot_task(df: pd.DataFrame, task: str, out: Path, metric: str | None = None) -> Path:
    """`metric` overrides the default (PR-AUC for binary tasks, else RMSE), e.g. "mae" for a slide."""
    d = df[(df.task == task) & (df.selection == "random")].sort_values("n_train")
    metric = metric or ("pr_auc" if "pr_auc" in d and d["pr_auc"].notna().any() else "rmse")
    plt.rcParams.update({"font.family": FONT, "font.size": 9, "axes.unicode_minus": True})
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    labels = _panel(ax, d, metric, metric)
    fig.suptitle(TITLES.get(task, task), x=0.012, ha="left", fontsize=12, fontweight="demibold", color=INK)
    fig.tight_layout()
    _frame(ax, d, metric)
    order = {"TabPFN-4": 0, "TabPFN-3.5": 1, "GBDT": 2}  # place the headline model's label first
    _place(fig, sorted(labels, key=lambda a: order[a.get_text().split("  ")[0]]))
    path = out / f"{task}_learning_curve.png"
    fig.savefig(path, dpi=220, facecolor="white", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return path


WIND = {"hot_gearbox": "rmse", "hot_power": "rmse", "hot_stop": "pr_auc"}


def _bar_values(df: pd.DataFrame, task: str, metric: str) -> list[tuple[str, float]]:
    """(model, value): gradient boosting and TabPFN-3.5 at 1M rows, gradient boosting and TabPFN-4 on all rows."""
    d = df[(df.task == task) & (df.selection == "random")]
    hgb, p35, p4 = d[d.model == "hgb"], d[d.model == _pfn35(d)], d[d.model == "tabpfn4"]
    cap = p35.n_train.max()
    return [("hgb", hgb[hgb.n_train == cap][metric].item()), ("tabpfn35", p35[p35.n_train == cap][metric].item()),
            ("hgb", hgb[hgb.n_train == hgb.n_train.max()][metric].item()), ("tabpfn4", p4[metric].item())]


WIND_TITLES = {"hot_gearbox": "Gearbox oil temperature", "hot_power": "Power output",
               "hot_stop": "Error stop within the hour"}


def _dots(ax, df: pd.DataFrame, task: str) -> None:
    """One wind-farm task: gradient boosting and TabPFN-3.5 at 1M rows, gradient boosting and TabPFN-4 on all
    rows. Dots, not bars: position carries the value, so the y axis may zoom in on the differences."""
    metric = WIND[task]
    vals = _bar_values(df, task, metric)
    x = [0, 1.4, 3.2, 4.6]
    ax.plot([x[1], x[3]], [vals[1][1], vals[3][1]], color=INK_2, linewidth=0.9, linestyle=(0, (1, 2.5)), zorder=1)
    for xi, (m, v) in zip(x, vals):
        colour, marker, size = STYLE[m]
        ax.plot([xi], [v], marker=marker, markersize={"hgb": 9, "tabpfn4": 13}.get(m, 11), color=colour,
                markeredgecolor="white", markeredgewidth=1.2, linestyle="none", zorder=3)
        ax.annotate(_val(v, metric), (xi, v), xytext=(0, 10), textcoords="offset points", ha="center", va="bottom",
                    fontsize=9, color=INK_2 if m == "hgb" else INK,
                    fontweight="demibold" if m == "tabpfn4" else "normal")
    lo, hi = min(v for _, v in vals), max(v for _, v in vals)
    pad = (hi - lo) * 0.3
    ax.set_ylim(lo - pad, hi + pad * 1.3)
    ax.set_xlim(-0.7, 5.3)
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT[m] for m, _ in vals], fontsize=8.5, color=INK_2)
    for xc, label in ((0.7, "1M rows"), (3.9, "all rows")):
        ax.text(xc, -0.14, label, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=9.5,
                color=INK)
    ax.set_ylabel({"pr_auc": "PR-AUC  ↑", "rmse": "RMSE  ↓"}[metric], color=INK_2, fontsize=9, labelpad=6)
    ax.yaxis.set_major_locator(MaxNLocator(4))
    ax.yaxis.grid(True, color="#eeeeee", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color("#c8c8c8")
    ax.spines["left"].set_linewidth(0.8)
    ax.tick_params(colors="#c8c8c8", labelcolor=INK_2, labelsize=8.5, length=3, width=0.8)
    ax.tick_params(axis="x", length=0)


def plot_compare(df: pd.DataFrame, task: str, out: Path, figsize: tuple[float, float] = (4.6, 3.4)) -> Path:
    plt.rcParams.update({"font.family": FONT, "font.size": 9, "axes.unicode_minus": True})
    fig, ax = plt.subplots(figsize=figsize)
    _dots(ax, df, task)
    fig.suptitle(TITLES[task], x=0.012, ha="left", fontsize=12, fontweight="demibold", color=INK)
    fig.tight_layout()
    path = out / f"{task}_compare.png"
    fig.savefig(path, dpi=220, facecolor="white", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return path


def plot_wind(df: pd.DataFrame, out: Path, figsize: tuple[float, float] = (11, 3.6)) -> Path:
    """The three wind-farm tasks side by side."""
    plt.rcParams.update({"font.family": FONT, "font.size": 9, "axes.unicode_minus": True})
    fig, axes = plt.subplots(1, len(WIND), figsize=figsize)
    for ax, task in zip(axes, WIND):
        _dots(ax, df, task)
        ax.set_title(WIND_TITLES[task], loc="left", fontsize=10.5, color=INK, pad=12)
    fig.suptitle("Wind farm", x=0.012, ha="left", fontsize=12, fontweight="demibold", color=INK)
    fig.tight_layout(w_pad=3)
    path = out / "wind_farm_compare.png"
    fig.savefig(path, dpi=220, facecolor="white", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return path


def caption(df: pd.DataFrame, task: str) -> str:
    d = df[(df.task == task) & (df.selection == "random")].sort_values("n_train")
    metric = "pr_auc" if "pr_auc" in d and d["pr_auc"].notna().any() else "rmse"
    name = {"pr_auc": "PR-AUC", "rmse": "RMSE"}[metric]
    p35 = _pfn35(d)
    first = (f"**{TITLES.get(task, task)}.** {name} on the test set ({int(d.n_test.iloc[0]):,} scored rows) "
             f"against the number of training rows (log scale).")
    parts = [first]
    if p35 and "tabpfn4" in set(d.model):
        a, b = d[d.model == p35].iloc[-1], d[d.model == "tabpfn4"].iloc[-1]
        diff = (f"{b[metric] - a[metric]:+.3f}" if metric == "pr_auc"
                else f"{(b[metric] - a[metric]) / a[metric]:+.1%}")
        parts.append(f"TabPFN-3.5 ({SOURCE[p35].format(gpu=a.hardware.split(', ')[-1])}) on {_rows(a.n_train)} rows reaches {_val(a[metric], metric)}; "
                     f"TabPFN-4 ({SOURCE['tabpfn4']}) on {_rows(b.n_train)} rows reaches {_val(b[metric], metric)}, "
                     f"a difference of {diff}. The dotted line joins the two.")
        if b.n_train > a.n_train * 1.05:
            parts.append(f"The shaded band marks the training rows beyond TabPFN-3.5's {_rows(a.n_train)}-row limit.")
    if "hgb" in set(d.model):
        parts.append("Grey: scikit-learn's HistGradientBoosting with default settings, as a reference learning curve.")
    return " ".join(parts)


def main() -> None:
    results = Path(os.environ.get("RESULTS_DIR", "results"))
    df = load(results)
    figs = results / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    captions = ["# Figure captions", ""]
    for task in sorted(df.task.unique()):
        print(f"wrote {plot_task(df, task, figs)}", flush=True)
        captions += [f"`{task}_learning_curve.png`", "", caption(df, task), ""]
    for task in [t for t in WIND if t in set(df.task)]:
        print(f"wrote {plot_compare(df, task, figs)}", flush=True)
        name = {"pr_auc": "PR-AUC (higher is better)", "rmse": "RMSE (lower is better)"}[WIND[task]]
        captions += [f"`{task}_compare.png`", "",
                     f"**{TITLES[task]}.** Test-set {name}. Left pair: gradient boosting (grey) and TabPFN-3.5 on "
                     f"the same random 1M training rows. Right pair: gradient boosting and TabPFN-4 on all training "
                     f"rows. The y axis does not start at zero. The learning curve is `{task}_learning_curve.png`.", ""]
    if set(WIND) <= set(df.task):
        print(f"wrote {plot_wind(df, figs)}", flush=True)
    (figs / "captions.md").write_text("\n".join(captions))
    cols = [c for c in ["task", "model", "selection", "n_train", "rmse", "rmse_tail", "rmse_group_worst", "pr_auc",
                        "roc_auc", "pr_auc_group_worst", "fit_s", "predict_s", "tokens_estimate", "hardware"]
            if c in df]
    table = df[cols].sort_values(["task", "model", "selection", "n_train"])
    fmt = lambda v: f"{v:.3f}" if isinstance(v, float) else f"{v:,}" if isinstance(v, int) else str(v)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(v) for v in r) + " |" for r in table.itertuples(index=False)]
    (results / "summary.md").write_text("\n".join(lines) + "\n")
    print(f"DONE: {len(df)} runs, {df.task.nunique()} tasks; table in {results / 'summary.md'}", flush=True)


if __name__ == "__main__":
    main()
