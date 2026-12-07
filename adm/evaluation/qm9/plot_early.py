"""Figures for `docs/qm9_early.md`: the validity/banking comparison, ABE's half-bridge mechanism, and
ActFlow's DPS degeneracy.

Every run spends 1,600 verifier queries, so queries (not rounds) is the comparable x axis: ABE logs 16 a
round, ActFlow 64.

    pixi run python -m adm.evaluation.qm9.plot_early --out docs/figures
"""

from pathlib import Path
import argparse
import re

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

# Reference palette, light mode, categorical slots in their published order. The order is the
# colourblind-safety mechanism, so arms take slots 1-4 by importance and the order is never cycled.
SLOT = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, MUTED, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"

# label, log path, queries per round, colour slot
ARMS = [
    ("ABE, calibrated psi", "qm9_v10/calibrated", 16, SLOT[0]),
    ("ABE, margin psi", "qm9_v10/margin", 16, SLOT[1]),
    ("ABE, CTMC+heat ref", "qm9_v11/abe_ctmc", 16, SLOT[2]),
    ("ActFlow, DPS 10", "qm9_v11/actflow", 64, SLOT[3]),
]

DPS = [("DPS 10", "qm9_v11/actflow", SLOT[0]), ("DPS 100", "qm9_v8/actflow", SLOT[1])]

MECHANISM = [
    ("ess", "Effective sample size / N", "1.0 means the half-bridge is not selecting at all"),
    ("psi_mean", "Mean penalty psi", "0 means the validity penalty never fires"),
    ("query_valid", "Hit rate of queried designs", "fraction of the round's queries that verify"),
    ("auc_mu", "Surrogate AUC(mu_hat)", "0.5 means the mean cannot rank validity"),
]


def rounds(log: Path) -> list[dict]:
    """:return: One dict per logged round, parsed from `(iter=...) key: value, ...`, with `iter` kept."""
    out = []
    for line in log.read_text().splitlines():
        m = re.search(r"\(iter=(\d+)\) (.*)", line)
        if m is None:
            continue
        d = {k: float(v) for k, v in re.findall(r"([a-z_]+): ([\d.e+-]+)", m.group(2))}
        d["iter"] = int(m.group(1))
        out.append(d)
    return out


def series(rs: list[dict], key: str, per_round: int) -> tuple[list[float], list[float]]:
    """:return: (queries, values) over the rounds that logged `key`, dropping rounds that did not."""
    xs = [(r["iter"] + 1) * per_round for r in rs if key in r]
    ys = [r[key] for r in rs if key in r]
    return xs, ys


def banked(rs: list[dict], per_round: int) -> tuple[list[float], list[float]]:
    """Valid molecules held so far. ABE logs `positives`; ActFlow logs only the batch's rate, so it
    accumulates - and the two are not the same quantity, which the caption says.
    """
    if "positives" in rs[0]:
        return series(rs, "positives", per_round)
    total, xs, ys = 0.0, [], []
    for r in rs:
        total += r["biased_valid"] * per_round
        xs.append((r["iter"] + 1) * per_round)
        ys.append(total)
    return xs, ys


def smooth(ys: list[float], window: int) -> list[float]:
    """Centred rolling mean, so the trend reads through eval noise of about +/-3 points on 128 samples."""
    out = []
    for i in range(len(ys)):
        lo, hi = max(0, i - window // 2), min(len(ys), i + window // 2 + 1)
        out.append(sum(ys[lo:hi]) / (hi - lo))
    return out


def style(ax, xlabel: str, ylabel: str, title: str, subtitle: str = "") -> None:
    """Applies the recessive grid, hairline axes and text inks shared by every panel."""
    ax.set_facecolor(SURFACE)
    ax.set_title(title, color=INK, fontsize=11, pad=16 if subtitle else 8, loc="left")
    if subtitle:
        ax.text(0.0, 1.02, subtitle, transform=ax.transAxes, color=MUTED, fontsize=8.5, va="bottom")
    ax.set_xlabel(xlabel, color=MUTED, fontsize=9)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=9)
    ax.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(1.0)
    ax.tick_params(colors=MUTED, labelsize=8.5, length=3, width=1.0)


def draw(ax, xs, ys, colour, window, raw=True) -> None:
    """Faint raw series under a 2px rolling-mean trend, so smoothing never hides the spread."""
    if raw and window > 1:
        ax.plot(xs, ys, color=colour, linewidth=1.0, alpha=0.22, zorder=2)
    ax.plot(xs, smooth(ys, window), color=colour, linewidth=2.0, zorder=3)
    ax.plot(xs[-1:], smooth(ys, window)[-1:], "o", color=colour, markersize=5, zorder=4)


def end_label(ax, xs, ys, text, window) -> None:
    """Direct label at the line's terminus, in the text ink - the coloured dot carries identity."""
    y = smooth(ys, window)[-1]
    ax.annotate(text, (xs[-1], y), xytext=(7, 0), textcoords="offset points",
                color=INK, fontsize=8.5, va="center", zorder=5)


def legend(fig, entries) -> None:
    """One legend for the whole figure, so identity is never carried by colour alone."""
    handles = [Line2D([], [], color=c, linewidth=2.0, label=lab) for lab, c in entries]
    leg = fig.legend(handles=handles, loc="lower center", ncol=len(entries), frameon=False,
                     fontsize=9, bbox_to_anchor=(0.5, -0.005))
    for t in leg.get_texts():
        t.set_color(INK)


def figure_comparison(root: Path, out: Path) -> None:
    """Validity and banked molecules against a matched query budget, for the four surviving arms."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), facecolor=SURFACE)
    loaded = [(lab, rounds(root / f"{p}.log"), q, c) for lab, p, q, c in ARMS]

    ax = axes[0]
    for lab, rs, q, c in loaded:
        xs, ys = series(rs, "model_valid", q)
        w = 5 if q == 16 else 3
        draw(ax, xs, [100 * y for y in ys], c, w)
        end_label(ax, xs, [100 * y for y in ys], lab.split(", ")[1], w)
    ax.axhline(96.9, color=AXIS, linewidth=1.0, linestyle=(0, (4, 3)), zorder=1)
    ax.text(40, 97.6, "pretrained FlowMol, 96.9%", color=MUTED, fontsize=8)
    ax.set_ylim(55, 103)
    style(ax, "verifier queries", "valid samples (%)",
          "Validity of unguided model samples",
          "128 fresh draws per snapshot; faint line raw, bold line rolling mean")

    ax = axes[1]
    for lab, rs, q, c in loaded:
        xs, ys = banked(rs, q)
        draw(ax, xs, ys, c, 1, raw=False)
        end_label(ax, xs, ys, lab.split(", ")[1], 1)
    style(ax, "verifier queries", "valid molecules",
          "Verified molecules accumulated",
          "ABE: retained certified set. ActFlow: valid guided samples produced - not the same quantity")

    fig.suptitle("ABE against ActFlow on QM9, matched at 1,600 verifier queries",
                 color=INK, fontsize=13, x=0.012, ha="left", y=1.0)
    legend(fig, [(lab, c) for lab, _, _, c in ARMS])
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(out / "qm9_comparison.png", dpi=200, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def figure_mechanism(root: Path, out: Path) -> None:
    """The half-bridge's own diagnostics across the three ABE arms."""
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 7.6), facecolor=SURFACE)
    arms = [a for a in ARMS if a[2] == 16]
    loaded = [(lab, rounds(root / f"{p}.log"), q, c) for lab, p, q, c in arms]

    for ax, (key, ylabel, note) in zip(axes.flat, MECHANISM):
        for lab, rs, q, c in loaded:
            xs, ys = series(rs, key, q)
            if not xs:
                continue
            draw(ax, xs, ys, c, 7)
        style(ax, "verifier queries", ylabel, ylabel.split(" / ")[0].split(" (")[0], note)
        if key in ("ess", "query_valid"):
            ax.set_ylim(0, 1.05)

    fig.suptitle("Does the half-bridge actually select? ABE's three arms",
                 color=INK, fontsize=13, x=0.012, ha="left", y=1.0)
    legend(fig, [(lab, c) for lab, _, _, c in arms])
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    fig.savefig(out / "qm9_mechanism.png", dpi=200, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def figure_dps(root: Path, out: Path) -> None:
    """ActFlow's guided-sample validity at the two DPS weights: the degeneracy is a tuning artifact."""
    fig, ax = plt.subplots(figsize=(7.4, 4.4), facecolor=SURFACE)
    for lab, p, c in DPS:
        rs = rounds(root / f"{p}.log")
        xs, ys = series(rs, "biased_valid", 64)
        draw(ax, xs, [100 * y for y in ys], c, 3)
        end_label(ax, xs, [100 * y for y in ys], lab, 3)
    ax.set_ylim(0, 103)
    style(ax, "verifier queries", "valid guided samples (%)",
          "ActFlow's guided samples, by DPS weight",
          "at weight 100 guidance collapses to 10.7%; at 10 the round-3 dip recovers to ~60%")
    legend(fig, [(lab, c) for lab, _, c in DPS])
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out / "qm9_dps_weight.png", dpi=200, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--experiments", type=Path, default=Path("experiments"))
    ap.add_argument("--out", type=Path, default=Path("docs/figures"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    figure_comparison(args.experiments, args.out)
    figure_mechanism(args.experiments, args.out)
    figure_dps(args.experiments, args.out)
    print(f"wrote qm9_comparison.png, qm9_mechanism.png, qm9_dps_weight.png to {args.out}")


if __name__ == "__main__":
    main()
