"""Figures for the QM9 `--mol_target qed05` runs (experiments/qm9_v12): the equal-budget comparison, the
eps_fit result, and selection decaying as the model improves.

Queries (not rounds) is the comparable x axis: ABE logs 16 a round, ActFlow 64.

`fit300` is a run in progress, so its lines stop where its budget stops. Every panel says so, because a
figure that implied three completed runs would be wrong.

    pixi run python -m adm.evaluation.qm9.plot_fit --out docs/figures
"""

from pathlib import Path
import argparse

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

from adm.evaluation.qm9.plot_early import (  # noqa: E402
    SLOT, INK, MUTED, GRID, AXIS, SURFACE, rounds, series, smooth, style, draw, end_label, legend,
)

# label, log path, queries per round, colour slot. Slot order is the colourblind-safety mechanism, so the
# arms take slots by importance and the order is never cycled.
ARMS = [
    ("ABE, 300 fit steps", "qm9_v12/fit300", 16, SLOT[0]),
    ("ABE, 100 fit steps", "qm9_v12/calibrated", 16, SLOT[1]),
    ("ActFlow, DPS 10", "qm9_v12/actflow", 64, SLOT[2]),
]
ABE = [a for a in ARMS if a[2] == 16]

BASE_RATE = 23.0  # pretrained FlowMol samples that are valid and QED > 0.5, measured on 122 stored samples


def load(root: Path, arms: list) -> list:
    """:return: `(label, rounds, queries_per_round, colour)` per arm, skipping any log not on disk."""
    out = []
    for lab, p, q, c in arms:
        log = root / f"{p}.log"
        if log.exists():
            out.append((lab, rounds(log), q, c))
    return out


def budget_note(loaded: list) -> str:
    """:return: A note naming each arm's spent budget, so no panel implies three completed runs."""
    parts = []
    for lab, rs, q, _ in loaded:
        parts.append(f"{lab.split(', ')[1]} {(rs[-1]['iter'] + 1) * q}")
    return "verifier queries spent - " + ", ".join(parts)


def figure_headline(root: Path, out: Path) -> None:
    """Hit rate and banked molecules against a matched query budget."""
    loaded = load(root, ARMS)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), facecolor=SURFACE)

    ax = axes[0]
    for lab, rs, q, c in loaded:
        xs, ys = series(rs, "model_valid", q)
        ys = [100 * y for y in ys]
        w = 5 if q == 16 else 3
        draw(ax, xs, ys, c, w)
        end_label(ax, xs, ys, lab.split(", ")[1], w)
    ax.axhline(BASE_RATE, color=AXIS, linewidth=1.0, linestyle=(0, (4, 3)), zorder=1)
    ax.text(1180, BASE_RATE - 3.4, f"pretrained FlowMol, {BASE_RATE}%", color=MUTED, fontsize=8)
    ax.set_ylim(5, 75)
    style(ax, "verifier queries", "samples hitting the target (%)",
          "Unguided model samples that are valid and QED > 0.5",
          "256 fresh draws per snapshot; faint line raw, bold line rolling mean")

    ax = axes[1]
    for lab, rs, q, c in loaded:
        if "positives" not in rs[0]:
            continue  # ActFlow banks no certified set; plotting its sample count here would not be the same quantity
        xs, ys = series(rs, "positives", q)
        draw(ax, xs, ys, c, 1, raw=False)
        end_label(ax, xs, ys, lab.split(", ")[1], 1)
    style(ax, "verifier queries", "molecules in D+",
          "Verified hits banked by the two ABE arms",
          "ActFlow is omitted here: it keeps no certified set, so its count is not this quantity")

    fig.suptitle("Fit steps, not dispersal: QM9 at a 23% base rate", color=INK, fontsize=13, x=0.012,
                 ha="left", y=1.0)
    fig.text(0.012, 0.945, budget_note(loaded), color=MUTED, fontsize=8.5, ha="left")
    legend(fig, [(lab, c) for lab, _, _, c in loaded])
    fig.tight_layout(rect=(0, 0.06, 1, 0.93))
    fig.savefig(out / "qm9_fit_headline.png", dpi=200, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def figure_transfer(root: Path, out: Path) -> None:
    """The eps_fit diagnosis: the half-bridge finds hits the fit step fails to transfer, and why fit_loss
    cannot show it.
    """
    loaded = load(root, ABE)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), facecolor=SURFACE)

    ax = axes[0]
    for lab, rs, q, c in loaded:
        xq, yq = series(rs, "query_valid", q)
        xm, ym = series(rs, "model_valid", q)
        # The gap at each eval: what selection found, minus what the model absorbed.
        gaps = [(x, 100 * (dict(zip(xq, yq))[x] - m)) for x, m in zip(xm, ym) if x in dict(zip(xq, yq))]
        gx, gy = [g[0] for g in gaps], [g[1] for g in gaps]
        # No raw trace here: the per-eval gap is a difference of two noisy rates, so its spread swamps the
        # trend at any alpha. A wide window only - and the subtitle says the series is smoothed.
        draw(ax, gx, gy, c, 9, raw=False)
        end_label(ax, gx, gy, lab.split(", ")[1], 9)
    ax.axhline(0, color=AXIS, linewidth=1.0, zorder=1)
    style(ax, "verifier queries", "query_valid - model_valid (points)",
          "The transfer gap: found, but not absorbed",
          "9-eval rolling mean of a difference of two noisy rates; lower means the fit keeps up")

    ax = axes[1]
    for lab, rs, q, c in loaded:
        gr = [r["groups"] for r in rs if "groups" in r and "fit_loss" in r][1:]
        fl = [r["fit_loss"] for r in rs if "groups" in r and "fit_loss" in r][1:]
        ax.plot(gr, fl, "o", color=c, markersize=4, alpha=0.75, markeredgecolor=SURFACE,
                markeredgewidth=0.5, zorder=3)
        ax.annotate(lab.split(", ")[1], (gr[-1], fl[-1]), xytext=(7, 0), textcoords="offset points",
                    color=INK, fontsize=8.5, va="center", zorder=5)
    style(ax, "scaffold groups in D+", "fit_loss",
          "Why fit_loss is not a convergence measure",
          "it tracks how broad the target has become (r = +0.69 and +0.96), not how well the fit converged")

    fig.suptitle("Diagnosing the bottleneck: the fit step, not the dispersal pool",
                 color=INK, fontsize=13, x=0.012, ha="left", y=1.0)
    fig.text(0.012, 0.945, budget_note(loaded), color=MUTED, fontsize=8.5, ha="left")
    legend(fig, [(lab, c) for lab, _, _, c in loaded])
    fig.tight_layout(rect=(0, 0.06, 1, 0.93))
    fig.savefig(out / "qm9_fit_transfer.png", dpi=200, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def figure_selection(root: Path, out: Path) -> None:
    """Selection fading as the model improves: a better model yields a cleaner pool, so psi finds less to
    penalise. The same coupling capped psi on the saturated validity target.
    """
    loaded = load(root, ABE)
    panels = [("ess", "Effective sample size / N", "1.0 means the half-bridge is not selecting at all", (0, 1.05)),
              ("psi_mean", "Mean penalty psi", "0 means the cost never fires", None)]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), facecolor=SURFACE)

    for ax, (key, ylabel, note, ylim) in zip(axes, panels):
        for lab, rs, q, c in loaded:
            xs, ys = series(rs, key, q)
            draw(ax, xs, ys, c, 7)
            end_label(ax, xs, ys, lab.split(", ")[1], 7)
        if ylim:
            ax.set_ylim(*ylim)
        style(ax, "verifier queries", ylabel, ylabel.split(" / ")[0], note)

    fig.suptitle("Selection fades as the model improves", color=INK, fontsize=13, x=0.012, ha="left", y=1.0)
    fig.text(0.012, 0.945, budget_note(loaded), color=MUTED, fontsize=8.5, ha="left")
    legend(fig, [(lab, c) for lab, _, _, c in loaded])
    fig.tight_layout(rect=(0, 0.06, 1, 0.93))
    fig.savefig(out / "qm9_fit_selection.png", dpi=200, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--experiments", type=Path, default=Path("experiments"))
    ap.add_argument("--out", type=Path, default=Path("docs/figures"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    figure_headline(args.experiments, args.out)
    figure_transfer(args.experiments, args.out)
    figure_selection(args.experiments, args.out)
    print(f"wrote qm9_fit_headline.png, qm9_fit_transfer.png, qm9_fit_selection.png to {args.out}")


if __name__ == "__main__":
    main()
