"""The QM9 panels ActFlow reports - coverage, diversity, validity, and the coverage-validity trade-off -
computed for our `qed05` runs so the two are read the same way.

Two differences from the published figure, both stated on the figure itself:

- **"Validity" here is our target, not well-formedness.** Our runs optimise `--mol_target qed05`: valid AND
  QED > 0.5, a 23% base rate. ActFlow's panel (c) is plain validity, which starts at ~93% and stays flat.
  The curves are therefore not comparable in level; what is comparable is the shape and the ordering.
- **One seed.** The published error bars are across seeds. Ours cannot be: the spread drawn in panel (d)
  is across the final quarter's snapshots of a single run, which measures eval noise, not run-to-run
  variance. It is drawn so the panel is not read as tighter than it is.

Coverage is distinct Bemis-Murcko scaffolds among a snapshot's hits (`qm9.coverage.scaffolds`); ECFP4
Tanimoto is near-degenerate at <=9 heavy atoms, so it would just restate the hit count.

    pixi run python -m adm.evaluation.qm9.plot_actflow_panels --out docs/figures
"""

from pathlib import Path
import argparse
import csv
import re
import statistics as st

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

from adm.evaluation.qm9.plot_early import (  # noqa: E402
    SLOT, INK, MUTED, AXIS, SURFACE, style, smooth, legend,
)
from adm.evaluation.qm9.coverage import scaffolds, valid_mols  # noqa: E402

# label, run directory, queries per round, colour
ARMS = [
    ("ABE, 300 fit steps", "qm9_v12/fit300", 16, SLOT[0]),
    ("ABE, 100 fit steps", "qm9_v12/calibrated", 16, SLOT[1]),
    ("ActFlow, DPS 10", "qm9_v12/actflow", 64, SLOT[2]),
]


def log_metrics(log: Path) -> dict[int, dict]:
    """:return: `iter -> {metric: value}` for the eval rounds of one run."""
    out = {}
    for line in log.read_text().splitlines():
        m = re.search(r"iter=(\d+)\) (.*)", line)
        if m is None:
            continue
        d = {k: float(v) for k, v in re.findall(r"([a-z_]+): ([\d.e+-]+)", m.group(2))}
        if "model_valid" in d:
            out[int(m.group(1))] = d
    return out


def collect(root: Path, cache: Path) -> list[dict]:
    """Scores every snapshot of every arm, caching, since scaffold perception is the slow part.

    :return: Rows of `arm, queries, coverage, vendi, validity`.
    """
    if cache.exists():
        rows = list(csv.DictReader(cache.open()))
        for r in rows:
            r["queries"], r["coverage"] = int(r["queries"]), int(r["coverage"])
            r["vendi"], r["validity"] = float(r["vendi"]), float(r["validity"])
        return rows

    rows = []
    for label, run, per_round, _ in ARMS:
        metrics = log_metrics(root / f"{run}.log")
        for snap in sorted((root / run / "eval").iterdir()):
            sdf = snap / "samples.sdf.gz"
            it = int(snap.name)
            if not sdf.exists() or it not in metrics:
                continue
            rows.append({
                "arm": label,
                "queries": per_round * (it + 1),
                "coverage": len(scaffolds(valid_mols(sdf))),
                "vendi": metrics[it].get("vendi", float("nan")),
                "validity": 100 * metrics[it]["model_valid"],
            })
        print(f"{label}: {sum(1 for r in rows if r['arm'] == label)} snapshots")

    with cache.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows


def panel(ax, rows, key, ylabel, title, note, pre=None):
    """Draws one arm per series, faint raw under a rolling mean, with a direct end label."""
    placed = []
    for label, _, per_round, colour in ARMS:
        g = sorted((r for r in rows if r["arm"] == label), key=lambda r: r["queries"])
        if not g:
            continue
        xs = [r["queries"] for r in g]
        ys = [r[key] for r in g]
        w = 5 if per_round == 16 else 3
        ax.plot(xs, ys, color=colour, linewidth=1.0, alpha=0.22, zorder=2)
        sm = smooth(ys, w)
        ax.plot(xs, sm, color=colour, linewidth=2.0, zorder=3)
        ax.plot(xs[-1:], sm[-1:], "o", color=colour, markersize=5, zorder=4)
        span = (max(sm) - min(sm)) or 1.0
        y = sm[-1]
        while any(abs(y - q) < 0.09 * span for q in placed):
            y += 0.09 * span
        ax.annotate(label.split(", ")[1], (xs[-1], y), xytext=(7, 0), textcoords="offset points",
                    color=INK, fontsize=8.5, va="center", zorder=5)
        placed.append(y)
    if pre is not None:
        ax.axhline(pre, color=AXIS, linewidth=1.0, linestyle=(0, (4, 3)), zorder=1)
        ax.annotate("pretrained", (ax.get_xlim()[1], pre), xytext=(-4, 4), textcoords="offset points",
                    color=MUTED, fontsize=8, ha="right", zorder=5)
    style(ax, "verifier queries", ylabel, title, note)


def figure(rows, out: Path) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(19.5, 4.4), facecolor=SURFACE)

    pre = {k: st.mean([r[k] for r in rows if r["queries"] <= 64]) for k in ("coverage", "vendi", "validity")}

    panel(axes[0], rows, "coverage", "distinct scaffolds", "(a) QM9 coverage",
          "Bemis-Murcko scaffolds among a snapshot's hits", pre["coverage"])
    panel(axes[1], rows, "vendi", "Vendi score", "(b) QM9 diversity",
          "computed over the hits, so it tracks the hit rate", pre["vendi"])
    panel(axes[2], rows, "validity", "target hit rate (%)", "(c) QM9 validity",
          "our target is valid AND QED > 0.5 - not plain validity", pre["validity"])

    # (d) the trade-off. One seed, so the bars are the final quarter's snapshot spread, not seed variance.
    ax = axes[3]
    for label, _, _, colour in ARMS:
        g = sorted((r for r in rows if r["arm"] == label), key=lambda r: r["queries"])
        if not g:
            continue
        tail = g[3 * len(g) // 4:]
        cx, vy = [r["coverage"] for r in tail], [r["validity"] for r in tail]
        ax.errorbar(st.mean(cx), st.mean(vy),
                    xerr=st.pstdev(cx) if len(cx) > 1 else 0, yerr=st.pstdev(vy) if len(vy) > 1 else 0,
                    fmt="s", color=colour, markersize=8, capsize=3, linewidth=1.6, zorder=3)
        ax.annotate(label.split(", ")[1], (st.mean(cx), st.mean(vy)), xytext=(0, 13),
                    textcoords="offset points", color=INK, fontsize=8.5, ha="center", zorder=5)
    ax.plot([pre["coverage"]], [pre["validity"]], "*", color=AXIS, markersize=14, zorder=3)
    ax.annotate("pretrained", (pre["coverage"], pre["validity"]), xytext=(0, 13),
                textcoords="offset points", color=MUTED, fontsize=8.5, ha="center", zorder=5)
    style(ax, "distinct scaffolds", "target hit rate (%)", "(d) coverage vs hit rate",
          "final quarter; bars are snapshot spread of ONE seed, not seed variance")

    fig.suptitle("QM9 on the ActFlow panels, at a 23% base rate (target: valid and QED > 0.5)",
                 color=INK, fontsize=13, x=0.006, ha="left", y=1.0)
    fig.text(0.006, 0.945, "one seed; 300 fit steps is still running, so its lines stop early",
             color=MUTED, fontsize=8.5, ha="left")
    legend(fig, [(lab, c) for lab, _, _, c in ARMS])
    fig.tight_layout(rect=(0, 0.07, 1, 0.92))
    fig.savefig(out / "qm9_actflow_panels.png", dpi=200, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--experiments", type=Path, default=Path("experiments"))
    ap.add_argument("--out", type=Path, default=Path("docs/figures"))
    ap.add_argument("--refresh", action="store_true", help="rescore instead of reading the cache")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    cache = args.out / "qm9_actflow_panels.csv"
    if args.refresh and cache.exists():
        cache.unlink()
    rows = collect(args.experiments, cache)
    figure(rows, args.out)
    print(f"wrote qm9_actflow_panels.png and {cache.name} to {args.out}")


if __name__ == "__main__":
    main()
