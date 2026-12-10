"""Figures for `docs/qm9_early.md` that concern scaffolds, the reference sweep and the target runs.

Expensive inputs are cached as CSVs next to the figures, so the plots rebuild without the eval files:

    pixi run python -m adm.evaluation.qm9.plot_scaffolds --recompute          # reads experiments/*/eval
    pixi run python -m adm.evaluation.qm9.plot_scaffolds --sweep_out a.out b.out   # parses ref_sweep logs
    pixi run python -m adm.evaluation.qm9.plot_scaffolds                      # plots from the CSVs
"""

from pathlib import Path
import argparse
import csv
import random
import re
import statistics as st

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from rdkit.Chem import QED  # noqa: E402
from rdkit.Chem.Scaffolds import MurckoScaffold  # noqa: E402

from adm.evaluation.qm9.coverage import valid_mols  # noqa: E402
from adm.evaluation.qm9.plot_early import (  # noqa: E402
    AXIS, GRID, INK, MUTED, SLOT, SURFACE, draw, end_label, legend, rounds, series, smooth, style,
)

# Plain-validity arms for the matched scaffold count: label, run directory
PLAIN = [
    ("v8 ActFlow DPS 100", "qm9_v8/actflow"),
    ("v8 ABE, margin, Gaussian", "qm9_v8/abe"),
    ("v11 ActFlow DPS 10", "qm9_v11/actflow"),
    ("v10 ABE, calibrated", "qm9_v10/calibrated"),
    ("v10 ABE, margin", "qm9_v10/margin"),
    ("v11 ABE, CTMC+heat", "qm9_v11/abe_ctmc"),
]
# qed05 arms of v12: label, run directory, queries per round, colour slot
QED05 = [
    ("ABE, calibrated (100 steps)", "qm9_v12/calibrated", 16, SLOT[0]),
    ("ABE, 300 fit steps", "qm9_v12/fit300", 16, SLOT[1]),
    ("ActFlow, DPS 10", "qm9_v12/actflow", 64, SLOT[3]),
]
V13 = [("rings3", "qm9_v13/rings3", SLOT[0]), ("qed05 + rings2", "qm9_v13/qed05_rings2", SLOT[2])]


def scaffold_of(mol) -> str | None:
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
    except Exception:  # noqa: BLE001 - a molecule without a scaffold is skipped
        return None


def snapshots(run: Path) -> list[Path]:
    return sorted(p for p in (run / "eval").iterdir() if (p / "samples.sdf.gz").exists())


def rarefied(pool: list[str], n: int, reps: int = 200) -> float:
    return st.mean(len(set(random.sample(pool, n))) for _ in range(reps))


def compute_plain(root: Path, out: Path, n: int = 190) -> None:
    """Matched-n distinct scaffolds, first 10% against last 25% of snapshots, per plain-validity arm."""
    random.seed(0)
    rows = []
    for label, d in PLAIN:
        snaps = [[x for x in map(scaffold_of, valid_mols(p / "samples.sdf.gz")) if x is not None] for p in snapshots(root / d)]
        k = len(snaps)
        a = [x for s in snaps[: max(2, k // 10)] for x in s]
        b = [x for s in snaps[-(k // 4):] for x in s]
        m = min(n, len(a), len(b))
        rows.append(dict(arm=label, n=m, early=rarefied(a, m), late=rarefied(b, m),
                         acyc_early=sum(x == "" for x in a) / len(a), acyc_late=sum(x == "" for x in b) / len(b)))
    write(out / "qm9_scaffolds_plain.csv", rows)


def compute_qed05(root: Path, out: Path) -> None:
    """Per snapshot of the v12 arms: queries, QED > 0.5 hits, distinct scaffolds among hits, acyclic share."""
    rows = []
    for label, d, q, _ in QED05:
        for p in snapshots(root / d):
            hits = [m for m in valid_mols(p / "samples.sdf.gz") if QED.qed(m) > 0.5]
            sc = [x for x in map(scaffold_of, hits) if x is not None]
            rows.append(dict(arm=label, queries=q * (int(p.name) + 1), hits=len(hits), scaffolds=len(set(sc)),
                             acyclic=sum(x == "" for x in sc) / max(1, len(sc))))
    write(out / "qm9_qed05_scaffolds.csv", rows)


SWEEP_ROW = re.compile(
    r"^(?P<name>.+?)\s+valid (?P<valid>[\d.]+) \| same-mol (?P<same>[\d.]+) scaf-changed (?P<changed>[\d.]+) \| "
    r"scaffolds/\d+ draws\s+(?P<distinct>\d+) new-vs-source\s+(?P<new>\d+) \| per-100-valid (?P<per100>[\d.na]+) acyclic (?P<acyclic>[\d.]+)")


def parse_sweep(paths: list[Path], out: Path) -> None:
    """Collects the result rows of the reference sweep logs, keeping the first row of a repeated name."""
    seen, rows = set(), []
    for path in paths:
        for line in path.read_text().splitlines():
            m = SWEEP_ROW.match(line.strip())
            if m is None or m["name"] in seen:
                continue
            seen.add(m["name"])
            rows.append({k: m[k] for k in ("name", "valid", "same", "changed", "distinct", "new", "per100", "acyclic")})
    write(out / "qm9_reference_sweep.csv", rows)


def write(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def read(path: Path) -> list[dict]:
    with path.open() as f:
        return list(csv.DictReader(f))


def figure_plain(out: Path) -> None:
    """Distinct scaffolds at matched sample size fall for every plain-validity arm."""
    rows = read(out / "qm9_scaffolds_plain.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), facecolor=SURFACE, gridspec_kw=dict(width_ratios=[1.4, 1]))

    ax = axes[0]
    for i, r in enumerate(rows):
        e, l = float(r["early"]), float(r["late"])
        ax.plot([e, l], [i, i], color=AXIS, linewidth=2.0, zorder=2)
        ax.plot(e, i, "o", color="white", markeredgecolor=MUTED, markersize=8, markeredgewidth=1.6, zorder=3)
        ax.plot(l, i, "o", color=SLOT[0], markersize=8, markeredgecolor=SURFACE, markeredgewidth=1.6, zorder=4)
        ax.annotate(f"{l - e:+.0f}", (min(e, l), i), xytext=(-9, 0), textcoords="offset points",
                    ha="right", va="center", color=INK, fontsize=8.5)
    ax.set_yticks(range(len(rows)), [r["arm"] for r in rows], color=INK, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(95, 150)
    style(ax, "distinct Bemis-Murcko scaffolds in 190 valid molecules", "",
          "Scaffold count at matched sample size",
          "open dot: first 10% of snapshots; filled dot: last 25%")

    ax = axes[1]
    sub = rows
    for i, r in enumerate(sub):
        e, l = 100 * float(r["acyc_early"]), 100 * float(r["acyc_late"])
        ax.plot([e, l], [i, i], color=AXIS, linewidth=2.0, zorder=2)
        ax.plot(e, i, "o", color="white", markeredgecolor=MUTED, markersize=8, markeredgewidth=1.6, zorder=3)
        ax.plot(l, i, "o", color=SLOT[1], markersize=8, markeredgecolor=SURFACE, markeredgewidth=1.6, zorder=4)
    ax.set_yticks(range(len(sub)), [r["arm"] for r in sub], color=INK, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 45)
    style(ax, "acyclic molecules among valid (%)", "", "Share on the empty scaffold",
          "every acyclic molecule counts as one scaffold")
    fig.suptitle("Plain validity: the scaffold count falls for every arm, ABE and ActFlow alike",
                 color=INK, fontsize=13, x=0.012, ha="left", y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out / "qm9_scaffolds_plain.png", dpi=200, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def figure_sweep(out: Path) -> None:
    """New scaffolds against validity for every dispersal setting of the one-shot sweep."""
    rows = {r["name"]: r for r in read(out / "qm9_reference_sweep.csv")}

    def pick(prefix_list):
        return [rows[k] for k in prefix_list if k in rows]

    levy = pick(["Levy a=1  step 0.05 (used)", "Levy a=1  step 0.2", "Levy a=1  step 0.5", "Levy a=1  step 0.9"])
    raw = pick(["CTMC heat, rates x1 (used)", "CTMC heat, rates x4"])
    regen = pick(["CTMC x1 -> regen noise 0.05", "CTMC x4 -> regen noise 0.05", "CTMC x4 -> regen noise 0.2",
                  "CTMC x4 -> regen noise 0.5", "CTMC x8 -> regen noise 0.2"])
    masked = pick(["masked CTMC x4 (20 steps) raw", "masked CTMC x8 (20 steps) raw",
                   "masked CTMC x8 -> regen 0.05", "masked CTMC x8 -> regen 0.2"])
    gauss = pick(["Gaussian  step 0.5"])
    ctrl = rows["control: fresh model draw"]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0), facecolor=SURFACE)
    ax = axes[0]
    x = lambda r: 100 * float(r["valid"])
    y = lambda r: float(r["new"])
    groups = [("Levy, step 0.05 to 0.9", levy, SLOT[0], "o"), ("CTMC, raw edit (off chart)", raw, SLOT[1], "s"),
              ("CTMC edit, then regenerate", regen, SLOT[2], "^"), ("CTMC masked", masked, SLOT[3], "D"),
              ("Gaussian, step 0.5", gauss, MUTED, "o")]
    for lab, rs, c, mk in groups:
        ax.plot([x(r) for r in rs], [y(r) for r in rs], mk, color=c, markersize=8, markeredgecolor=SURFACE,
                markeredgewidth=1.6, zorder=4, label=lab)
    ax.plot([x(r) for r in levy], [y(r) for r in levy], color=SLOT[0], linewidth=1.5, zorder=3)
    ax.axhline(y(ctrl), color=AXIS, linewidth=1.0, linestyle=(0, (4, 3)), zorder=1)
    ax.text(80.5, y(ctrl) + 2.5, f"fresh draw from the model: {y(ctrl):.0f}", color=MUTED, fontsize=8.5)
    for r, t in zip(levy, ["0.05", "0.2", "0.5", "0.9"]):
        ax.annotate(f"step {t}", (x(r), y(r)), xytext=(-9, 0), textcoords="offset points", ha="right", va="center",
                    color=INK, fontsize=8.5)
    ax.text(80.5, 8, "off the chart: raw CTMC edits, 46% and 9% valid\n(11 and 6 new scaffolds)", color=MUTED, fontsize=8.5)
    ax.set_xlim(80, 100.5)
    ax.set_ylim(0, 125)
    style(ax, "valid after dispersal (%)", "scaffolds not among the source's",
          "More long jumps add scaffolds; atom edits do not",
          "192 source molecules, one seed; up and to the right is better")

    ax = axes[1]
    names = ["Levy step 0.05", "Levy step 0.9", "CTMC x4, regen 0.5", "masked CTMC x8, raw"]
    keys = ["Levy a=1  step 0.05 (used)", "Levy a=1  step 0.9", "CTMC x4 -> regen noise 0.5", "masked CTMC x8 (20 steps) raw"]
    cols = [SLOT[0], SLOT[0], SLOT[2], SLOT[3]]
    vals = [100 * float(rows[k]["acyclic"]) for k in keys]
    ax.barh(range(4), vals, color=cols, height=0.55, zorder=3)
    for i, v in enumerate(vals):
        ax.text(v + 0.6, i, f"{v:.0f}%", va="center", color=INK, fontsize=9)
    ax.set_yticks(range(4), names, color=INK, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 32)
    style(ax, "acyclic molecules among valid (%)", "", "Masked edits open rings",
          "the empty scaffold is shared by every acyclic molecule")
    legend(fig, [(lab, c) for lab, _, c, _ in groups])
    fig.suptitle("Which dispersal moves molecules to new scaffolds?", color=INK, fontsize=13, x=0.012, ha="left", y=1.0)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(out / "qm9_reference_sweep.png", dpi=200, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def figure_targets(root: Path, out: Path) -> None:
    """Target hit rate of the v13 ring targets, and the qed05 hits that flatten onto the empty scaffold."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), facecolor=SURFACE)

    ax = axes[0]
    for lab, d, c in V13:
        xs, ys = series(rounds(root / f"{d}.log"), "model_valid", 16)
        draw(ax, xs, [100 * v for v in ys], c, 5)
        end_label(ax, xs, [100 * v for v in ys], lab, 5)
    ax.set_xlim(0, 2000)
    ax.set_ylim(0, 100)
    style(ax, "verifier queries", "samples meeting the target (%)", "Ring targets (v13)",
          "256 fresh draws per snapshot; pretrained model: rings3 18%, qed05+rings2 4%")

    ax = axes[1]
    for lab, d, q, c in QED05:
        xs, ys = series(rounds(root / f"{d}.log"), "model_valid", q)
        w = 5 if q == 16 else 3
        draw(ax, xs, [100 * v for v in ys], c, w)
    ax.set_xlim(0, 1700)
    style(ax, "verifier queries", "samples with QED > 0.5 (%)", "qed05 (v12)", "hit rate keeps climbing")
    ax.legend(handles=[Line2D([], [], color=c, linewidth=2.0, label=lab) for lab, _, _, c in QED05],
              loc="lower right", frameon=False, fontsize=8.5, labelcolor=INK)

    ax = axes[2]
    rows = read(out / "qm9_qed05_scaffolds.csv")
    for lab, d, q, c in QED05:
        rs = [r for r in rows if r["arm"] == lab]
        xs = [int(r["queries"]) for r in rs]
        ys = [100 * float(r["acyclic"]) for r in rs]
        w = 5 if q == 16 else 3
        draw(ax, xs, ys, c, w)
    ax.set_xlim(0, 1700)
    style(ax, "verifier queries", "acyclic molecules among hits (%)", "Acyclic share of the hits (v12)",
          "acyclic molecules share the empty scaffold")
    fig.suptitle("Targets: ring targets raise the hit rate and cannot flatten onto the empty scaffold, qed05 can",
                 color=INK, fontsize=13, x=0.012, ha="left", y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out / "qm9_targets.png", dpi=200, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--experiments", type=Path, default=Path("experiments"))
    ap.add_argument("--out", type=Path, default=Path("docs/figures"))
    ap.add_argument("--recompute", action="store_true", help="rebuild the scaffold CSVs from the eval files")
    ap.add_argument("--sweep_out", type=Path, nargs="*", help="ref_sweep logs to parse into the sweep CSV")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    if args.recompute:
        compute_plain(args.experiments, args.out)
        compute_qed05(args.experiments, args.out)
    if args.sweep_out:
        parse_sweep(args.sweep_out, args.out)

    figure_plain(args.out)
    figure_sweep(args.out)
    figure_targets(args.experiments, args.out)


if __name__ == "__main__":
    main()
