"""Scores the saved eval snapshots of the QM9 `qed05` runs on the properties a molecular-design result is
actually judged on, rather than on the thresholded hit rate the runs optimise.

`model_valid` is a binary: a model that drove every sample to QED 0.501 would score 1.0 and be worthless.
These are the quantities that would catch that - the QED *distribution*, synthesisability, size, and
whether the samples are distinct molecules at all.

Each `eval/XXXX/samples.sdf.gz` holds that snapshot's VALID molecules only (the ones that passed
`_is_mol_valid`), so rates here are conditional on being a hit; the hit rate itself is in the logs.

    pixi run python -m adm.evaluation.qm9.quality --out docs/figures

Writes a tidy CSV beside the figures so the scoring (a few minutes of RDKit) is not repeated.
"""

from pathlib import Path
import argparse
import csv
import gzip

from rdkit import Chem, RDLogger
from rdkit.Chem import QED, Crippen, rdMolDescriptors

import adm.sa_scorer.sascorer as sascorer

RDLogger.DisableLog("rdApp.*")

# label, run directory, queries per round
ARMS = [
    ("300 fit steps", "qm9_v12/fit300", 16),
    ("100 fit steps", "qm9_v12/calibrated", 16),
    ("DPS 10", "qm9_v12/actflow", 64),
]


def score_snapshot(path: Path) -> list[dict]:
    """Scores one snapshot's molecules.

    :param path: A `samples.sdf.gz`.
    :return: One dict per molecule RDKit could score.
    """
    with gzip.open(path) as fh:
        mols = list(Chem.ForwardSDMolSupplier(fh, sanitize=False))

    out = []
    for mol in mols:
        if mol is None:
            continue
        # `SanitizeMol` edits in place and leaves the molecule unkekulisable, so QED must see an untouched
        # copy - the same trap as in `_is_mol_valid`.
        probe = Chem.Mol(mol)
        try:
            Chem.SanitizeMol(mol)
            smiles = Chem.MolToSmiles(mol)
        except Exception:
            continue
        try:
            out.append({
                "smiles": smiles,
                "qed": QED.qed(probe),
                "sa": sascorer.calculateScore(mol),
                "logp": Crippen.MolLogP(mol),
                "heavy": mol.GetNumHeavyAtoms(),
                "rings": rdMolDescriptors.CalcNumRings(mol),
            })
        except Exception:
            continue
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--experiments", type=Path, default=Path("experiments"))
    ap.add_argument("--out", type=Path, default=Path("docs/figures"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    rows = []
    for label, run, per_round in ARMS:
        eval_dir = args.experiments / run / "eval"
        if not eval_dir.is_dir():
            continue
        for snap in sorted(eval_dir.iterdir()):
            sdf = snap / "samples.sdf.gz"
            if not sdf.exists():
                continue
            mols = score_snapshot(sdf)
            if not mols:
                continue
            queries = (int(snap.name) + 1) * per_round
            for m in mols:
                rows.append({"arm": label, "queries": queries, "iter": int(snap.name), **m})
        print(f"{label}: scored {sum(1 for r in rows if r['arm'] == label)} molecules")

    dest = args.out / "qm9_quality.csv"
    with dest.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {dest}")


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------------------- figures
# Appended so the scoring above can be run once and the figure redrawn from the CSV.

def figure(csv_path: Path, out: Path) -> None:
    """Draws the four properties a thresholded hit rate cannot show."""
    import csv as _csv
    from collections import defaultdict
    import statistics as st

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from adm.evaluation.qm9.plot_early import SLOT, INK, MUTED, AXIS, SURFACE, style, legend

    rows = list(_csv.DictReader(csv_path.open()))
    for r in rows:
        r["qed"], r["sa"] = float(r["qed"]), float(r["sa"])
        r["queries"], r["rings"] = int(r["queries"]), int(r["rings"])
    by = defaultdict(list)
    for r in rows:
        by[(r["arm"], r["queries"])].append(r)

    arms = [("300 fit steps", SLOT[0]), ("100 fit steps", SLOT[1]), ("DPS 10", SLOT[2])]
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 7.6), facecolor=SURFACE)

    def xs_of(arm):
        return sorted(q for a, q in by if a == arm)

    def tag(ax, xs, ys, label, colour, placed):
        """Direct end label, nudged clear of any label already placed on this panel.

        :param placed: Data-space y of labels already drawn here; appended to.
        """
        span = (ax.get_ylim()[1] - ax.get_ylim()[0]) or 1.0
        y = ys[-1]
        while any(abs(y - q) < 0.055 * span for q in placed):
            y += 0.055 * span
        ax.annotate(label, (xs[-1], y), xytext=(7, 0), textcoords="offset points", color=INK,
                    fontsize=8.5, va="center", zorder=5)
        placed.append(y)


    # QED, median with an interquartile band: the band is the point, since a median alone could hide a
    # distribution piled on the 0.5 threshold.
    ax = axes[0][0]
    placed = []
    for arm, c in arms:
        xs = xs_of(arm)
        med = [st.median([r["qed"] for r in by[(arm, q)]]) for q in xs]
        lo = [sorted(r["qed"] for r in by[(arm, q)])[len(by[(arm, q)]) // 4] for q in xs]
        hi = [sorted(r["qed"] for r in by[(arm, q)])[3 * len(by[(arm, q)]) // 4] for q in xs]
        ax.fill_between(xs, lo, hi, color=c, alpha=0.13, linewidth=0, zorder=2)
        ax.plot(xs, med, color=c, linewidth=2.0, zorder=3)
        tag(ax, xs, med, arm, c, placed)
    ax.axhline(0.5, color=AXIS, linewidth=1.0, linestyle=(0, (4, 3)), zorder=1)
    ax.text(40, 0.505, "the 0.5 target threshold", color=MUTED, fontsize=8)
    style(ax, "verifier queries", "QED of the hits", "Quality of the molecules found",
          "median and interquartile band; flat means the gain is not in QED")

    ax = axes[0][1]
    placed = []
    for arm, c in arms:
        xs = xs_of(arm)
        ys = [100 * sum(r["rings"] == 0 for r in by[(arm, q)]) / len(by[(arm, q)]) for q in xs]
        ax.plot(xs, ys, color=c, linewidth=2.0, zorder=3)
        tag(ax, xs, ys, arm, c, placed)
    style(ax, "verifier queries", "hits with no ring (%)", "Drift to acyclic molecules",
          "every arm drifts; the one with the best hit rate drifts furthest")

    ax = axes[1][0]
    placed = []
    for arm, c in arms:
        xs = xs_of(arm)
        ys = [st.median([r["sa"] for r in by[(arm, q)]]) for q in xs]
        ax.plot(xs, ys, color=c, linewidth=2.0, zorder=3)
        tag(ax, xs, ys, arm, c, placed)
    style(ax, "verifier queries", "SA score (1 easy - 10 hard)", "Synthetic accessibility",
          "median; flat means nothing was traded away here")

    ax = axes[1][1]
    # Before the loop: `tag` sizes its stagger against the axis span, so the limits must be final first.
    ax.set_ylim(80, 103)
    placed = []
    for arm, c in arms:
        xs = xs_of(arm)
        ys = [100 * len({r["smiles"] for r in by[(arm, q)]}) / len(by[(arm, q)]) for q in xs]
        ax.plot(xs, ys, color=c, linewidth=2.0, zorder=3)
        tag(ax, xs, ys, arm, c, placed)
    style(ax, "verifier queries", "distinct SMILES in snapshot (%)", "No mode collapse",
          "100% means every hit in the snapshot is a different molecule")

    fig.suptitle("What a thresholded hit rate hides: the molecules themselves",
                 color=INK, fontsize=13, x=0.012, ha="left", y=1.0)
    fig.text(0.012, 0.952, "scored from the saved eval snapshots; 300 fit steps is still running",
             color=MUTED, fontsize=8.5, ha="left")
    legend(fig, arms)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    fig.savefig(out / "qm9_quality.png", dpi=200, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
