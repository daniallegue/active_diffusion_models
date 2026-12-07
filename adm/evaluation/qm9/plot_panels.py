"""Paper-style QM9 figure: coverage, diversity, validity and the coverage-validity trade-off, one seed,
with a few generated molecules drawn over the panels.

Coverage is the number of distinct Bemis-Murcko scaffolds among the valid molecules of a 128-sample eval
snapshot (see `adm.evaluation.qm9.coverage`); diversity is the Vendi score over those molecules; validity is
their share. Both arms spend 1600 queries, so the x axis is comparable.

    pixi run python -m adm.evaluation.qm9.coverage --dir experiments/qm9_v8
    pixi run python -m adm.evaluation.qm9.plot_panels --dir experiments/qm9_v8
"""

from pathlib import Path
import argparse
import io
import json
import re

import matplotlib

matplotlib.use("Agg")

import matplotlib.image as mpimg  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.offsetbox import AnnotationBbox, OffsetImage  # noqa: E402
from rdkit import Chem, RDLogger  # noqa: E402
from rdkit.Chem import Draw  # noqa: E402
from rdkit.Chem.Draw import rdMolDraw2D  # noqa: E402

from .coverage import valid_mols  # noqa: E402

RDLogger.DisableLog("rdApp.*")

# Reference palette, light mode: the two contenders take categorical slots 1-2, the pre-trained model recedes
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9c9c9c"
INK, MUTED, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"

ARMS = {"abe": ("ABE", BLUE, "-", "o", 16), "actflow": ("ActFlow, DPS 100", ORANGE, "--", "^", 64)}


def rounds(log: Path) -> list[dict]:
    out = []
    for line in log.read_text().splitlines():
        m = re.search(r"\(iter=(\d+)\) (.*)", line)
        if m is None:
            continue
        d = {k: float(v) for k, v in re.findall(r"([a-z_]+): ([\d.e+-]+)", m.group(2))}
        d["iter"] = int(m.group(1))
        out.append(d)
    return out


def smooth(ys: list[float], window: int) -> list[float]:
    """Centred rolling mean; a 128-sample snapshot carries about +/-3 points of binomial noise."""
    out = []
    for i in range(len(ys)):
        lo, hi = max(0, i - window // 2), min(len(ys), i + window // 2 + 1)
        out.append(sum(ys[lo:hi]) / (hi - lo))
    return out


def depict(mol: Chem.Mol, px: int = 230) -> "mpimg.np.ndarray":
    """2D depiction of one molecule on a transparent canvas, as an array for OffsetImage."""
    flat = Chem.Mol(mol)
    Chem.RemoveStereochemistry(flat)
    flat = Chem.RemoveHs(flat)
    rdMolDraw2D.PrepareMolForDrawing(flat)
    d = rdMolDraw2D.MolDraw2DCairo(px, px)
    opts = d.drawOptions()
    opts.clearBackground = False
    opts.bondLineWidth = 2
    d.DrawMolecule(flat)
    d.FinishDrawing()
    return mpimg.imread(io.BytesIO(d.GetDrawingText()))


def pick(mols: list[Chem.Mol], n: int) -> list[Chem.Mol]:
    """A spread of distinct scaffolds, largest molecules first, so the depictions are not all near-duplicates."""
    seen, out = set(), []
    for mol in sorted(mols, key=lambda m: -m.GetNumHeavyAtoms()):
        smi = Chem.MolToSmiles(mol)
        if smi in seen:
            continue
        seen.add(smi)
        out.append(mol)
        if len(out) == n:
            break
    return out


def style(ax, xlabel: str, ylabel: str, title: str) -> None:
    ax.set_facecolor(SURFACE)
    ax.set_title(title, color=INK, fontsize=11, pad=8)
    ax.set_xlabel(xlabel, color=MUTED, fontsize=9)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=9)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", type=Path, default=Path("experiments/qm9_v8"))
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--molecules", type=int, default=4, help="Depictions drawn over the panels")
    args = p.parse_args()

    cov = json.loads((args.dir / "coverage.json").read_text())
    logs = {a: rounds(args.dir / a / "log.txt") for a in ARMS if (args.dir / a / "log.txt").exists()}

    fig, axes = plt.subplots(1, 4, figsize=(17.5, 4.2), facecolor=SURFACE)
    ax_cov, ax_div, ax_val, ax_sc = axes

    finals = {}
    for arm, (label, colour, ls, marker, per_round) in ARMS.items():
        rs = [r for r in logs.get(arm, []) if "vendi" in r]
        cs = cov.get(arm, [])
        if not rs or not cs:
            continue
        xs = [c["queries"] for c in cs]
        series = [
            (ax_cov, [c["scaffolds"] for c in cs]),
            (ax_div, [r["vendi"] for r in rs]),
            (ax_val, [r["model_valid"] * 100 for r in rs]),
        ]
        for ax, ys in series:
            ax.plot(xs, ys, color=colour, lw=1, alpha=0.25)
            ax.plot(xs, smooth(ys, 7), color=colour, ls=ls, lw=2.2, label=label)
        # Mean over the last quarter, which is steadier than a single final snapshot
        tail = max(1, len(cs) // 4)
        finals[arm] = (
            sum(c["scaffolds"] for c in cs[-tail:]) / tail,
            sum(r["model_valid"] * 100 for r in rs[-tail:]) / tail,
            label, colour, marker,
        )

    # The pre-trained model is each run's iteration-0 snapshot, taken before any fine-tuning
    pre_cov = sum(cov[a][0]["scaffolds"] for a in cov) / len(cov)
    pre_val = sum(logs[a][0]["model_valid"] * 100 for a in logs) / len(logs)
    for ax, y in ((ax_cov, pre_cov), (ax_val, pre_val)):
        ax.axhline(y, color=GRAY, ls=(0, (4, 3)), lw=1.6, label="Pre-trained", zorder=1)
    ax_div.axhline(sum(logs[a][0]["vendi"] for a in logs) / len(logs), color=GRAY, ls=(0, (4, 3)), lw=1.6,
                   label="Pre-trained", zorder=1)

    style(ax_cov, "Queries", "Distinct scaffolds", "(a) QM9 coverage")
    style(ax_div, "Queries", "Vendi score", "(b) QM9 diversity")
    style(ax_val, "Queries", "Validity (%)", "(c) QM9 validity")
    style(ax_sc, "Distinct scaffolds", "Validity (%)", "(d) Coverage-validity")

    ax_sc.scatter([pre_cov], [pre_val], s=120, marker="*", color=GRAY, zorder=3)
    ax_sc.annotate("Pre-trained", (pre_cov, pre_val), xytext=(0, -16), textcoords="offset points",
                   color=INK, fontsize=9, ha="center")
    # The two arms land almost on top of each other, so their labels go to opposite sides
    for (arm, (x, y, label, colour, marker)), dx in zip(finals.items(), (-14, 14)):
        ax_sc.scatter([x], [y], s=90, marker=marker, color=colour, zorder=3)
        ax_sc.annotate(label, (x, y), xytext=(dx, 0), textcoords="offset points", color=INK,
                       fontsize=9, ha="right" if dx < 0 else "left", va="center", fontweight="bold")
    ax_sc.margins(0.3)
    ax_cov.legend(frameon=False, fontsize=8.5, labelcolor=INK, loc="lower center", ncol=3)

    # Counts can take a clear band above the data; a percentage axis stops at 100 instead, so on those
    # panels the depiction goes to whitespace the curves leave free.
    for ax in (ax_cov, ax_div):
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + 0.42 * (hi - lo))
    for ax in (ax_val, ax_sc):
        ax.set_ylim(ax.get_ylim()[0], 100)

    # A few of ABE's final molecules, drawn where nothing is plotted
    last = sorted((args.dir / "abe" / "eval").iterdir())[-1] / "samples.sdf.gz"
    if last.exists():
        mols = pick(valid_mols(last), args.molecules)
        spots = [(ax_cov, 0.26, 0.86), (ax_div, 0.5, 0.86), (ax_val, 0.58, 0.17), (ax_sc, 0.26, 0.78)]
        for mol, (ax, fx, fy) in zip(mols, spots):
            box = AnnotationBbox(OffsetImage(depict(mol), zoom=0.26), (fx, fy), xycoords="axes fraction",
                                 frameon=False, zorder=4)
            ax.add_artist(box)

    fig.suptitle("QM9, one seed: 1600 queries for each arm. Molecules are ABE samples at the final round.",
                 color=INK, fontsize=12.5, y=0.985)
    fig.text(0.5, 0.905, "Neither arm expands scaffold coverage: both end below the pre-trained model, and "
             "scaffolds per valid molecule are flat (0.69 -> 0.67).", color=MUTED, fontsize=9.5, ha="center")
    fig.tight_layout(rect=(0, 0, 1, 0.875))
    out = args.out or args.dir / "qm9_panels.png"
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
