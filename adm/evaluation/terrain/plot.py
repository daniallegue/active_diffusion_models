"""Figures of the terrain comparison: samples of each method on the terrain, coverage and validity against
queries, and the final coverage-validity trade-off, one figure per terrain.

Coverage is the share of the valid footprint's grid cells (side --cell) that hold at least one valid model
sample; validity is the share of model samples that are valid.

    pixi run python -m adm.evaluation.terrain.plot --dir experiments/terrain_v8_cmp
"""

from pathlib import Path
import argparse
import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

from ...setups.terrain import TERRAINS, Terrain  # noqa: E402

# Reference palette, light mode: the two contenders take categorical slots 1-2, the baselines recede to grays
BLUE, ORANGE = "#257de0", "#f47230"
GRAY_DARK, GRAY_LIGHT = "#4d4d4d", "#9c9c9c"
VALID, INVALID = "#0aac23", "#dc3c3d"  # status good / critical
INK, MUTED, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"

# arm: (label, colour, line style, marker)
ARMS = {
    "rec-nf": ("Rec-NF", GRAY_LIGHT, ":", "v"),
    "rec-f": ("Rec-F", GRAY_DARK, "--", "D"),
    "actflow@dps10": ("ActFlow, DPS 10", ORANGE, ":", "^"),
    "actflow@dps30": ("ActFlow, DPS 30", ORANGE, "--", "s"),
    "actflow@dps100": ("ActFlow, DPS 100", ORANGE, "-", "P"),
    "abe+surf@levy": ("ABE, Lévy Γ", BLUE, "-", "o"),
}
ACTFLOW = [a for a in ARMS if a.startswith("actflow")]
TITLES = {"flat": "Flat", "bimodal": "Bimodal island", "mountain_wide": "Wide mountain"}


def build_terrain(variant: str, centre: float = 2.0, radius: float = 1.0, gap: float = 0.1, width: float = 0.1) -> Terrain:
    """Rebuilds a terrain as TerrainIslandsProblemSetup does with its default arguments.

    :param variant: Terrain name.
    :param centre: Island centre of unbridged variants.
    :param radius: Island radius.
    :param gap: Bridge length of bridged variants.
    :param width: Bridge width of bridged variants.
    :return: The terrain.
    """
    spec = TERRAINS[variant]
    bridge = 0.0
    if spec.bridged:
        bridge, centre = width, radius + gap / 2
    return Terrain(spec.amp, spec.sigma, spec.terraced, centre=centre, radius=radius, bridge=bridge)


class Scorer:
    """Validity and footprint coverage of samples on one terrain."""

    def __init__(self, terrain: Terrain, cell: float, tol: float = 0.1):
        """Lays the grid over the footprint.

        :param terrain: Terrain.
        :param cell: Grid cell side.
        :param tol: Surface tolerance of validity.
        """
        self.t, self.cell, self.tol = terrain, cell, tol
        self.x0, self.y0 = -terrain.c - terrain.R, -terrain.R
        nx = int(np.ceil(2 * (terrain.c + terrain.R) / cell))
        ny = int(np.ceil(2 * terrain.R / cell))
        gx, gy = np.meshgrid(self.x0 + (np.arange(nx) + 0.5) * cell, self.y0 + (np.arange(ny) + 0.5) * cell, indexing="ij")
        centres = torch.tensor(np.stack([gx.ravel(), gy.ravel()], 1), dtype=torch.float32)
        self.nx, self.ny = nx, ny
        self.footprint = self._footprint(centres).numpy()
        self.target = terrain.on_disc(centres, terrain.c).numpy()

    def _footprint(self, xy: torch.Tensor) -> torch.Tensor:
        """:return: Whether (x, y) lies on either disc or the bridge."""
        return self.t.on_disc(xy, -self.t.c) | self.t.on_disc(xy, self.t.c) | self.t.on_bridge(xy)

    def valid(self, p: torch.Tensor) -> torch.Tensor:
        """:return: Validity of samples p of shape (n, 3)."""
        gap = p[:, 2] - self.t.height(p[:, 0], p[:, 1])
        return self._footprint(p) & (gap.abs() <= self.tol)

    def score(self, p: torch.Tensor) -> dict[str, float]:
        """Scores samples.

        :param p: Samples of shape (n, 3).
        :return: Validity, coverage of the footprint, and coverage of the target disc.
        """
        v = self.valid(p)
        q = p[v].numpy()
        ix = np.floor((q[:, 0] - self.x0) / self.cell).astype(int)
        iy = np.floor((q[:, 1] - self.y0) / self.cell).astype(int)
        ok = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
        hit = np.zeros(self.nx * self.ny, dtype=bool)
        hit[ix[ok] * self.ny + iy[ok]] = True
        on_target = self.t.on_disc(p, self.t.c)
        return {
            "validity": 100 * v.float().mean().item(),
            "target_mass": 100 * (v & on_target).float().mean().item(),
            "coverage": 100 * (hit & self.footprint).sum() / self.footprint.sum(),
            "target_coverage": 100 * (hit & self.target).sum() / self.target.sum(),
        }


def load_cell(dir: Path, terrain: str, arm: str, seed: int) -> dict | None:
    """Loads one cell's result, snapshots and final samples.

    :param dir: Sweep directory.
    :param terrain: Terrain name.
    :param arm: Arm name.
    :param seed: Seed.
    :return: Result with "snapshots" as (queries, samples) pairs incl. the final one, or None if unfinished.
    """
    name = f"{terrain}_{arm}_seed{seed}"
    path = dir / "results" / f"{name}.json"
    if not path.exists():
        return None

    r = json.loads(path.read_text())
    snaps = []
    for d in sorted((dir / "runs" / name / "eval").glob("[0-9]*")):
        snaps.append((int(d.name) * r["per_round"], torch.load(d / "samples.pt")))
    snaps.append((r["budget"], torch.load(dir / "results" / f"{name}_final.pt")))
    r["snapshots"] = snaps
    return r


def style_axis(ax: plt.Axes):
    """Recessive grid and axes."""
    ax.set_facecolor(SURFACE)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)


def draw_samples(ax: plt.Axes, terrain: Terrain, scorer: Scorer, p: torch.Tensor, title: str, max_points: int):
    """Draws samples over the terrain's height contours, valid in green and invalid in red.

    :param ax: Axes.
    :param terrain: Terrain.
    :param scorer: Scorer of the terrain.
    :param p: Samples of shape (n, 3).
    :param title: Panel title.
    :param max_points: Samples drawn at most.
    """
    xl, yl = terrain.c + terrain.R + 0.4, terrain.R + 0.4
    gx, gy = torch.meshgrid(torch.linspace(-xl, xl, 300), torch.linspace(-yl, yl, 160), indexing="ij")
    h = terrain.height(gx, gy)
    ax.contourf(gx, gy, h, levels=12, cmap="Greys", alpha=0.3, vmin=h.min().item(), vmax=h.max().item() * 1.6)
    ax.contour(gx, gy, h, levels=8, colors=AXIS, linewidths=0.35, alpha=0.8)
    for cx in (-terrain.c, terrain.c):
        ax.add_patch(Circle((cx, 0), terrain.R, fill=False, ec=MUTED, lw=0.8))
    if terrain.bridge > 0:
        ax.add_patch(Rectangle((-terrain.c, -terrain.bridge / 2), 2 * terrain.c, terrain.bridge, fill=False, ec=MUTED, lw=0.8))

    if len(p) > max_points:
        p = p[torch.randperm(len(p), generator=torch.Generator().manual_seed(0))[:max_points]]
    v = scorer.valid(p).numpy()
    q = p.numpy()
    ax.scatter(q[~v, 0], q[~v, 1], s=3, c=INVALID, lw=0, alpha=0.7, rasterized=True)
    ax.scatter(q[v, 0], q[v, 1], s=3, c=VALID, lw=0, alpha=0.7, rasterized=True)
    ax.set_xlim(-xl, xl)
    ax.set_ylim(-yl, yl)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(AXIS)
    ax.set_title(title, fontsize=9, color=INK)


def label_points(ax: plt.Axes, points: list[tuple[str, float, float]], gap: float = 11.0, height_pt: float = 250.0):
    """Labels points directly; a crowded group gets one label column, in the points' vertical order, with leaders.

    :param ax: Axes, with final limits.
    :param points: (label, x, y) in data coordinates.
    :param gap: Vertical spacing of stacked labels, in points.
    :param height_pt: Approximate axes height in points, to convert the spacing to axes fractions.
    """
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    frac = [(label, (x - x0) / (x1 - x0), (y - y0) / (y1 - y0), x, y) for label, x, y in points]
    step = gap / height_pt

    # Groups of points whose labels would collide, by single linkage
    groups: list[list[int]] = []
    for i, (_, fx, fy, _, _) in enumerate(frac):
        near = [g for g in groups if any(abs(fx - frac[j][1]) < 0.2 and abs(fy - frac[j][2]) < 5 * step for j in g)]
        merged = [i] + [j for g in near for j in g]
        groups = [g for g in groups if g not in near] + [merged]

    for g in groups:
        if len(g) == 1:
            label, _, _, x, y = frac[g[0]]
            ax.annotate(label, (x, y), xytext=(7, 0), textcoords="offset points", fontsize=7.5, color=INK, va="center")
            continue

        col = max(frac[j][1] for j in g) + 0.06
        ly = None
        for j in sorted(g, key=lambda j: -frac[j][2]):
            label, _, fy, x, y = frac[j]
            ly = fy + step * (len(g) - 1) / 2 if ly is None else min(fy, ly - step)
            ax.annotate(label, (x, y), xytext=(col, ly), textcoords="axes fraction", fontsize=7.5, color=INK,
                        va="center", arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6, shrinkA=1, shrinkB=4))


def curves(cells: list[dict], scorer: Scorer) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Scores every snapshot of an arm's seeds on their shared query grid.

    :param cells: Results of one arm, one per seed.
    :param scorer: Scorer of the terrain.
    :return: Query counts, and per metric an array of shape (seeds, snapshots).
    """
    grids = [[q for q, _ in c["snapshots"]] for c in cells]
    n = min(len(g) for g in grids)
    queries = np.array(grids[0][:n])
    out: dict[str, list] = {}
    for c in cells:
        for k in ("validity", "coverage", "target_coverage", "target_mass"):
            out.setdefault(k, []).append([scorer.score(p)[k] for _, p in c["snapshots"][:n]])
    return queries, {k: np.array(v) for k, v in out.items()}


def plot_terrain(dir: Path, variant: str, seeds: list[int], cell: float, out: Path) -> list[dict]:
    """Writes the figure of one terrain.

    :param dir: Sweep directory.
    :param variant: Terrain name.
    :param seeds: Seeds.
    :param cell: Coverage grid cell side.
    :param out: Output directory.
    :return: Summary rows, one per arm and the pretrained model.
    """
    terrain = build_terrain(variant)
    scorer = Scorer(terrain, cell)
    data = {}
    for arm in ARMS:
        cells = [c for s in seeds if (c := load_cell(dir, variant, arm, s)) is not None]
        if cells:
            data[arm] = (cells, *curves(cells, scorer))
    if not data:
        print(f"no results for {variant}")
        return []

    # The pretrained model is every arm's snapshot at 0 queries; Rec-F's seeds stand for it
    ref_arm = "rec-f" if "rec-f" in data else next(iter(data))
    pre = {k: v[:, 0] for k, v in data[ref_arm][2].items()}
    rows = [{"terrain": variant, "arm": "pretrained", "seeds": len(pre["coverage"]),
             **{f"{k}_mean": float(v.mean()) for k, v in pre.items()},
             **{f"{k}_std": float(v.std()) for k, v in pre.items()}}]
    for arm, (cells, _, m) in data.items():
        rows.append({"terrain": variant, "arm": arm, "seeds": len(cells),
                     "solved": sum(c["solved"] for c in cells),
                     **{f"{k}_mean": float(v[:, -1].mean()) for k, v in m.items()},
                     **{f"{k}_std": float(v[:, -1].std()) for k, v in m.items()}})

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9})
    fig = plt.figure(figsize=(15, 6.6), facecolor=SURFACE, constrained_layout=True)
    top, bottom = fig.subfigures(2, 1, height_ratios=[0.42, 1.0])
    sample_axes = top.subplots(1, 5)
    ax_cov, ax_val, ax_sc = bottom.subplots(1, 3)

    # (a)-(e): seed-0 samples of the pretrained model, the baselines, the best ActFlow and ABE
    best_af = max((a for a in ACTFLOW if a in data), key=lambda a: data[a][2]["coverage"][:, -1].mean(), default=None)
    seed0 = lambda arm: next((c for c in data[arm][0] if c["seed"] == seeds[0]), data[arm][0][0])  # noqa: E731
    panels = [("Pre-trained", seed0(ref_arm)["snapshots"][0][1])]
    panels += [(ARMS[a][0], seed0(a)["snapshots"][-1][1]) for a in ("rec-nf", "rec-f", best_af, "abe+surf@levy") if a in data]
    for i, (ax, (label, p)) in enumerate(zip(sample_axes, panels)):
        draw_samples(ax, terrain, scorer, p, f"({chr(97 + i)}) {label}", 1500)
    for ax in sample_axes[len(panels):]:
        ax.set_visible(False)

    # Validity shares one range across panels, never zoomed in so far that a few points look like a collapse
    lows = [pre["validity"].min()] + [m["validity"].min() for _, _, m in data.values()]
    val_lim = (min(70.0, 10 * np.floor((min(lows) - 5) / 10)), 100.5)

    # Coverage and validity against queries, mean and +-1 std over seeds
    for ax, key, ylabel in ((ax_cov, "coverage", "Coverage (%)"), (ax_val, "validity", "Validity (%)")):
        style_axis(ax)
        ax.axhline(pre[key].mean(), color=MUTED, lw=1.2, ls=(0, (4, 3)), zorder=1, label="Pre-trained")
        for arm, (cells, q, m) in data.items():
            label, color, ls, marker = ARMS[arm]
            mu, sd = m[key].mean(0), m[key].std(0)
            ax.fill_between(q, mu - sd, mu + sd, color=color, alpha=0.12, lw=0)
            ax.plot(q, mu, color=color, ls=ls, lw=2, marker=marker, ms=5, mec=SURFACE, mew=1, label=label, zorder=3)
        ax.set_xlabel("Queries")
        ax.set_ylabel(ylabel)
        ax.set_xlim(left=0)
    ax_cov.set_ylim(0, 100)
    ax_val.set_ylim(*val_lim)

    # Final coverage against validity, mean and +-1 std over seeds, labelled directly
    style_axis(ax_sc)
    ax_sc.errorbar(pre["coverage"].mean(), pre["validity"].mean(), xerr=pre["coverage"].std(), yerr=pre["validity"].std(),
                   fmt="*", ms=11, color=MUTED, mec=SURFACE, ecolor=MUTED, elinewidth=1, capsize=2, zorder=3)
    points = [("Pre-trained", pre["coverage"].mean(), pre["validity"].mean())]
    for arm, (cells, q, m) in data.items():
        label, color, _, marker = ARMS[arm]
        x, y = m["coverage"][:, -1], m["validity"][:, -1]
        ax_sc.errorbar(x.mean(), y.mean(), xerr=x.std(), yerr=y.std(), fmt=marker, ms=8, color=color, mec=SURFACE,
                       mew=1, ecolor=color, elinewidth=1, capsize=2, zorder=3)
        points.append((label, x.mean(), y.mean()))
    # Every arm starts from the pre-trained coverage, so the axis starts just below the lowest point, not at 0
    cov_low = min(p[1] for p in points)
    ax_sc.set_xlim(min(40.0, 10 * np.floor((cov_low - 5) / 10)), 100)
    ax_sc.set_ylim(*val_lim)
    label_points(ax_sc, points)
    ax_sc.set_xlabel("Coverage (%)")
    ax_sc.set_ylabel("Validity (%)")

    handles, labels = ax_cov.get_legend_handles_labels()
    handles += [Line2D([], [], ls="", marker="o", ms=5, color=VALID), Line2D([], [], ls="", marker="o", ms=5, color=INVALID)]
    labels += ["valid sample", "invalid sample"]
    bottom.legend(handles, labels, loc="outside upper center", ncol=len(labels), frameon=False, fontsize=8, labelcolor=INK)
    for ax, t in zip((ax_cov, ax_val, ax_sc), ("(f) Coverage", "(g) Validity", "(h) Coverage–validity at the end")):
        ax.set_title(t, fontsize=9, color=INK)

    n = len(seeds)
    fig.suptitle(f"{TITLES.get(variant, variant)}: {n} seeds, equal query budget, surface (projected) dispersal for ABE",
                 fontsize=10, color=INK)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"terrain_{variant}.png"
    fig.savefig(path, dpi=170, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")
    return rows


# ABE ablations: the old 100-step base recedes to gray, the default (300 fit steps) keeps ABE's blue, and each other
# ablation takes the next categorical slot
ABLATIONS = {
    "abe+surf+fit100@levy": ("100 fit steps", GRAY_DARK, "--", "o"),
    "abe+surf@levy": ("default (300 fit steps)", BLUE, "-", "s"),
    "abe+surf+sep3+fit100@levy": ("R_sep 0.3, 100 fit steps", ORANGE, "-", "^"),
    "abe+surf+sep3@levy": ("R_sep 0.3", "#00b894", "-", "D"),
    "abe+surf+sep5@levy": ("R_sep 0.5", "#f2a600", "-", "P"),
}


# Surrogate with learned lengthscales against the fixed one
SURROGATES = {
    "abe+surf@levy": ("fixed lengthscale 0.1", BLUE, "-", "s"),
    "abe+surf+gpfit@levy": ("learned lengthscales + noise", ORANGE, "-", "o"),
}


def plot_ablation(dir: Path, terrains: list[str], seeds: list[int], cell: float, out: Path,
                  arms: dict = ABLATIONS, name: str = "ablation_target_mass",
                  fig_title: str = "ABE ablations for mass on the target island") -> list[dict]:
    """Writes an arm-comparison figure: per terrain, target mass and validity against queries and at the end.

    :param dir: Sweep directory.
    :param terrains: Terrain names, one row each.
    :param seeds: Seeds.
    :param cell: Coverage grid cell side.
    :param out: Output directory.
    :param arms: Arm -> (label, colour, line style, marker).
    :param name: File name, without extension.
    :param fig_title: Figure title.
    :return: Summary rows.
    """
    ABLATIONS = arms  # noqa: N806
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9})
    fig, axes = plt.subplots(len(terrains), 4, figsize=(16, 3.3 * len(terrains)), facecolor=SURFACE,
                             constrained_layout=True, gridspec_kw={"width_ratios": [1.3, 1.3, 1, 1]})
    axes = np.atleast_2d(axes)
    rows = []
    for r, variant in enumerate(terrains):
        scorer = Scorer(build_terrain(variant), cell)
        data = {}
        for arm in ABLATIONS:
            cells = [c for s in seeds if (c := load_cell(dir, variant, arm, s)) is not None]
            if cells:
                data[arm] = (cells, *curves(cells, scorer))

        ax_m, ax_v, ax_fm, ax_fv = axes[r]
        for ax, key, ylabel in ((ax_m, "target_mass", "Mass on target island (%)"), (ax_v, "validity", "Validity (%)")):
            style_axis(ax)
            for arm, (cells, q, m) in data.items():
                label, color, ls, marker = ABLATIONS[arm]
                mu, sd = m[key].mean(0), m[key].std(0)
                ax.fill_between(q, mu - sd, mu + sd, color=color, alpha=0.12, lw=0)
                ax.plot(q, mu, color=color, ls=ls, lw=2, marker=marker, ms=4.5, mec=SURFACE, mew=1, label=label)
            ax.set_xlabel("Queries")
            ax.set_ylabel(ylabel)
            ax.set_xlim(left=0)
        lows = [m["validity"].min() for _, _, m in data.values()]
        val_lim = (min(70.0, 10 * np.floor((min(lows) - 5) / 10)), 100.5)
        ax_m.set_ylim(bottom=0)
        ax_v.set_ylim(*val_lim)
        ax_m.set_title(f"{TITLES.get(variant, variant)}: mass on target island", fontsize=9, color=INK, loc="left")
        ax_v.set_title("Validity", fontsize=9, color=INK, loc="left")

        # Final values per arm, mean and +-1 std over seeds; arm names on the axis carry identity
        names = [a for a in ABLATIONS if a in data]
        ys = np.arange(len(names))[::-1]
        for ax, key, title in ((ax_fm, "target_mass", "Final mass on target (%)"), (ax_fv, "validity", "Final validity (%)")):
            style_axis(ax)
            ax.grid(axis="y", visible=False)
            for y, arm in zip(ys, names):
                vals = data[arm][2][key][:, -1]
                _, color, _, marker = ABLATIONS[arm]
                ax.errorbar(vals.mean(), y, xerr=vals.std(), fmt=marker, ms=7, color=color, mec=SURFACE, mew=1,
                            ecolor=color, elinewidth=1.2, capsize=2)
                ax.annotate(f"{vals.mean():.1f}", (vals.mean(), y), xytext=(0, 7), textcoords="offset points",
                            ha="center", fontsize=7.5, color=INK)
            ax.set_yticks(ys)
            ax.set_yticklabels([ABLATIONS[a][0] for a in names] if ax is ax_fm else [])
            ax.set_ylim(-0.7, len(names) - 0.3)
            ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax_fm.set_xlim(left=0)
        ax_fv.set_xlim(*val_lim)

        for arm in names:
            m = data[arm][2]
            rows.append({"terrain": variant, "arm": arm, "seeds": len(data[arm][0]),
                         **{f"{k}_mean": float(v[:, -1].mean()) for k, v in m.items()},
                         **{f"{k}_std": float(v[:, -1].std()) for k, v in m.items()}})

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=len(labels), frameon=False, fontsize=8, labelcolor=INK)
    fig.suptitle(f"{fig_title}: {len(seeds)} seeds, 1,600 queries", fontsize=10, color=INK)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}.png"
    fig.savefig(path, dpi=170, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")
    return rows


# Adaptive reference against the Levy law it starts from and is floored by
ADAPTIVE = {
    "abe+surf@levy": ("Lévy Γ", BLUE, "-", "s"),
    "abe+surf@adaptive": ("adaptive, new groups", ORANGE, "-", "o"),
    "abe+surf@adaptive_dist": ("adaptive, distance", "#00b894", "-", "D"),
}
HEATMAPS = [a for a in ADAPTIVE if "@adaptive" in a]


def plot_adaptive(dir: Path, terrains: list[str], seeds: list[int], cell: float, out: Path) -> list[dict]:
    """Writes the adaptive-reference figure: per terrain, the learned step-size law over rounds, then target mass and
    validity against queries for the adaptive and Levy references.

    :param dir: Sweep directory.
    :param terrains: Terrain names, one row each.
    :param seeds: Seeds.
    :param cell: Coverage grid cell side.
    :param out: Output directory.
    :return: Summary rows.
    """
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9})
    heat = [a for a in HEATMAPS if any((dir / "results" / f"{t}_{a}_seed{s}.json").exists() for t in terrains for s in seeds)]
    fig, axes = plt.subplots(len(terrains), len(heat) + 2, figsize=(5 * (len(heat) + 2), 3.4 * len(terrains) + 0.6),
                             facecolor=SURFACE, constrained_layout=True,
                             gridspec_kw={"width_ratios": [1.2] * len(heat) + [1, 1]})
    axes = np.atleast_2d(axes)
    rows = []
    mesh = None
    for r, variant in enumerate(terrains):
        terrain = build_terrain(variant)
        scorer = Scorer(terrain, cell)
        data = {}
        for arm in ADAPTIVE:
            cells = [c for s in seeds if (c := load_cell(dir, variant, arm, s)) is not None]
            if cells:
                data[arm] = (cells, *curves(cells, scorer))

        *ax_ws, ax_m, ax_v = axes[r]
        title = TITLES.get(variant, variant)
        for ax_w, arm in zip(ax_ws, heat):
            ax_w.set_title(f"{title}: step-size law, {ADAPTIVE[arm][0]}", fontsize=9, color=INK, loc="left")
            if arm not in data:
                ax_w.axis("off")
                continue

            cells = data[arm][0]
            grid = np.array(cells[0]["adapt_grid"])
            n = min(len(c["adapt_weights"]) for c in cells)
            w = np.mean([np.array(c["adapt_weights"][:n]) for c in cells], axis=0)  # rounds x steps
            w = np.vstack([np.array(cells[0]["adapt_prior"])[None], w])  # round 0 is the Levy start
            per_round = cells[0]["per_round"]
            # Cell edges halfway between grid steps in log
            lg = np.log(grid)
            edges = np.exp(np.concatenate([[lg[0] - (lg[1] - lg[0]) / 2], (lg[1:] + lg[:-1]) / 2,
                                           [lg[-1] + (lg[-1] - lg[-2]) / 2]]))
            x = np.arange(n + 2) * per_round
            mesh = ax_w.pcolormesh(x, edges, w.T, cmap="Blues", vmin=0, vmax=0.3, shading="flat")
            ax_w.plot(x[:-1] + per_round / 2, np.exp((w * lg).sum(1)), color=INK, lw=1.6)
            gap = 2 * (terrain.c - terrain.R)
            ax_w.axhline(gap, color=ORANGE, ls="--", lw=1.2)
            ax_w.annotate(f"gap between islands ({gap:g})", (x[-1], gap), xytext=(-4, 4), textcoords="offset points",
                          ha="right", va="bottom", fontsize=7.5, color=INK)
            ax_w.set_yscale("log")
            ax_w.set_xlim(0, x[-1])
            ax_w.set_ylim(edges[0], edges[-1])
            ax_w.set_xlabel("Queries")
            ax_w.set_ylabel("Step size")
            for side in ("top", "right"):
                ax_w.spines[side].set_visible(False)

        for ax, key, ylabel in ((ax_m, "target_mass", "Mass on target island (%)"), (ax_v, "validity", "Validity (%)")):
            style_axis(ax)
            for arm, (cells, q, m) in data.items():
                label, color, ls, marker = ADAPTIVE[arm]
                mu, sd = m[key].mean(0), m[key].std(0)
                ax.fill_between(q, mu - sd, mu + sd, color=color, alpha=0.12, lw=0)
                ax.plot(q, mu, color=color, ls=ls, lw=2, marker=marker, ms=4.5, mec=SURFACE, mew=1, label=label)
            ax.set_xlabel("Queries")
            ax.set_ylabel(ylabel)
            ax.set_xlim(left=0)
        ax_m.set_ylim(bottom=0)
        lows = [m["validity"].min() for _, _, m in data.values()] or [70.0]
        ax_v.set_ylim(min(70.0, 10 * np.floor((min(lows) - 5) / 10)), 100.5)
        ax_m.set_title("Mass on target island", fontsize=9, color=INK, loc="left")
        ax_v.set_title("Validity", fontsize=9, color=INK, loc="left")

        for arm, (cells, _, m) in data.items():
            rows.append({"terrain": variant, "arm": arm, "seeds": len(cells),
                         **{f"{k}_mean": float(v[:, -1].mean()) for k, v in m.items()},
                         **{f"{k}_std": float(v[:, -1].std()) for k, v in m.items()}})

    if mesh is not None:
        fig.colorbar(mesh, ax=axes[:, 0].tolist(), location="left", shrink=0.6, label="Weight of step size")
    handles, labels = axes[0, -2].get_legend_handles_labels()
    handles += [Line2D([], [], color=INK, lw=1.6)]
    labels += ["geometric mean step (left)"]
    fig.legend(handles, labels, loc="outside lower center", ncol=len(labels), frameon=False, fontsize=8, labelcolor=INK)
    fig.suptitle(f"Adaptive step size vs the Lévy reference: {len(seeds)} seeds, 1,600 queries", fontsize=10, color=INK)
    out.mkdir(parents=True, exist_ok=True)
    path = out / ("adaptive_step.png" if len(terrains) > 1 else f"adaptive_step_{terrains[0]}.png")
    fig.savefig(path, dpi=170, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")
    return rows


def main():
    """Writes one figure per terrain and a summary table, or with --ablation / --adaptive that figure instead."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dir", type=Path, required=True)
    parser.add_argument("--terrains", nargs="+", default=["flat", "bimodal", "mountain_wide"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--cell", type=float, default=0.1, help="Side of the coverage grid cells")
    parser.add_argument("--out", type=Path, default=None, help="Defaults to <dir>/figures")
    parser.add_argument("--ablation", action="store_true", help="Plot the ABE ablations instead")
    parser.add_argument("--adaptive", action="store_true", help="Plot the adaptive reference against Levy instead")
    parser.add_argument("--surrogate", action="store_true", help="Plot learned against fixed GP lengthscales instead")
    args = parser.parse_args()

    out = args.out or args.dir / "figures"
    if args.ablation or args.adaptive or args.surrogate:
        if args.adaptive:
            plot, name = plot_adaptive, "adaptive"
        elif args.surrogate:
            name = "surrogate"
            plot = lambda *a: plot_ablation(*a, arms=SURROGATES, name="surrogate_lengthscale",  # noqa: E731
                                            fig_title="ABE with a learned-lengthscale surrogate")
        else:
            plot, name = plot_ablation, "ablation"
        rows = plot(args.dir, args.terrains, args.seeds, args.cell, out)
        (out / f"{name}_summary.json").write_text(json.dumps(rows, indent=2))
        print(f"\n{'terrain':<14} {'arm':<24} {'seeds':>5} {'target mass':>14} {'target cov':>14} {'validity':>14}")
        for r in rows:
            f = lambda k: f"{r[f'{k}_mean']:6.1f} ± {r[f'{k}_std']:4.1f}"  # noqa: E731
            print(f"{r['terrain']:<14} {r['arm']:<24} {r['seeds']:>5} {f('target_mass'):>14} "
                  f"{f('target_coverage'):>14} {f('validity'):>14}")
        return

    rows = [r for t in args.terrains for r in plot_terrain(args.dir, t, args.seeds, args.cell, out)]
    (out / "summary.json").write_text(json.dumps(rows, indent=2))
    print(f"\n{'terrain':<14} {'arm':<16} {'seeds':>5} {'solved':>6} {'coverage':>14} {'target cov':>14} {'validity':>14}")
    for r in rows:
        f = lambda k: f"{r[f'{k}_mean']:6.1f} ± {r[f'{k}_std']:4.1f}"  # noqa: E731
        print(f"{r['terrain']:<14} {r['arm']:<16} {r['seeds']:>5} {r.get('solved', '-'):>6} "
              f"{f('coverage'):>14} {f('target_coverage'):>14} {f('validity'):>14}")


if __name__ == "__main__":
    main()
