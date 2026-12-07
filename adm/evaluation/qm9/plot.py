"""Figure of the QM9 comparison: model validity, diversity (Vendi) and verified molecules against queries.

Both arms spend the same query budget (ABE 100 rounds x 16, ActFlow 25 x 64), so the x axis is comparable.

    pixi run python -m adm.evaluation.qm9.plot --dir experiments/qm9_v8
"""

from pathlib import Path
import argparse
import re

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

# Reference palette, light mode: the two contenders take categorical slots 1-2
BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"

ARMS = {"abe": ("ABE", BLUE, "-", "o", 16), "actflow": ("ActFlow, DPS 100", ORANGE, "--", "^", 64)}


def rounds(log: Path) -> list[dict]:
    """Parse one `(iter=...) key: value, ...` line per round into a dict, keeping the round index."""
    out = []
    for line in log.read_text().splitlines():
        m = re.search(r"\(iter=(\d+)\) (.*)", line)
        if m is None:
            continue
        d = {k: float(v) for k, v in re.findall(r"([a-z_]+): ([\d.e+-]+)", m.group(2))}
        d["iter"] = int(m.group(1))
        out.append(d)
    return out


def verified(rs: list[dict], arm: str, per_round: int) -> list[float]:
    """Valid molecules banked so far. ABE logs it as `positives`; ActFlow only logs the batch's rate."""
    if arm == "abe":
        return [r["positives"] for r in rs]
    total, out = 0.0, []
    for r in rs:
        total += r["biased_valid"] * per_round
        out.append(total)
    return out


def smooth(ys: list[float], window: int) -> list[float]:
    """Centred rolling mean, so the trend is readable through the eval noise (+/-3 points on 128 samples)."""
    out = []
    for i in range(len(ys)):
        lo, hi = max(0, i - window // 2), min(len(ys), i + window // 2 + 1)
        out.append(sum(ys[lo:hi]) / (hi - lo))
    return out


def style(ax, xlabel: str, ylabel: str, title: str) -> None:
    ax.set_facecolor(SURFACE)
    ax.set_title(title, color=INK, fontsize=11, pad=10)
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
    args = p.parse_args()

    data = {arm: rounds(args.dir / arm / "log.txt") for arm in ARMS if (args.dir / arm / "log.txt").exists()}
    if not data:
        raise SystemExit(f"no log.txt under {args.dir}")

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.1), facecolor=SURFACE)
    panels = [
        ("model_valid", 100.0, "Validity (%)"),
        ("vendi", 1.0, "Vendi score"),
        (None, 1.0, "Valid molecules banked"),
    ]

    for ax, (key, scale, ylabel) in zip(axes, panels):
        for arm, (label, colour, ls, marker, per_round) in ARMS.items():
            rs = data.get(arm)
            if rs is None:
                continue
            if key is None:
                xs = [per_round * (r["iter"] + 1) for r in rs]
                ys = verified(rs, arm, per_round)
            else:
                ev = [r for r in rs if key in r]
                xs = [per_round * (r["iter"] + 1) for r in ev]
                ys = [r[key] * scale for r in ev]
            if key is None:
                ax.plot(xs, ys, color=colour, ls=ls, lw=2, marker=marker, ms=4, mew=0, label=label, alpha=0.9)
                tip = ys[-1]
            else:
                # Per-round validity swings +/-3 points on 128 eval samples, so the raw series recedes
                ax.plot(xs, ys, color=colour, ls="-", lw=1, alpha=0.25)
                trend = smooth(ys, 7)
                ax.plot(xs, trend, color=colour, ls=ls, lw=2.2, label=label)
                tip = trend[-1]
            # Name the final value beside the line, instead of labelling every point
            ax.annotate(
                f"{tip:.0f}", (xs[-1], tip), xytext=(6, 0), textcoords="offset points",
                color=colour, fontsize=9, va="center", fontweight="bold",
            )
        style(ax, "Queries", ylabel, ylabel)

    axes[0].legend(frameon=False, fontsize=9, labelcolor=INK, loc="lower right")
    fig.suptitle("QM9: ABE against ActFlow at an equal query budget", color=INK, fontsize=13, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = args.out or args.dir / "qm9_compare.png"
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
