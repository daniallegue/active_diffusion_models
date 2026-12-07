from typing import Any
import argparse
import json
import time
from pathlib import Path

import torch
from diffusiongym import DummyReward

from ..abe import ABELoop, ABEConfig, add_abe_args
from ..explore import build_loop, add_global_args
from ..setups import domains
from ..setups.corridor import CorridorProblemSetup
from ..uncertainty import uncertainty_estimators


# Dispersal kernels Gamma, spelt out in full so a cell never inherits the reference from the command line
REFERENCES: dict[str, dict[str, Any]] = {
    "gaussian": {"abe_reference": "gaussian"},
    "student": {"abe_reference": "student", "abe_reference_df": 2.0},
    "levy": {"abe_reference": "levy", "abe_reference_alpha": 1.0},
    "poisson": {"abe_reference": "poisson"},
    # Step size learned from which step sizes open new groups, started at and floored by the Levy law above
    "adaptive": {"abe_reference": "adaptive", "abe_reference_alpha": 1.0},
    # The same, but a new group is worth its distance to the nearest earlier group, which favours jumps
    "adaptive_dist": {"abe_reference": "adaptive", "abe_reference_alpha": 1.0, "abe_adapt_signal": "distance"},
}

# Each arm is a set of overrides on top of the command line: ActFlow, and ABE under each Gamma
ARMS: dict[str, dict[str, Any]] = {
    "actflow": {"method": "actflow"},
    **{f"abe@{ref}": {"method": "abe", **q} for ref, q in REFERENCES.items()},
}


def domain_for(args: argparse.Namespace, family: str, length: float | None = None) -> domains.Domain:
    """Builds the domain a cell runs on, for its resolution and detour ratio.

    :param args: Sweep arguments.
    :param family: Domain family.
    :param length: Overrides --corridor_length.
    :return: The domain.
    """
    return domains.build(
        family,
        width=args.corridor_width,
        length=args.corridor_length if length is None else length,
        gap=args.corridor_gap,
        island=args.corridor_island_size,
        x0=args.corridor_x0,
        folds=args.switchback_folds,
    )


def geometry_args(family: str) -> dict[str, Any]:
    """Translates a family to CorridorProblemSetup arguments; switchback is not supported by the setup.

    :param family: Domain family.
    :return: Argument overrides.
    """
    if family == "islands":
        return {"corridor_geometry": "corridor", "corridor_width": 0.0}

    if family in ("corridor", "hook"):
        return {"corridor_geometry": family}

    raise ValueError(
        f"{family!r} exists in adm.setups.domains but CorridorProblemSetup cannot build it yet; "
        "families are limited to corridor, islands and hook until the setup is pointed at a Domain"
    )


def cell_name(family: str, arm: str, seed: int, length: float | None = None) -> str:
    """Names a cell; the length only appears when it is swept.

    :param family: Domain family.
    :param arm: Arm name.
    :param seed: Seed.
    :param length: Swept length, or None.
    :return: The name.
    """
    where = family if length is None else f"{family}_l{length:g}"
    return f"{where}_{arm}_seed{seed}"


def grid(args: argparse.Namespace) -> list[tuple[str, str, int, float | None]]:
    """Lists the sweep's cells.

    :param args: Sweep arguments.
    :return: (family, arm, seed, length) of every cell.
    """
    lengths = getattr(args, "lengths", None) or [None]
    return [(f, a, s, l) for f in args.families for l in lengths for a in args.arms for s in args.seeds]


def pretrain(args: argparse.Namespace):
    """Pre-trains the base model of every seed, so array tasks share one copy instead of each training it.

    :param args: Sweep arguments.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for seed in args.seeds:
        ckpt = args.dir / "base_models" / f"seed{seed}.pt"
        if ckpt.exists():
            print(f"skipping {ckpt.name}, already trained")
            continue

        torch.manual_seed(seed)
        CorridorProblemSetup({**vars(args), "corridor_base_ckpt": str(ckpt)}, device=device)
        print(f"wrote {ckpt}")


def run_cell(args: argparse.Namespace, family: str, arm: str, seed: int, length: float | None = None):
    """Runs one cell for the full budget and saves results/<cell>.json.

    :param args: Sweep arguments.
    :param family: Domain family.
    :param arm: Arm name in ARMS.
    :param seed: Seed.
    :param length: Swept length, or None.
    """
    name = cell_name(family, arm, seed, length)
    out = args.dir / "results" / f"{name}.json"
    if out.exists():
        print(f"skipping {out.name}, already done")
        return

    domain = domain_for(args, family, length)
    overrides = dict(ARMS[arm])
    if length is not None:
        overrides["corridor_length"] = length

    if overrides["method"] == "actflow" and args.equal_budget:
        # ActFlow spends samples_per_iter queries a round and ABE abe_query_budget
        overrides["num_iters"] = max(1, round(args.num_iters * args.abe_query_budget / args.samples_per_iter))

    cell_args = argparse.Namespace(**{
        **vars(args),
        **geometry_args(family),
        **overrides,
        "problem_setup": "corridor",
        "dir": args.dir / "runs" / name,
        "seed": seed,
        # S_0 does not depend on the family, so one pre-trained model serves every cell of a seed
        "corridor_base_ckpt": str(args.dir / "base_models" / f"seed{seed}.pt"),
        # The sweep is judged on the final model, so runs never stop at the first hit
        "stop_when_solved": False,
    })

    method = overrides["method"]
    t0 = time.perf_counter()
    if method == "abe":
        loop = build_loop(cell_args, reward=DummyReward(), mean_weight=0, loop_cls=ABELoop,
                          abe_config=ABEConfig.construct_from_args(cell_args))
    else:
        loop = build_loop(cell_args, reward=DummyReward(), mean_weight=0)

    summary = loop.explore_loop(loop.config.num_iters, loop.config.samples_per_iter)
    runtime = time.perf_counter() - t0

    with torch.no_grad():
        sample = loop.env.batch_sample(args.final_eval_samples, args.eval_batch_size).sample

    metrics = loop.problem.compute_metrics(sample, {})
    per_round = args.abe_query_budget if method == "abe" else loop.config.samples_per_iter

    result = {
        "family": family,
        "arm": arm,
        "method": method,
        "seed": seed,
        "length": cell_args.corridor_length,
        "reference": cell_args.abe_reference if method == "abe" else None,
        "detour_ratio": domain.detour_ratio,
        "wall_thickness": domain.wall_thickness(),
        "budget": loop.config.num_iters * per_round,
        "runtime": runtime,
        **summary,
        **{f"final_{k}": v for k, v in metrics.items()},
    }

    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(result, f, indent=2)

    print(json.dumps(result))


def load_results(dir: Path) -> list[dict[str, Any]]:
    """Loads all cell results.

    :param dir: Sweep directory.
    :return: One dict per cell.
    """
    return [json.loads(p.read_text()) for p in sorted((dir / "results").glob("*.json"))]


def summarise(dir: Path):
    """Prints per family and arm who solved, how fast, and how much of the model crossed.

    :param dir: Sweep directory.
    """
    rows = load_results(dir)
    if not rows:
        print("no results yet")
        return

    def med(xs: list[float]) -> float:
        """:return: Median of xs, nan if empty."""
        xs = sorted(xs)
        n = len(xs)
        return float("nan") if n == 0 else (xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2]))

    # Rows from before lengths were swept carry no length, and form one group per family
    groups = sorted({(r["family"], r.get("length")) for r in rows}, key=lambda g: (g[0], g[1] or 0))
    order = [a for a in ARMS if any(r["arm"] == a for r in rows)]

    for family, length in groups:
        sub = [r for r in rows if r["family"] == family and r.get("length") == length]
        ratio = sub[0]["detour_ratio"]
        where = family if length is None else f"{family}, length {length:g}"
        print(f"\n{where}  (detour_ratio {ratio:.2f}, wall {sub[0]['wall_thickness']:.3f})")
        width = max(10, *(len(a) for a in order))
        print(f"  {'arm':<{width}} {'solved':>7} {'queries':>9} {'clean':>7} {'shortcut':>9} "
              f"{'in A':>7} {'muCrossA':>8} {'A cross':>7}")
        for arm in order:
            cells = [r for r in sub if r["arm"] == arm]
            if not cells:
                continue

            solved = [r for r in cells if r["solved"]]
            q = med([r["samples_to_solve"] for r in solved]) if solved else float("nan")
            clean = [r["samples_to_solve_clean"] for r in cells if r.get("samples_to_solve_clean") is not None]
            print(f"  {arm:<{width}} "
                  f"{len(solved)}/{len(cells):<5} "
                  f"{q:>9.0f} "
                  f"{med(clean) if clean else float('nan'):>7.0f} "
                  f"{med([r['final_frac_shortcut'] for r in cells]):>9.4f} "
                  f"{med([r['final_frac_in_target'] for r in cells]):>7.4f} "
                  f"{med([path_metric(r, 'mu_cross_A') for r in cells]):>8.4f} "
                  f"{med([share(r, 'positives_A_cross') for r in cells]):>7.3f}")

    print("\n`shortcut` is mass the final model puts in the forbidden band between S_0 and A.")
    print("`clean` is queries to the first positive in A whose dispersal path did not cross the band.")
    print("`muCrossA` is the mean over rounds of half-bridge mass on endpoints in A reached by crossing the band;")
    print("`A cross` is the share of positives in A whose dispersal path crossed it.")


def path_metric(row: dict[str, Any], key: str) -> float:
    """Averages a per-round path diagnostic over rounds.

    :param row: Cell result.
    :param key: Diagnostic name.
    :return: The mean, or nan for cells without it.
    """
    xs = [r[key] for r in row.get("rounds", []) if key in r]
    return sum(xs) / len(xs) if xs else float("nan")


def share(row: dict[str, Any], key: str) -> float:
    """Computes a count as a share of the positives in A.

    :param row: Cell result.
    :param key: Count name.
    :return: The share, or nan without positives.
    """
    total = row.get("positives_A", 0)
    return row.get(key, float("nan")) / total if total else float("nan")


def build_parser() -> argparse.ArgumentParser:
    """Builds the sweep's parser, one subcommand per uncertainty estimator.

    :return: The parser.
    """
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="uncertainty_estimator", required=True)

    for u_name, u_cls in uncertainty_estimators.items():
        sub = subparsers.add_parser(u_name)
        add_global_args(sub)
        CorridorProblemSetup.add_args(sub)
        u_cls.add_args(sub)

        sub.add_argument("--no_uncertainty", action="store_true")
        sub.add_argument("--no_verifier", action="store_true")
        add_abe_args(sub)

        sub.add_argument("--families", type=str, nargs="+", default=["corridor", "hook"],
                         help="corridor is the control: its detour ratio is exactly 1")
        sub.add_argument("--arms", type=str, nargs="+", default=list(ARMS),
                         choices=list(ARMS))
        sub.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
        sub.add_argument("--lengths", type=float, nargs="+", default=None,
                         help="Sweep --corridor_length, which is the gap on the islands")
        sub.add_argument("--equal_budget", action="store_true",
                         help="Scale ActFlow's num_iters so it spends as many queries as ABE")
        sub.add_argument("--pretrain_only", action="store_true",
                         help="Only pre-train the base model of each seed")
        sub.add_argument("--switchback_folds", type=int, default=3,
                         help="Only read when a switchback family is requested")
        sub.add_argument("--grid_index", type=int, default=None,
                         help="Run only this cell (e.g. a SLURM array id)")
        sub.add_argument("--final_eval_samples", type=int, default=2048)
        sub.add_argument("--summary_only", action="store_true")

    return parser


def main(args: argparse.Namespace):
    """Pre-trains, runs the selected cells and prints the summary.

    :param args: Sweep arguments.
    """
    if args.pretrain_only:
        pretrain(args)
        return

    if not args.summary_only:
        cells = grid(args)
        if args.grid_index is not None:
            if args.grid_index >= len(cells):
                raise SystemExit(f"grid_index {args.grid_index} is past the last cell ({len(cells) - 1})")

            cells = [cells[args.grid_index]]

        for family, arm, seed, length in cells:
            run_cell(args, family, arm, seed, length)

    if args.grid_index is None:
        summarise(args.dir)


if __name__ == "__main__":
    main(build_parser().parse_args())
