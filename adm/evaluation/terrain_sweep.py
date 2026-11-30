from typing import Any
import argparse
import json
import time
from pathlib import Path

import torch
from diffusiongym import DummyReward

from ..abe import ABELoop, ABEConfig, add_abe_args
from ..explore import build_loop, add_global_args
from ..setups.terrain import TERRAINS, TerrainIslandsProblemSetup
from ..uncertainty import uncertainty_estimators
from .reachability_sweep import ALL_ARMS as _BASE_ARMS


def _tagged(name: str, tag: str) -> str:
    """Inserts a variant tag before an arm's reference, e.g. abe+mass@levy -> abe+mass+mix@levy.

    :param name: Arm name.
    :param tag: Variant tag.
    :return: Tagged arm name.
    """
    base, _, ref = name.partition("@")
    return f"{base}+{tag}@{ref}" if ref else f"{name}+{tag}"


# +mix: the mixture trust region as first run (fixed point targets); +mixtb: the anchor regressed onto the
# old model and backtracking to rho; +mixrs: that plus fresh smoothed bridge draws and alpha scaled by the ESS;
# +surf: the reference as Brownian motion on the terrain surface
_MIX_LEGACY = {"abe_trust": "mixture", "abe_mixture_teacher": False, "abe_mixture_backtrack": 0, "abe_mixture_resample": False}
_MIX_TB = {**_MIX_LEGACY, "abe_mixture_teacher": True, "abe_mixture_backtrack": 3}
_MIX_RS = {**_MIX_TB, "abe_mixture_resample": True}
_ABE = {k: v for k, v in _BASE_ARMS.items() if v["method"] == "abe"}
_MIX = {
    _tagged(k, tag): {**v, **flags}
    for k, v in _ABE.items()
    for tag, flags in (("mix", _MIX_LEGACY), ("mixtb", _MIX_TB), ("mixrs", _MIX_RS))
}
_SURF = {_tagged(k, "surf"): {**v, "terrain_dispersal": "surface"} for k, v in {**_ABE, **_MIX}.items()}
ALL_ARMS = {**_BASE_ARMS, **_MIX, **_SURF}


def cell_name(terrain: str, arm: str, seed: int) -> str:
    """Names a cell.

    :param terrain: Terrain variant.
    :param arm: Arm name.
    :param seed: Seed.
    :return: The name.
    """
    return f"{terrain}_{arm}_seed{seed}"


def base_ckpt(args: argparse.Namespace, terrain: str, seed: int) -> Path:
    """Locates the base model of a (terrain, seed), which a wide feature reshapes.

    :param args: Sweep arguments.
    :param terrain: Terrain variant.
    :param seed: Seed.
    :return: Checkpoint path.
    """
    return args.dir / "base_models" / f"{terrain}_seed{seed}.pt"


def run_cell(args: argparse.Namespace, terrain: str, arm: str, seed: int):
    """Runs one cell and saves results/<cell>.json and the final model's samples.

    :param args: Sweep arguments.
    :param terrain: Terrain variant.
    :param arm: Arm name in ALL_ARMS.
    :param seed: Seed.
    """
    name = cell_name(terrain, arm, seed)
    out = args.dir / "results" / f"{name}.json"
    if out.exists():
        print(f"skipping {out.name}, already done")
        return

    overrides = dict(ALL_ARMS[arm])
    if overrides.get("abe_disperse_steps") == "auto":
        raise ValueError("the terrain has no Domain to resolve 'auto' disperse steps against yet")

    cell_args = argparse.Namespace(**{
        **vars(args),
        **overrides,
        "problem_setup": "terrain",
        "terrain": terrain,
        "dir": args.dir / "runs" / name,
        "seed": seed,
        "terrain_base_ckpt": str(base_ckpt(args, terrain, seed)),
        "stop_when_solved": False,
    })

    t0 = time.perf_counter()
    if overrides["method"] == "abe":
        loop = build_loop(cell_args, reward=DummyReward(), mean_weight=0, loop_cls=ABELoop,
                          abe_config=ABEConfig.construct_from_args(cell_args))
    else:
        loop = build_loop(cell_args, reward=DummyReward(), mean_weight=0)

    summary = loop.explore_loop(loop.config.num_iters, loop.config.samples_per_iter)
    runtime = time.perf_counter() - t0

    with torch.no_grad():
        sample = loop.env.batch_sample(args.final_eval_samples, args.eval_batch_size).sample

    metrics = loop.problem.compute_metrics(sample, {})
    per_round = args.abe_query_budget if overrides["method"] == "abe" else loop.config.samples_per_iter
    result = {
        "terrain": terrain,
        "arm": arm,
        "seed": seed,
        "budget": loop.config.num_iters * per_round,
        "runtime": runtime,
        **summary,
        **{f"final_{k}": v for k, v in metrics.items()},
    }

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    torch.save(sample.data.cpu(), args.dir / "results" / f"{name}_final.pt")
    print(json.dumps(result))


def build_parser() -> argparse.ArgumentParser:
    """Builds the sweep's parser, one subcommand per uncertainty estimator.

    :return: The parser.
    """
    parser = argparse.ArgumentParser(description="Sweep exploration methods over the terrain islands")
    subparsers = parser.add_subparsers(dest="uncertainty_estimator", required=True)

    for u_name, u_cls in uncertainty_estimators.items():
        sub = subparsers.add_parser(u_name)
        add_global_args(sub)
        TerrainIslandsProblemSetup.add_args(sub)
        u_cls.add_args(sub)

        sub.add_argument("--no_uncertainty", action="store_true")
        sub.add_argument("--no_verifier", action="store_true")
        add_abe_args(sub)

        sub.add_argument("--terrains", type=str, nargs="+", default=list(TERRAINS), choices=list(TERRAINS))
        sub.add_argument("--arms", type=str, nargs="+", default=["actflow"], choices=list(ALL_ARMS))
        sub.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
        sub.add_argument("--grid_index", type=int, default=None, help="Run only this cell")
        sub.add_argument("--final_eval_samples", type=int, default=2048)

    return parser


def main(args: argparse.Namespace):
    """Runs the selected (terrain, arm, seed) cells.

    :param args: Sweep arguments.
    """
    cells = [(t, a, s) for t in args.terrains for a in args.arms for s in args.seeds]
    if args.grid_index is not None:
        cells = [cells[args.grid_index]]

    for terrain, arm, seed in cells:
        run_cell(args, terrain, arm, seed)


if __name__ == "__main__":
    main(build_parser().parse_args())
