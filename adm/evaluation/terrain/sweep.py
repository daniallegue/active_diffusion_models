from typing import Any
import argparse
import json
import time
from pathlib import Path

import torch
from diffusiongym import DummyReward

from ...abe import ABELoop, ABEConfig, add_abe_args
from ...explore import build_loop, add_global_args
from ...setups.terrain import TERRAINS, TerrainIslandsProblemSetup
from ...uncertainty import uncertainty_estimators
from ..reachability_sweep import ARMS as _BASE_ARMS


def _tagged(name: str, tag: str) -> str:
    """Inserts a variant tag before an arm's reference, e.g. abe@levy -> abe+surf@levy.

    :param name: Arm name.
    :param tag: Variant tag.
    :return: Tagged arm name.
    """
    base, _, ref = name.partition("@")
    return f"{base}+{tag}@{ref}" if ref else f"{name}+{tag}"


# +surf: Gamma as Brownian motion on the terrain surface instead of a flat displacement in R^3
_ABE = {k: v for k, v in _BASE_ARMS.items() if v["method"] == "abe"}
_SURF = {_tagged(k, "surf"): {**v, "terrain_dispersal": "surface"} for k, v in _ABE.items()}
# Baselines of the ActFlow paper: recursive fine-tuning without (rec-nf) and with (rec-f) the verifier, and
# ActFlow at three DPS weights
_ACTFLOW = {
    "rec-nf": {"method": "actflow", "no_uncertainty": True, "no_verifier": True},
    "rec-f": {"method": "actflow", "no_uncertainty": True},
    **{f"actflow@dps{w:g}": {"method": "actflow", "dps_weight": float(w)} for w in (10, 30, 100)},
}
# Ablations of ABE aimed at mass on the target island: +fit100 restores 100 fine-tuning steps per round (ABE's
# default is 300, which lowers eps_fit), +sepR coarsens the balanced weighting to R_sep = R/10, so fewer source groups
# share the mass of q_t
_LEVY = _SURF["abe+surf@levy"]
_ABLATE = {
    "abe+surf+fit100@levy": {**_LEVY, "abe_fit_steps": 100},
    "abe+surf+sep3+fit100@levy": {**_LEVY, "abe_sep_radius": 0.3, "abe_fit_steps": 100},
    "abe+surf+sep3@levy": {**_LEVY, "abe_sep_radius": 0.3},
    "abe+surf+sep5@levy": {**_LEVY, "abe_sep_radius": 0.5},
}
# Surrogate with one lengthscale per coordinate and the noise, fitted on the marginal likelihood every round
_SURROGATE = {"abe+surf+gpfit@levy": {**_LEVY, "gp_ard": True, "gp_fit_steps": 50, "gp_fit_noise": True}}
ALL_ARMS = {**_BASE_ARMS, **_SURF, **_ACTFLOW, **_ABLATE, **_SURROGATE}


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
    method = overrides["method"]
    per_round = args.abe_query_budget if method == "abe" else args.samples_per_iter
    if method == "actflow" and args.equal_budget:
        # ActFlow spends samples_per_iter queries a round and ABE abe_query_budget
        overrides["num_iters"] = max(1, round(args.num_iters * args.abe_query_budget / args.samples_per_iter))

    cell_args = argparse.Namespace(**{
        **vars(args),
        **overrides,
        "problem_setup": "terrain",
        "terrain": terrain,
        "dir": args.dir / "runs" / name,
        "seed": seed,
        "terrain_base_ckpt": str(base_ckpt(args, terrain, seed)),
        "stop_when_solved": False,
        # Snapshots of the model at the same query counts for every arm, whatever its round size
        **({"eval_every": max(1, args.eval_queries // per_round)} if args.eval_queries > 0 else {}),
    })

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
    result = {
        "terrain": terrain,
        "arm": arm,
        "seed": seed,
        "method": method,
        "per_round": per_round,
        "eval_every": cell_args.eval_every,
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
        sub.add_argument("--equal_budget", action="store_true",
                         help="Scale ActFlow's rounds so it spends as many queries as ABE")
        sub.add_argument("--eval_queries", type=int, default=0,
                         help="Evaluate every arm each time this many queries are spent; 0 keeps --eval_every")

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
