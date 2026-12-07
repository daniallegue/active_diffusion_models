from typing import Generic, Literal, Any
from dataclasses import dataclass
from contextlib import contextmanager
from typing import Optional
import dataclasses
import os
import random

import numpy as np
import torch
from diffusiongym import construct_env, D, Reward
from diffusiongym.utils import train_base_model
import matplotlib.pyplot as plt
from pathlib import Path
import argparse
import logging
import yaml
import time
import csv

from .inf_methods.dps import RewardGradient
from .uncertainty import (UncertaintyEstimator, FlowFeatureExtractor, DistanceFeatureExtractor,
                          uncertainty_estimators)
from .setups import setups as problem_setups
from .setups.problem_setup import ProblemSetup
from .tracking import Tracker, add_tracking_args
from .utils import write_video, filter_out_invalids, Batch, serialize_args, setup_logger


@dataclass(frozen=True)
class ExploreConfig:
    # Experiment directory
    folder: Path

    # Exploration sampling
    num_iters: int = 1000
    samples_per_iter: int = 64
    sample_batch_size: int = 64
    num_steps: int = 100

    # Feature extraction
    feat_timestep: float = 0.9
    dps_weight: float = 100.0

    # Uncertainty reward weight
    mean_weight: float = 0.0
    reward_opt: Literal["max", "min"] = "max"

    # Fine-tuning
    ft_min_dataset_size: int = 64
    ft_batch_size: int = 64
    ft_accumulate_steps: int = 1
    ft_steps: int = 500
    ft_lr: float = 1e-4
    ft_weight_decay: float = 0.0

    # Checkpointing
    ckpt_every: int = 100
    resume: bool = False             # set by build_loop once a saved state was found; see ExploreLoop.load_state

    # Sampling and evaluation
    eval_samples: int = 0
    eval_batch_size: int = 64
    eval_every: int = 10
    video_fps: int = 4

    # Flags
    no_uncertainty: bool = False
    no_verifier: bool = False
    stop_when_solved: bool = False
    no_visualize: bool = False

    def __post_init__(self):
        # Create experiment directory if it doesn't exist
        self.folder.mkdir(parents=True, exist_ok=True)

        # Validation
        if not (0 <= self.feat_timestep <= 1):
            raise ValueError(f"feat_timestep must be in [0, 1], got {self.feat_timestep}")

        if self.dps_weight < 0:
            raise ValueError(f"dps_weight cannot be negative, got {self.dps_weight}")

    @staticmethod
    def construct_from_args(args: argparse.Namespace | dict) -> "ExploreConfig":
        if isinstance(args, argparse.Namespace):
            args = vars(args)

        # Map argparse flags to config names
        name_mapping = { "dir": "folder" }

        # We only take keys that exist in the dataclass fields
        config_fields = {f.name for f in ExploreConfig.__dataclass_fields__.values()}
        clean_kwargs = {}

        for key, value in args.items():
            # Check if the key needs a rename
            target_key = name_mapping.get(key, key)

            # Only add if it's a valid field in our config
            if target_key in config_fields:
                clean_kwargs[target_key] = value

        return ExploreConfig(**clean_kwargs)


STATE_FILE = "state.pt"


def to_cpu(obj: Any) -> Any:
    """Moves every tensor, and every latent or batch, inside nested containers to the CPU.

    :param obj: Tensor, latent, Batch, or dicts / lists / tuples of them; anything else is returned as is.
    :return: The same structure on the CPU.
    """
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu()

    if isinstance(obj, dict):
        return {k: to_cpu(v) for k, v in obj.items()}

    if isinstance(obj, (list, tuple)):
        return type(obj)(to_cpu(v) for v in obj)

    if hasattr(obj, "to") and not isinstance(obj, (type, str)):
        return obj.to("cpu")

    return obj


class ExploreLoop(Generic[D]):
    # Columns of timings.csv; subclasses with other phases override this
    TIMING_HEADS = ["iteration", "eval", "sampling", "visualize", "finetune", "uncertainty_update", "checkpoint"]

    def __init__(
        self,
        problem_setup: ProblemSetup[D],
        uncertainty: UncertaintyEstimator[D],
        reward: Reward,
        config: ExploreConfig,
        logger: logging.Logger,
        tracker: Optional[Tracker] = None,
    ):
        self.problem = problem_setup
        self.config = config
        self.logger = logger
        self.tracker = tracker if tracker is not None else Tracker(None, logger)
        self._eval_keys: set[str] = set()

        env = construct_env(
            problem_setup.base_model,
            reward,
            discretization_steps=config.num_steps,
            reward_scale=config.dps_weight,
        )

        self.base_model = problem_setup.base_model
        self.uncertainty = uncertainty
        self.env = env

        self.logger.info(f"base model parameters: {sum(p.numel() for p in self.base_model.parameters() if p.requires_grad):,}")

        self._timings = {}

        # A resumed run appends to the timings of the run it continues
        self.timing_heads = list(self.TIMING_HEADS)
        self.timing_path = self.config.folder / "timings.csv"
        if not (self.config.resume and self.timing_path.exists()):
            with open(self.timing_path, "w", newline="") as f:
                csv.writer(f).writerow(self.timing_heads)

    @contextmanager
    def _timer(self, name: str):
        """Context manager to measure execution time of a block."""
        t0 = time.perf_counter()
        yield
        self._timings[name] = time.perf_counter() - t0

    def _flush_timings(self, iteration: int):
        """Writes the stored timings to the CSV file."""
        self.tracker.log({f"time/{k}": v for k, v in self._timings.items()}, iteration)
        row = [iteration] + [self._timings.get(head, 0.0) for head in self.timing_heads[1:]]
        with open(self.timing_path, "a", newline="") as f:
            csv.writer(f).writerow(row)

        self._timings = {}

    def finetune_base_model(self, batches: list[Batch[D]], pbar: bool = False):
        """Fine-tune the base model with obtained valid samples.

        Parameters
        ----------
        batches : list[Batch[D]]
            Data batches obtained so far, where each entry is from a separate iteration.
        pbar : bool, default: False
            Progress bar or not.
        """

        if not self.config.no_verifier:
            valid_batch = filter_out_invalids(batches)
            if len(valid_batch) == 0:
                self.logger.warning("No valid data to fine-tune")
                return
        else:
            valid_batch = Batch.concat(batches)

        # Fine-tune base model
        opt = torch.optim.AdamW(
            self.base_model.parameters(),
            lr=self.config.ft_lr,
            weight_decay=self.config.ft_weight_decay,
        )
        train_base_model(
            self.base_model,
            opt,
            [valid_batch.latents.to(self.env.base_model.device)],
            [valid_batch.kwargs],
            steps=self.config.ft_steps,
            batch_size=self.config.ft_batch_size,
            accumulate_steps=self.config.ft_accumulate_steps,
            pbar=pbar,
        )

    def update_uncertainty_estimator(self, batches: list[Batch[D]]):
        """Update the uncertainty estimator with obtained samples.

        Parameters
        ----------
        batches : list[Batch[D]]
            Data batches obtained so far, where one batch comes from one iteration in the order.
        """
        if self.config.mean_weight > 0:
            scale = -1.0 if self.config.reward_opt == "min" else 1.0
            targets = [scale * b.rewards for b in batches]
        else:
            targets = [b.valids.float() for b in batches]

        self.uncertainty.set_data(
            [b.latents for b in batches],
            targets,
            [b.kwargs for b in batches],
        )

    def save_checkpoint(self, iteration: int):
        """Saves the model as checkpoints/last.pt, and every `ckpt_every` iterations by number.

        :param iteration: Current iteration.
        """
        ckpt_dir = self.config.folder / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        state_dict = self.base_model.state_dict()
        torch.save(state_dict, ckpt_dir / "last.pt")

        if self.config.ckpt_every > 0 and iteration % self.config.ckpt_every == 0:
            torch.save(state_dict, ckpt_dir / f"ckpt_{iteration}.pt")

    # ------------------------------------------------------------------ resuming

    @property
    def state_path(self) -> Path:
        """:return: File the resumable state is written to."""
        return self.config.folder / "checkpoints" / STATE_FILE

    def extra_state(self) -> dict[str, Any]:
        """Loop state beyond the model, the progress counters and the uncertainty estimator; subclasses extend this.

        :return: A picklable dict, restored by `load_extra_state`.
        """
        return {}

    def load_extra_state(self, state: dict[str, Any], progress: dict[str, Any]):
        """Restores what `extra_state` returned.

        :param state: The saved dict.
        :param progress: The saved progress, as passed to `save_state`.
        """
        pass

    def save_state(self, iteration: int, progress: dict[str, Any]):
        """Writes everything needed to continue after `iteration`, atomically, to checkpoints/state.pt.

        :param iteration: The iteration that just finished.
        :param progress: The loop's running variables (batches, counters, ...), restored as is by `load_state`.
        """
        state = {
            "iteration": iteration,
            "model": self.base_model.state_dict(),
            "model_training": self.base_model.training,  # a fresh model is in train mode, a fine-tuned one in eval
            "uncertainty": self.uncertainty.state_dict(),
            "progress": progress,
            "extra": self.extra_state(),
            "rng": {
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                "numpy": np.random.get_state(),
                "python": random.getstate(),
            },
        }
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(".tmp")
        torch.save(to_cpu(state), tmp)
        os.replace(tmp, self.state_path)  # a crash mid-write leaves the previous state intact

    def load_state(self) -> tuple[int, dict[str, Any]]:
        """Restores the model, the uncertainty estimator, the random streams and the loop state from state.pt.

        :return: The first iteration still to run, and the progress saved by `save_state`.
        """
        state = torch.load(self.state_path, map_location="cpu", weights_only=False)
        iteration, progress = state["iteration"], state["progress"]

        self.base_model.load_state_dict(state["model"])
        self.base_model.train(state["model_training"])
        self.load_extra_state(state["extra"], progress)
        self.uncertainty.load_state_dict(state["uncertainty"])

        rng = state["rng"]
        torch.set_rng_state(rng["torch"])
        if rng["cuda"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(rng["cuda"])

        np.random.set_state(rng["numpy"])
        random.setstate(rng["python"])

        # Rows of iterations that ran after the last saved state are redone, so they are dropped
        if self.timing_path.exists():
            with open(self.timing_path, newline="") as f:
                rows = list(csv.reader(f))

            keep = [rows[0]] + [r for r in rows[1:] if r and int(r[0]) <= iteration]
            with open(self.timing_path, "w", newline="") as f:
                csv.writer(f).writerows(keep)

        self.logger.info(f"resumed from {self.state_path}: iteration {iteration} was the last finished, "
                         f"continuing at {iteration + 1}")
        return iteration + 1, progress

    def log_iteration(self, iteration: int, metrics: dict[str, float]):
        """Sends an iteration's metrics to wandb; the evaluation ones were already sent by `eval_model`.

        :param iteration: The iteration.
        :param metrics: Metrics of the iteration, evaluation ones included.
        """
        self.tracker.log({f"train/{k}": v for k, v in metrics.items() if k not in self._eval_keys}, iteration)

    def visualize_iter(self, batch: Batch[D], iteration: int):
        # Visualizing an iteration is problem-dependent
        fig = self.problem.visualize_sample(self.env, self.uncertainty, batch)

        # Save frame
        directory = self.config.folder / "frames"
        directory.mkdir(parents=True, exist_ok=True)
        fig_path = directory / f"{iteration:04d}.png"
        fig.savefig(fig_path, dpi=300)
        plt.close(fig)

        if self.config.eval_every > 0 and iteration % self.config.eval_every == 0:
            self.tracker.log_image("frame", fig_path, iteration)

    @torch.no_grad()
    def eval_model(self, iteration: int) -> dict[str, float]:
        n = self.config.eval_samples
        bs = self.config.eval_batch_size

        if n <= 0:
            return dict()

        eval_kwargs = self.problem.eval_sampling_kwargs(n)
        sample = self.env.batch_sample(n, bs, **eval_kwargs)
        batch = Batch.from_sample(sample)
        batch.valids = self.problem.validity(batch.samples, batch.kwargs)

        # Save samples
        directory = self.config.folder / "eval" / f"{iteration:04d}"
        directory.mkdir(parents=True, exist_ok=True)
        self.problem.save_samples(batch.samples, batch.kwargs, directory)
        torch.save(batch.valids, directory / "valids.pt")

        # Compute and save evaluation metrics
        metrics = self.problem.compute_metrics(batch.samples, batch.kwargs)
        metrics["model_valid"] = batch.valids.float().mean().item()
        with open(directory / "metrics.yaml", "w") as f:
            yaml.dump(metrics, f)

        self._eval_keys = set(metrics)
        self.tracker.log({f"eval/{k}": v for k, v in metrics.items()}, iteration)
        return metrics

    def explore_loop(self, num_iterations: int, samples_per_iter: int) -> dict[str, Any]:
        metrics = dict()
        batches: list[Batch[D]] = []
        total_samples = 0
        total_valid_samples = 0
        samples_to_solve = None
        start = 0
        solved = False

        if self.config.resume:
            start, progress = self.load_state()
            batches = progress["batches"]
            total_samples = progress["total_samples"]
            total_valid_samples = progress["total_valid_samples"]
            samples_to_solve = progress["samples_to_solve"]

        # Last finished iteration; a run that was already solved when stopped has nothing left to do
        i = start - 1
        if samples_to_solve is not None and self.config.stop_when_solved:
            start = num_iterations

        for i in range(start, num_iterations):
            # Evaluate current model state
            with self._timer("eval"):
                metrics = {}
                if i % self.config.eval_every == 0:
                    metrics = self.eval_model(i)

            # Determine if we should use uncertainty guidance
            has_enough_data = total_valid_samples > self.config.ft_min_dataset_size
            use_guidance = has_enough_data and not self.config.no_uncertainty

            # Collect new samples
            with self._timer("sampling"):
                if use_guidance:
                    self.env.control_policy = RewardGradient(self.env, self.uncertainty)

                sample = self.env.batch_sample(samples_per_iter, self.config.sample_batch_size)
                batch = Batch.from_sample(sample)
                batch.latents = self.problem.postprocess_latents(batch)
                batch.valids = self.problem.validity(batch.samples, batch.kwargs)
                total_samples += len(batch)
                total_valid_samples += batch.valids.int().sum().item()
                solved = self.problem.is_solved(batch)
                if solved and samples_to_solve is None:
                    samples_to_solve = total_samples

                self.env.control_policy = None

            # Store data
            batches.append(batch)

            # Logging and visualization
            with self._timer("visualize"):
                if not self.config.no_visualize:
                    self.visualize_iter(batch, i)

                with torch.no_grad():
                    mean, uncert = self.uncertainty.mean_and_uncertainty(batch.latents, **batch.kwargs)

                if self.config.mean_weight > 0:
                    metrics["pred_mean"] = mean.mean().item()
                    metrics["biased_reward"] = batch.rewards.mean().item()
                metrics["uncertainty"] = uncert.mean().item()
                metrics["biased_valid"] = batch.valids.float().mean().item()
                metrics["max_vram"] = torch.cuda.max_memory_allocated() * 1e-9
                self.logger.info(f"(iter={i:05d}) {', '.join([f'{k}: {v:.2f}' for k, v in metrics.items()])}")

            # Update models with full buffer
            with self._timer("finetune"):
                if has_enough_data:
                    self.finetune_base_model(batches, pbar=False)

            with self._timer("uncertainty_update"):
                if not self.config.no_uncertainty:
                    self.update_uncertainty_estimator(batches)

            # Save checkpoint; the state is written last, so it always describes a fully finished iteration
            with self._timer("checkpoint"):
                self.save_checkpoint(i)
                self.save_state(i, {
                    "batches": batches,
                    "total_samples": total_samples,
                    "total_valid_samples": total_valid_samples,
                    "samples_to_solve": samples_to_solve,
                })

            self.log_iteration(i, metrics)

            # Write timings to CSV
            self._flush_timings(i)

            if solved and self.config.stop_when_solved:
                self.logger.info(f"solved at iteration {i} after {total_samples} samples")
                break

        write_video(
            sorted(self.config.folder.glob("frames/*.png")),
            self.config.folder / "video.mp4",
            fps=self.config.video_fps,
        )

        summary = {
            "iterations": i + 1,
            "num_samples": total_samples,
            "num_valid_samples": total_valid_samples,
            "solved": samples_to_solve is not None,
            "samples_to_solve": samples_to_solve,
        }
        self.tracker.summary(summary)
        self.tracker.finish()
        return summary


def setup_and_run(args: argparse.Namespace, reward: Reward, mean_weight: float):
    """Shared initialization and run logic for task-agnostic and task-directed."""
    loop = build_loop(args, reward, mean_weight)
    loop.explore_loop(loop.config.num_iters, loop.config.samples_per_iter)


def build_loop(
    args: argparse.Namespace,
    reward: Reward,
    mean_weight: float,
    loop_cls: type[ExploreLoop] = ExploreLoop,
    **loop_kwargs: Any,
) -> ExploreLoop:
    """Builds an exploration loop from CLI arguments, shared by all scripts.

    :param args: Parsed arguments.
    :param reward: Reward of the environment.
    :param mean_weight: Weight of the surrogate mean in the exploration reward.
    :param loop_cls: Loop class to build, e.g., ABELoop.
    :param loop_kwargs: Extra keyword arguments of loop_cls.
    :return: The loop.
    """
    if args.seed is not None:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    config = ExploreConfig.construct_from_args(args)

    # --resume continues from the saved state if there is one, so one job script serves the first
    # submission and every resubmission after a timeout
    state_path = config.folder / "checkpoints" / STATE_FILE
    resume = bool(args.resume) and state_path.exists()
    if state_path.exists() and not (args.resume or args.overwrite):
        raise SystemExit(
            f"{state_path} exists: pass --resume to continue that run, or --overwrite to start over "
            "(which replaces its checkpoints)"
        )

    if args.overwrite and not resume:
        state_path.unlink(missing_ok=True)

    config = dataclasses.replace(config, resume=resume)
    problem_setup = problem_setups[args.problem_setup](vars(args), device=device)

    # Construct feature extractor for uncertainty quantification
    if args.feat_source == "distance":
        feat_extractor = DistanceFeatureExtractor(problem_setup, device)
    else:
        feat_extractor = FlowFeatureExtractor(
            problem_setup.base_model,
            layer=problem_setup.feature_layer,
            timestep=config.feat_timestep,
            postprocess=problem_setup.postprocess_features,
        )

    # Probe the feature extractor for testing and obtaining the dimensionality of the features
    x, kwargs = problem_setup.base_model.sample_p0(1)
    x, kwargs = problem_setup.base_model.preprocess(x, **kwargs)
    feat = feat_extractor(x, **kwargs)

    if not isinstance(feat, torch.Tensor):
        raise TypeError(f"Feature extractor output must be a torch.Tensor, got {type(feat)}")

    if feat.ndim != 2:
        raise ValueError(f"Feature extractor output must be a 2D tensor, got {feat.ndim}D tensor")

    uncertainty = uncertainty_estimators[args.uncertainty_estimator](
        feat_extractor,
        feat_dim=feat.shape[1],
        mean_weight=mean_weight,
        device=device,
        args=vars(args),
    )

    # Set up logging
    logger = setup_logger(config.folder, args.verbose)
    logger.info("resuming..." if resume else "starting...")
    if args.resume and not resume:
        logger.info(f"--resume given but there is no {state_path}; starting from scratch")

    # Save arguments; a resumed run keeps the original ones and reports what differs
    args_path = config.folder / "args.yaml"
    new_args = serialize_args(args)
    if resume and args_path.exists():
        with open(args_path) as f:
            old_args = yaml.safe_load(f) or {}

        ignore = {"resume", "overwrite", "num_iters", "wandb", "wandb_mode", "verbose"}
        changed = {k: (old_args.get(k), v) for k, v in new_args.items() if k not in ignore and old_args.get(k) != v}
        if changed:
            logger.warning("arguments differ from the run being resumed (old -> new): "
                           + ", ".join(f"{k}: {a} -> {b}" for k, (a, b) in changed.items()))
    else:
        with open(args_path, "w") as f:
            yaml.safe_dump(new_args, f)

    tracker = Tracker.create(args, config.folder, resume, logger)

    return loop_cls(problem_setup=problem_setup, uncertainty=uncertainty, reward=reward, config=config, logger=logger,
                    tracker=tracker, **loop_kwargs)


def build_parser(add_extra_args):
    """Build the nested argparse parser structure.

    Parameters
    ----------
    add_extra_args : callable
        Function that adds mode-specific arguments to a parser.
    """
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="problem_setup", required=True)

    for name, setup_cls in problem_setups.items():
        sub = subparsers.add_parser(name)

        # Create nested uncertainty subparser first
        uncertainty_subparsers = sub.add_subparsers(dest="uncertainty_estimator", required=True)

        for u_name, u_cls in uncertainty_estimators.items():
            u_sub = uncertainty_subparsers.add_parser(u_name)

            # Attach all arguments to the final nested subparser
            add_global_args(u_sub)
            add_extra_args(u_sub)
            setup_cls.add_args(u_sub)
            u_cls.add_args(u_sub)

    return parser


def add_global_args(parser):
    parser.add_argument("--dir", type=Path, required=True)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--seed", type=int, default=None)

    # Exploration sampling
    parser.add_argument("--num_iters", type=int, default=1000)
    parser.add_argument("--samples_per_iter", type=int, default=64)
    parser.add_argument("--sample_batch_size", type=int, default=64)
    parser.add_argument("--num_steps", type=int, default=100)

    # Uncertainty estimator
    parser.add_argument("--feat_timestep", type=float, default=0.9)
    parser.add_argument("--feat_source", type=str, choices=["flow", "distance"], default="flow",
                        help="'flow' reads the base model's activations; 'distance' reads the setup's "
                             "distance_features, the same ones ABE groups and certifies in")
    parser.add_argument("--dps_weight", type=float, default=100)

    # Fine-tuning
    parser.add_argument("--ft_min_dataset_size", type=int, default=64)
    parser.add_argument("--ft_steps", type=int, default=500)
    parser.add_argument("--ft_batch_size", type=int, default=64)
    parser.add_argument("--ft_accumulate_steps", type=int, default=1)
    parser.add_argument("--ft_lr", type=float, default=1e-4)
    parser.add_argument("--ft_weight_decay", type=float, default=0.0)

    # Checkpointing
    parser.add_argument("--ckpt_every", type=int, default=100)

    # Sampling
    parser.add_argument("--eval_samples", type=int, default=0)
    parser.add_argument("--eval_batch_size", type=int, default=64)
    parser.add_argument("--eval_every", type=int, default=10)

    # Logging
    parser.add_argument("--video_fps", type=int, default=4)
    parser.add_argument("--no_visualize", action="store_true")
    parser.add_argument("--stop_when_solved", action="store_true")

    # Weights & Biases and resuming
    add_tracking_args(parser)
