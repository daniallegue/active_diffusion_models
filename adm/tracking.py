"""Weights & Biases logging that costs nothing when it is off and never takes a run down when it fails.

The wandb run id is stored in the experiment folder, so `--resume` continues the same wandb run
instead of opening a new one. Metrics are keyed on an `iteration` field (the x-axis of every chart)
rather than on wandb's internal step, so replaying an iteration after a crash cannot be dropped.
"""

from typing import Any, Optional
from pathlib import Path
import argparse
import logging
import math
import uuid

from .utils import serialize_args


class Tracker:
    """Thin wrapper over a wandb run; every method is a no-op without one."""

    def __init__(self, run: Any = None, logger: Optional[logging.Logger] = None):
        """Wraps a wandb run.

        :param run: The wandb run, or None to disable logging.
        :param logger: Where to report failures.
        """
        self.run = run
        self.logger = logger or logging.getLogger("active_pretraining")

    @property
    def enabled(self) -> bool:
        """:return: Whether a wandb run is attached."""
        return self.run is not None

    @staticmethod
    def create(args: argparse.Namespace, folder: Path, resume: bool, logger: logging.Logger) -> "Tracker":
        """Starts (or, on resume, rejoins) the wandb run of an experiment folder.

        :param args: Parsed arguments; the `wandb_*` ones configure the run.
        :param folder: Experiment folder, where the run id and wandb's local files are kept.
        :param resume: Whether this is a resumed experiment, which rejoins the stored run id.
        :param logger: Logger for status messages.
        :return: A tracker, disabled unless `--wandb` is set and wandb starts.
        """
        if not getattr(args, "wandb", False) or getattr(args, "wandb_mode", "online") == "disabled":
            return Tracker(None, logger)

        try:
            import wandb
        except ImportError:
            logger.warning("--wandb is set but wandb is not installed; logging is off")
            return Tracker(None, logger)

        id_path = folder / "wandb_id.txt"
        if resume and id_path.exists():
            run_id = id_path.read_text().strip()
        else:
            run_id = uuid.uuid4().hex[:8]  # what wandb's own ids look like, without depending on its helper
            id_path.write_text(run_id)

        try:
            run = wandb.init(
                project=args.wandb_project,
                entity=args.wandb_entity,
                name=args.wandb_name or folder.name,
                group=args.wandb_group,
                tags=args.wandb_tags,
                mode=args.wandb_mode,
                dir=str(folder),
                id=run_id,
                resume="allow",
                config=serialize_args(args),
            )
        except Exception as e:  # a flaky network must not stop a 120 h job before it starts
            logger.warning(f"wandb failed to start ({type(e).__name__}: {e}); logging is off")
            return Tracker(None, logger)

        run.define_metric("iteration")
        run.define_metric("*", step_metric="iteration")
        logger.info(f"wandb run {run.id} ({'resumed' if resume else 'new'}): {run.url or run.settings.mode}")
        return Tracker(run, logger)

    def log(self, data: dict[str, Any], iteration: int):
        """Logs the numeric entries of `data` at an iteration, skipping non-finite values.

        :param data: Metric name to value.
        :param iteration: Iteration, the x-axis of the charts.
        """
        if self.run is None:
            return

        clean: dict[str, Any] = {"iteration": iteration}
        for k, v in data.items():
            if isinstance(v, bool):
                v = float(v)

            if isinstance(v, (int, float)) and math.isfinite(v):
                clean[k] = v

        self.run.log(clean)

    def log_image(self, key: str, path: Path, iteration: int):
        """Logs an image file.

        :param key: Name of the panel.
        :param path: Image file.
        :param iteration: Iteration, the x-axis of the charts.
        """
        if self.run is None or not path.exists():
            return

        import wandb
        self.run.log({"iteration": iteration, key: wandb.Image(str(path))})

    def summary(self, data: dict[str, Any]):
        """Writes the scalar entries of `data` to the run summary.

        :param data: Summary entries; lists and dicts are skipped.
        """
        if self.run is None:
            return

        for k, v in data.items():
            if isinstance(v, (bool, int, float, str)) or v is None:
                self.run.summary[k] = v

    def finish(self):
        """Closes the run."""
        if self.run is not None:
            self.run.finish()
            self.run = None


def add_tracking_args(parser: argparse.ArgumentParser):
    """Adds the wandb and resume arguments.

    :param parser: Parser to extend.
    """
    parser.add_argument("--wandb", action="store_true", help="Log to Weights & Biases")
    parser.add_argument("--wandb_project", type=str, default=None, help="Defaults to $WANDB_PROJECT, else wandb's own default")
    parser.add_argument("--wandb_entity", type=str, default=None, help="Defaults to $WANDB_ENTITY, else your default account")
    parser.add_argument("--wandb_name", type=str, default=None, help="Run name; defaults to the experiment folder's name")
    parser.add_argument("--wandb_group", type=str, default=None)
    parser.add_argument("--wandb_tags", type=str, nargs="*", default=None)
    parser.add_argument("--wandb_mode", type=str, choices=["online", "offline", "disabled"], default="online",
                        help="'offline' for nodes without internet; sync later with `wandb sync <dir>/wandb/...`")

    parser.add_argument("--resume", action="store_true",
                        help="Continue from <dir>/checkpoints/state.pt, up to --num_iters in total")
    parser.add_argument("--overwrite", action="store_true",
                        help="Start from scratch although <dir> already holds a resumable state")
