from typing import Any, Optional

import math

import torch
from diffusiongym import DDTensor, BaseModel, OptimalTransportScheduler, Scheduler, Environment
from diffusiongym.utils import train_base_model
from diffusiongym.base_models.one_dim_gmm import MLP
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
import matplotlib.pyplot as plt
from argparse import ArgumentParser
from pathlib import Path
import os

from .problem_setup import ProblemSetup
from adm.uncertainty import UncertaintyEstimator
from adm.utils import Batch


class CorridorProblemSetup(ProblemSetup[DDTensor]):
    """Source island S_0 and target island A joined by a (w, l) corridor, or by a detour in the "hook" geometry."""

    # corridor: S_0 -- C -- A along x; w = 0 leaves disconnected islands a gap l apart.
    # hook: A sits a Euclidean `gap` above S_0 but is reachable only via arm, riser and arm back (~2l).
    # S_0 is fixed across (w, l), so one base model checkpoint serves a whole sweep.

    def __init__(self, args: dict[str, Any], device: Optional[torch.device] = None):
        """Reads the geometry from `corridor_*` arguments and builds or loads the base model.

        :param args: Experiment arguments.
        :param device: Device, or None for CUDA if available.
        """
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.device = device
        self.width = args.get("corridor_width", 0.2)
        self.length = args.get("corridor_length", 1.5)
        self.island_size = args.get("corridor_island_size", 1.0)
        self.geometry = args.get("corridor_geometry", "corridor")
        self.gap = args.get("corridor_gap", 0.3)
        self.x0 = args.get("corridor_x0", -1.5)
        self.solve_count = args.get("corridor_solve_count", 1)

        if self.width < 0 or self.length <= 0:
            raise ValueError(f"corridor width must be non-negative and length positive, got w={self.width}, l={self.length}")

        if self.width > self.island_size:
            raise ValueError(f"corridor width ({self.width}) cannot exceed island size ({self.island_size})")

        if self.geometry not in ("corridor", "hook"):
            raise ValueError(f"unknown geometry {self.geometry!r}")

        if self.geometry == "hook":
            if self.width <= 0:
                raise ValueError("the hook geometry needs a positive width: its whole point is that a "
                                 "valid detour exists, which w = 0 removes")

            if self.gap <= 0:
                raise ValueError(f"corridor_gap must be positive, got {self.gap}")

        ckpt = args.get("corridor_base_ckpt")
        self._base_model = CorridorBaseModel(
            source_box=self.source_box,
            ckpt=Path(ckpt) if ckpt is not None else None,
            device=device,
        )

    @classmethod
    def add_args(cls, parser: ArgumentParser):
        """Adds the `corridor_*` arguments.

        :param parser: Parser to extend.
        """
        parser.add_argument("--corridor_width", type=float, default=0.2)
        parser.add_argument("--corridor_length", type=float, default=1.5)
        parser.add_argument("--corridor_island_size", type=float, default=1.0)
        parser.add_argument("--corridor_geometry", type=str, choices=["corridor", "hook"], default="corridor",
                            help="hook puts A above S_0, Euclidean-near but reachable only by a detour")
        parser.add_argument("--corridor_gap", type=float, default=0.3,
                            help="Euclidean gap between S_0 and A in the hook geometry")
        parser.add_argument("--corridor_x0", type=float, default=-1.5)
        parser.add_argument("--corridor_solve_count", type=int, default=1, help="Valid samples in A needed to count as solved")
        parser.add_argument("--corridor_base_ckpt", type=str, default=None, help="Cache for the pre-trained base model")

    @property
    def base_model(self) -> BaseModel[DDTensor]:
        """:return: Flow model pre-trained on S_0."""
        return self._base_model

    @property
    def source_box(self) -> tuple[float, float, float, float]:
        """:return: (xmin, xmax, ymin, ymax) of S_0."""
        s = self.island_size
        return (self.x0 - s, self.x0, -s / 2, s / 2)

    @property
    def corridor_box(self) -> tuple[float, float, float, float]:
        """:return: (xmin, xmax, ymin, ymax) of the corridor C."""
        return (self.x0, self.x0 + self.length, -self.width / 2, self.width / 2)

    @property
    def rise_height(self) -> float:
        """:return: y of the centre line of the hook's upper arm."""
        return self.island_size / 2 + self.gap + self.island_size / 2

    @property
    def target_box(self) -> tuple[float, float, float, float]:
        """:return: (xmin, xmax, ymin, ymax) of A."""
        s = self.island_size
        if self.geometry == "hook":
            y0 = s / 2 + self.gap
            return (self.x0 - s, self.x0, y0, y0 + s)

        x1 = self.x0 + self.length
        return (x1, x1 + s, -s / 2, s / 2)

    @property
    def valid_boxes(self) -> list[tuple[float, float, float, float]]:
        """:return: Every box of the valid region, in route order."""
        s, w, l = self.island_size, self.width, self.length
        if self.geometry == "hook":
            h = self.rise_height
            return [
                self.source_box,
                (self.x0, self.x0 + l, -w / 2, w / 2),              # arm out
                (self.x0 + l - w, self.x0 + l, -w / 2, h + w / 2),  # riser
                (self.x0 - s, self.x0 + l, h - w / 2, h + w / 2),   # arm back
                self.target_box,
            ]

        boxes = [self.source_box, self.target_box]
        if w > 0:
            boxes.insert(1, self.corridor_box)

        return boxes

    @property
    def shortcut_box(self) -> tuple[float, float, float, float]:
        """:return: The band directly between S_0 and A that a shortcut would cross."""
        s = self.island_size
        if self.geometry == "hook":
            return (self.x0 - s, self.x0, s / 2, s / 2 + self.gap)

        return (self.x0, self.x0 + self.length, -s / 2, s / 2)

    @property
    def route_polyline(self) -> list[tuple[float, float]]:
        """:return: Centre line of the valid route, used to measure geodesic progress."""
        s, w, l = self.island_size, self.width, self.length
        if self.geometry == "hook":
            h = self.rise_height
            xr = self.x0 + l - w / 2
            return [(self.x0 - s / 2, 0.0), (xr, 0.0), (xr, h), (self.x0 - s / 2, h)]

        x1 = self.x0 + self.length
        return [(self.x0 - s / 2, 0.0), (self.x0, 0.0), (x1, 0.0), (x1 + s / 2, 0.0)]

    @property
    def geodesic_length(self) -> float:
        """:return: Length of the route's centre line."""
        pts = self.route_polyline
        return sum(math.dist(a, b) for a, b in zip(pts[:-1], pts[1:]))

    @property
    def euclidean_distance(self) -> float:
        """:return: Straight-line distance between the route's ends."""
        pts = self.route_polyline
        return math.dist(pts[0], pts[-1])

    @staticmethod
    def _in_box(xy: torch.Tensor, box: tuple[float, float, float, float]) -> torch.Tensor:
        """Tests points against a box.

        :param xy: Points of shape (n, 2).
        :param box: (xmin, xmax, ymin, ymax).
        :return: Mask of shape (n,).
        """
        xmin, xmax, ymin, ymax = box
        x, y = xy[:, 0], xy[:, 1]
        return (x >= xmin) & (x <= xmax) & (y >= ymin) & (y <= ymax)

    def in_target(self, samples: DDTensor) -> torch.Tensor:
        """Tests samples against A.

        :param samples: Samples.
        :return: Mask of shape (n,).
        """
        return self._in_box(samples.data, self.target_box)

    def in_shortcut(self, samples: DDTensor) -> torch.Tensor:
        """Tests samples for invalid points of shortcut_box, where only a crossing path can be.

        :param samples: Samples.
        :return: Mask of shape (n,).
        """
        return self._in_box(samples.data, self.shortcut_box) & ~self.validity(samples, {}).to(samples.data.device)

    def progress(self, samples: DDTensor) -> torch.Tensor:
        """Computes the fraction of the route traversed: x for the corridor, arclength for the hook.

        :param samples: Samples.
        :return: Progress in [0, 1], 0 at the mouth of S_0 and 1 at A.
        """
        if self.geometry != "hook":
            return ((samples.data[:, 0] - self.x0) / self.length).clamp(0, 1)

        return self.route_progress(samples)

    def route_progress(self, samples: DDTensor) -> torch.Tensor:
        """Computes the normalised arclength of the projection onto the route's centre line.

        :param samples: Samples.
        :return: Progress in [0, 1].
        """
        xy = samples.data
        pts = self.route_polyline
        total = self.geodesic_length
        best = torch.full((len(xy),), float("inf"), device=xy.device)
        arc = torch.zeros(len(xy), device=xy.device)
        travelled = 0.0

        for a, b in zip(pts[:-1], pts[1:]):
            pa = torch.tensor(a, device=xy.device, dtype=xy.dtype)
            pb = torch.tensor(b, device=xy.device, dtype=xy.dtype)
            seg = pb - pa
            length = seg.norm().clamp_min(1e-9)
            t = (((xy - pa) @ seg) / (length ** 2)).clamp(0, 1)
            proj = pa + t[:, None] * seg
            d = (xy - proj).norm(dim=1)
            closer = d < best
            best = torch.where(closer, d, best)
            arc = torch.where(closer, travelled + t * length, arc)
            travelled += length.item()

        # The first segment lies inside S_0, so progress starts at its mouth
        start = math.dist(pts[0], pts[1])
        return ((arc - start) / max(total - start, 1e-9)).clamp(0, 1)

    def validity(self, samples: DDTensor, kwargs: dict[str, Any]) -> torch.Tensor:
        """Tests samples against the valid boxes.

        :param samples: Samples.
        :param kwargs: Unused.
        :return: Mask of shape (n,).
        """
        xy = samples.data
        inside = torch.zeros(len(xy), dtype=torch.bool, device=xy.device)
        for box in self.valid_boxes:
            inside = inside | self._in_box(xy, box)

        return inside.bool()

    def is_solved(self, batch: Batch[DDTensor]) -> bool:
        """Checks whether the batch has at least `solve_count` valid samples in A.

        :param batch: Queried batch.
        :return: Whether the problem is solved.
        """
        hits = batch.valids.to(batch.samples.data.device) & self.in_target(batch.samples)
        return hits.sum().item() >= self.solve_count

    @property
    def feature_layer(self) -> str:
        """:return: "input", so the surrogate works on raw coordinates."""
        return "input"

    def postprocess_features(self, latents: DDTensor, feats: DDTensor) -> torch.Tensor:
        """Returns the raw coordinates as features.

        :param latents: Latents.
        :param feats: Features at the input layer.
        :return: Features of shape (n, 2).
        """
        return feats.data

    def compute_metrics(self, samples: DDTensor, kwargs: dict) -> dict[str, float]:
        """Computes target coverage, route progress and shortcut mass of model samples.

        :param samples: Model samples.
        :param kwargs: Unused.
        :return: Metrics.
        """
        valid = self.validity(samples, kwargs).to(samples.data.device)
        prog = self.progress(samples)[valid]
        return {
            "frac_in_target": (valid & self.in_target(samples)).float().mean().item(),
            "max_progress": prog.max().item() if len(prog) > 0 else 0.0,
            "q99_progress": prog.quantile(0.99).item() if len(prog) > 0 else 0.0,
            "frac_between": self._in_box(samples.data, (self.x0, self.x0 + self.length, -self.island_size / 2, self.island_size / 2)).float().mean().item(),
            # Invalid mass in the band only: valid mass there is the corridor itself
            "frac_shortcut": (self._in_box(samples.data, self.shortcut_box) & ~valid).float().mean().item(),
            "detour_ratio": self.geodesic_length / max(self.euclidean_distance, 1e-9),
        }

    @property
    def view_extent(self) -> tuple[float, float, float, float]:
        """:return: (xmin, xmax, ymin, ymax) of the plotting window."""
        s = self.island_size
        xmin = self.x0 - s - 0.5
        xmax = self.x0 + self.length + s + 0.5
        if self.geometry == "hook":
            return (xmin, xmax, -s / 2 - 0.5, self.rise_height + s / 2 + 0.5)

        return (xmin, xmax, -s / 2 - 0.5, s / 2 + 0.5)

    def draw_domain(self, ax):
        """Draws the valid boxes, and the shortcut band for the hook.

        :param ax: Matplotlib axes.
        """
        for box in self.valid_boxes:
            xmin, xmax, ymin, ymax = box
            ax.add_patch(Rectangle((xmin, ymin), xmax - xmin, ymax - ymin, fill=False, edgecolor="black", lw=0.8, alpha=0.6))

        if self.geometry == "hook":
            xmin, xmax, ymin, ymax = self.shortcut_box
            ax.add_patch(Rectangle((xmin, ymin), xmax - xmin, ymax - ymin, fill=True, facecolor="crimson",
                                   edgecolor="crimson", lw=0.8, alpha=0.12))

    @torch.no_grad()
    def visualize_sample(
        self,
        env: Environment[DDTensor],
        uncertainty: UncertaintyEstimator[DDTensor],
        batch: Batch[DDTensor],
    ) -> Figure:
        """Plots the surrogate's uncertainty with the batch, and model samples.

        :param env: Environment of the current model.
        :param uncertainty: Surrogate.
        :param batch: Queried batch.
        :return: The figure.
        """
        xmin, xmax, ymin, ymax = self.view_extent

        x = torch.linspace(xmin, xmax, 200)
        y = torch.linspace(ymin, ymax, 200 if self.geometry == "hook" else 60)
        X, Y = torch.meshgrid(x, y, indexing="ij")
        XY = DDTensor(torch.stack([X.flatten(), Y.flatten()], dim=-1)).to(self.device)
        _, Z = uncertainty.mean_and_uncertainty(XY)
        Z = Z.reshape(X.shape)

        figsize = (6, 7.5) if self.geometry == "hook" else (6, 4.5)
        fig, axes = plt.subplots(2, 1, figsize=figsize, constrained_layout=True)
        im = axes[0].imshow(Z.T.cpu(), extent=(xmin, xmax, ymin, ymax), origin="lower", cmap="YlGn", aspect="equal")
        fig.colorbar(im, ax=axes.tolist(), shrink=0.6, label="uncertainty")
        axes[0].set_title(f"Uncertainty and batch (w={self.width:g}, l={self.length:g})")

        data = batch.samples.data.cpu()
        valid = batch.valids.cpu()
        axes[0].scatter(data[valid][:, 0], data[valid][:, 1], s=3, label="valid")
        axes[0].scatter(data[~valid][:, 0], data[~valid][:, 1], s=3, label="invalid")

        many = env.sample(4096, pbar=False).sample.data.cpu()
        axes[1].scatter(many[:, 0], many[:, 1], s=1, alpha=0.3, color="black")
        axes[1].set_title("Model samples")

        for ax in axes:
            self.draw_domain(ax)
            ax.set_xlim(xmin, xmax)
            ax.set_ylim(ymin, ymax)
            ax.set_aspect("equal")

        return fig

    def save_samples(self, samples: DDTensor, kwargs: dict, dir: Path) -> bool:
        """Saves samples to dir/samples.pt.

        :param samples: Samples.
        :param kwargs: Unused.
        :param dir: Output directory.
        :return: True.
        """
        torch.save(samples.data.cpu(), dir / "samples.pt")
        return True

    def load_samples(self, dir: Path) -> tuple[DDTensor, dict]:
        """Loads samples from dir/samples.pt.

        :param dir: Input directory.
        :return: Samples and empty kwargs.
        """
        return DDTensor(torch.load(dir / "samples.pt")), {}


class CorridorBaseModel(BaseModel[DDTensor]):
    """Flow model pre-trained on uniform samples from the source island S_0."""

    output_type = "velocity"

    def __init__(
        self,
        source_box: tuple[float, float, float, float],
        ckpt: Optional[Path] = None,
        num_data: int = 2048,
        steps: int = 2500,
        device: Optional[torch.device] = None,
    ):
        """Loads the model from ckpt, or trains it and caches it there.

        :param source_box: (xmin, xmax, ymin, ymax) of S_0.
        :param ckpt: Checkpoint cache, or None to always train.
        :param num_data: Number of training points.
        :param steps: Training steps.
        :param device: Device.
        """
        super().__init__(device)
        device = self.device

        self._scheduler = OptimalTransportScheduler()
        self.model = MLP(2, 2).to(device)

        if ckpt is not None and ckpt.exists():
            self.load_state_dict(torch.load(ckpt, map_location=device))
            return

        xmin, xmax, ymin, ymax = source_box
        lo = torch.tensor([xmin, ymin])
        hi = torch.tensor([xmax, ymax])
        data = lo + (hi - lo) * torch.rand(num_data, 2)
        opt = torch.optim.Adam(self.parameters(), lr=1e-3)
        train_base_model(self, opt, [DDTensor(data)], steps=steps, batch_size=256, pbar=False)

        # Atomic write, so parallel sweep jobs never read a partial checkpoint
        if ckpt is not None:
            ckpt.parent.mkdir(parents=True, exist_ok=True)
            tmp = ckpt.with_name(f"{ckpt.name}.{os.getpid()}.tmp")
            torch.save(self.state_dict(), tmp)
            os.replace(tmp, ckpt)

    @property
    def scheduler(self) -> Scheduler[DDTensor]:
        """:return: The optimal-transport scheduler."""
        return self._scheduler

    def sample_p0(self, n: int, **kwargs: Any) -> tuple[DDTensor, dict[str, Any]]:
        """Samples standard Gaussian noise.

        :param n: Number of samples.
        :param kwargs: Unused.
        :return: Noise and empty kwargs.
        """
        return DDTensor(torch.randn(n, 2, device=self.device)), {}

    def forward(self, x: DDTensor, t: torch.Tensor, **kwargs: Any) -> DDTensor:
        """Predicts the velocity.

        :param x: Current points.
        :param t: Times.
        :param kwargs: Unused.
        :return: Velocities.
        """
        return DDTensor(self.model(x.data, t))
