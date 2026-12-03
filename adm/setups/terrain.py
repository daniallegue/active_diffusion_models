from typing import Any, Callable, NamedTuple, Optional
from argparse import ArgumentParser
from pathlib import Path
import os

import torch
from diffusiongym import DDTensor, BaseModel, OptimalTransportScheduler, Scheduler, Environment
from diffusiongym.utils import train_base_model
from diffusiongym.base_models.one_dim_gmm import MLP
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
import matplotlib.pyplot as plt

from .problem_setup import ProblemSetup
from adm.uncertainty import UncertaintyEstimator
from adm.utils import Batch


class TerrainSpec(NamedTuple):
    """A terrain variant; amplitude < 0 is a valley, > 0 a mountain."""

    amp: float
    sigma: float
    terraced: bool
    bridged: bool = False  # one bimodal island: the bumps sit a short gap apart, joined by a land bridge


# New variants go last, so the grid indices of running sweeps stay put
TERRAINS: dict[str, TerrainSpec] = {
    "flat": TerrainSpec(0.0, 1.0, False),
    "valley_narrow": TerrainSpec(-3.0, 0.4, False),
    "valley_wide": TerrainSpec(-3.0, 0.9, False),
    "mountain_narrow": TerrainSpec(3.0, 0.4, False),
    "mountain_wide": TerrainSpec(3.0, 0.9, False),
    "terraced_mountain": TerrainSpec(3.0, 0.6, True),
    "bimodal": TerrainSpec(0.0, 1.0, False, bridged=True),
}


class Terrain:
    """Height field h(x, y) of two island bumps at (+-c, 0) plus a Gaussian valley or mountain at the origin.

    A bridge of positive width joins the discs along y = 0 into one bimodal island; its surface is h like
    everywhere else, i.e. the saddle between the bumps.
    """

    def __init__(self, amp: float, sigma: float, terraced: bool, centre: float = 2.0,
                 radius: float = 1.0, island_height: float = 1.0, rings: int = 4, sharp: float = 80.0,
                 bridge: float = 0.0):
        """Stores the terrain parameters.

        :param amp: Amplitude of the central Gaussian.
        :param sigma: Width of the central Gaussian.
        :param terraced: Use stepped islands instead of smooth bumps.
        :param centre: Island centres at (+-centre, 0).
        :param radius: Island radius R.
        :param island_height: Island height H.
        :param rings: Number of terraces.
        :param sharp: Sharpness of the terrace steps.
        :param bridge: Width of the land bridge between the discs; 0 leaves them disconnected.
        """
        if bridge < 0 or bridge > 2 * radius:
            raise ValueError(f"bridge width must lie in [0, 2R], got {bridge}")

        self.amp, self.sigma, self.terraced = amp, sigma, terraced
        self.c, self.R, self.H = centre, radius, island_height
        self.rings, self.sharp = rings, sharp
        self.bridge = bridge

    def _island(self, x: torch.Tensor, y: torch.Tensor, cx: float) -> torch.Tensor:
        """Computes the height of one radially symmetric island.

        :param x: x coordinates.
        :param y: y coordinates.
        :param cx: x of the island centre.
        :return: Heights.
        """
        rho2 = ((x - cx) ** 2 + y**2) / self.R**2
        if not self.terraced:
            return self.H * (1.0 - rho2).clamp_min(0.0) ** 2

        rho = rho2.sqrt()
        z = torch.zeros_like(x)
        for k in range(self.rings):
            z = z + (self.H / self.rings) * torch.sigmoid(-self.sharp * (rho - (1.0 - k / self.rings)))
        return z

    def height(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Computes h(x, y).

        :param x: x coordinates.
        :param y: y coordinates.
        :return: Heights.
        """
        z = self._island(x, y, -self.c) + self._island(x, y, self.c)
        if self.amp != 0:
            z = z + self.amp * torch.exp(-(x**2 + y**2) / (2 * self.sigma**2))
        return z

    def grad(self, x: torch.Tensor, y: torch.Tensor, eps: float = 1e-4) -> tuple[torch.Tensor, torch.Tensor]:
        """Computes (dh/dx, dh/dy) by central differences.

        :param x: x coordinates.
        :param y: y coordinates.
        :param eps: Finite-difference step.
        :return: The two partial derivatives.
        """
        hx = (self.height(x + eps, y) - self.height(x - eps, y)) / (2 * eps)
        hy = (self.height(x, y + eps) - self.height(x, y - eps)) / (2 * eps)
        return hx, hy

    def closest_point(self, p: torch.Tensor, iters: int = 4) -> torch.Tensor:
        """Projects points onto the surface by Gauss-Newton from the vertical foot point.

        :param p: Points of shape (n, 3).
        :param iters: Gauss-Newton iterations.
        :return: (x, y) of the closest surface points, shape (n, 2).
        """
        u = p[:, :2].clone()
        for _ in range(iters):
            hx, hy = self.grad(u[:, 0], u[:, 1])
            r = torch.stack([u[:, 0] - p[:, 0], u[:, 1] - p[:, 1], self.height(u[:, 0], u[:, 1]) - p[:, 2]], 1)
            # J = [[1, 0], [0, 1], [hx, hy]]; solve (J^T J) du = -J^T r
            a, b, c = 1 + hx**2, hx * hy, 1 + hy**2
            gx, gy = r[:, 0] + hx * r[:, 2], r[:, 1] + hy * r[:, 2]
            det = a * c - b**2
            u = u - torch.stack([(c * gx - b * gy) / det, (a * gy - b * gx) / det], 1)
        return u

    def lift(self, u: torch.Tensor) -> torch.Tensor:
        """Lifts (x, y) onto the surface.

        :param u: Points of shape (n, 2).
        :return: Points (x, y, h(x, y)) of shape (n, 3).
        """
        return torch.stack([u[:, 0], u[:, 1], self.height(u[:, 0], u[:, 1])], 1)

    def normal(self, u: torch.Tensor) -> torch.Tensor:
        """Computes the upward unit normal of the surface.

        :param u: Points (x, y) of shape (n, 2).
        :return: Normals of shape (n, 3).
        """
        hx, hy = self.grad(u[:, 0], u[:, 1])
        n = torch.stack([-hx, -hy, torch.ones_like(hx)], 1)
        return n / n.norm(dim=1, keepdim=True)

    def brownian_motion(self, u: torch.Tensor, var: torch.Tensor, substeps: int) -> torch.Tensor:
        """Runs Brownian motion on the surface by ambient Gaussian substeps projected back onto it.

        :param u: Start points (x, y) on the surface, shape (n, 2).
        :param var: Ambient variance per coordinate of each particle's walk, shape (n,).
        :param substeps: Number of substeps.
        :return: End points (x, y), shape (n, 2).
        """
        dt = (var / substeps).sqrt()[:, None]
        for _ in range(substeps):
            u = self.closest_point(self.lift(u) + dt * torch.randn(len(u), 3, dtype=u.dtype, device=u.device))
        return u

    def on_disc(self, xy: torch.Tensor, cx: float) -> torch.Tensor:
        """Tests whether (x, y) lies on an island's disc.

        :param xy: Points with x, y in the first two columns.
        :param cx: x of the island centre.
        :return: Mask of shape (n,).
        """
        return ((xy[:, 0] - cx) ** 2 + xy[:, 1] ** 2) <= self.R**2

    def on_bridge(self, xy: torch.Tensor) -> torch.Tensor:
        """Tests whether (x, y) lies on the land bridge, which runs centre to centre so it overlaps both discs.

        :param xy: Points with x, y in the first two columns.
        :return: Mask of shape (n,); all False without a bridge.
        """
        if self.bridge <= 0:
            return torch.zeros(len(xy), dtype=torch.bool, device=xy.device)

        return (xy[:, 0].abs() <= self.c) & (xy[:, 1].abs() <= self.bridge / 2)


class TerrainIslandsProblemSetup(ProblemSetup[DDTensor]):
    """Source and target islands on a 3D terrain; valid iff on an island disc (or the bridge) and within tol of h.

    The default variants leave the islands disconnected; "bimodal" puts them `terrain_bridge_gap` apart and joins
    them by a `terrain_bridge_width` land bridge, so the valid region is one island with two bumps.
    """

    def __init__(self, args: dict[str, Any], device: Optional[torch.device] = None):
        """Reads the terrain from `terrain_*` arguments and builds or loads the base model.

        :param args: Experiment arguments.
        :param device: Device, or None for CUDA if available.
        """
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.device = device
        self.variant = args.get("terrain", "flat")
        if self.variant not in TERRAINS:
            raise ValueError(f"unknown terrain {self.variant!r}, expected one of {list(TERRAINS)}")

        spec = TERRAINS[self.variant]
        radius = args.get("terrain_radius", 1.0)
        centre, bridge = args.get("terrain_centre", 2.0), 0.0
        if spec.bridged:
            gap = args.get("terrain_bridge_gap", 0.1)
            bridge = args.get("terrain_bridge_width", 0.1)
            if gap <= 0 or bridge <= 0:
                raise ValueError(f"a bridged terrain needs positive gap and width, got {gap}, {bridge}")
            centre = radius + gap / 2

        self.terrain = Terrain(spec.amp, spec.sigma, spec.terraced, centre=centre, radius=radius, bridge=bridge)
        self.tol = args.get("terrain_tol", 0.1)
        self.dispersal = args.get("terrain_dispersal", "ambient")
        if self.dispersal not in ("ambient", "surface"):
            raise ValueError(f"unknown terrain_dispersal {self.dispersal!r}")
        self.substeps = args.get("terrain_substeps", 200)
        # Caps the surface clock like max_jump caps ambient displacements
        self.max_jump = args.get("abe_max_jump", 5.0)
        self.solve_count = args.get("terrain_solve_count", 1)

        ckpt = args.get("terrain_base_ckpt")
        self._base_model = TerrainBaseModel(
            terrain=self.terrain,
            ckpt=Path(ckpt) if ckpt is not None else None,
            device=device,
        )

    @classmethod
    def add_args(cls, parser: ArgumentParser):
        """Adds the `terrain_*` arguments.

        :param parser: Parser to extend.
        """
        parser.add_argument("--terrain", type=str, choices=list(TERRAINS), default="flat")
        parser.add_argument("--terrain_centre", type=float, default=2.0,
                            help="Islands at (+-c, 0); bridged variants set it from terrain_bridge_gap instead")
        parser.add_argument("--terrain_bridge_gap", type=float, default=0.1,
                            help="Bridge length, i.e. the gap between the discs, in bridged variants")
        parser.add_argument("--terrain_bridge_width", type=float, default=0.1,
                            help="Bridge width in bridged variants")
        parser.add_argument("--terrain_radius", type=float, default=1.0)
        parser.add_argument("--terrain_tol", type=float, default=0.1,
                            help="How far off the surface a point may be and still be valid")
        parser.add_argument("--terrain_solve_count", type=int, default=1)
        parser.add_argument("--terrain_base_ckpt", type=str, default=None)
        parser.add_argument("--terrain_dispersal", type=str, choices=["ambient", "surface"], default="ambient",
                            help="ABE's reference as a flat displacement in R^3, or as Brownian motion on the surface")
        parser.add_argument("--terrain_substeps", type=int, default=200,
                            help="Substeps of the surface Brownian motion, per dispersal")

    @property
    def base_model(self) -> BaseModel[DDTensor]:
        """:return: Flow model pre-trained on the source island."""
        return self._base_model

    def surface_gap(self, samples: DDTensor) -> torch.Tensor:
        """Computes the signed height above the terrain.

        :param samples: Samples.
        :return: z - h(x, y): positive in air, negative in rock.
        """
        p = samples.data
        return p[:, 2] - self.terrain.height(p[:, 0], p[:, 1])

    def in_source(self, samples: DDTensor) -> torch.Tensor:
        """Tests samples against the source disc, at any height.

        :param samples: Samples.
        :return: Mask of shape (n,).
        """
        return self.terrain.on_disc(samples.data, -self.terrain.c)

    def in_target_xy(self, samples: DDTensor) -> torch.Tensor:
        """Tests samples against the target disc, at any height.

        :param samples: Samples.
        :return: Mask of shape (n,).
        """
        return self.terrain.on_disc(samples.data, self.terrain.c)

    def on_surface(self, samples: DDTensor) -> torch.Tensor:
        """Tests whether samples are within tol of the surface.

        :param samples: Samples.
        :return: Mask of shape (n,).
        """
        return self.surface_gap(samples).abs() <= self.tol

    def validity(self, samples: DDTensor, kwargs: dict[str, Any]) -> torch.Tensor:
        """Tests samples for lying on an island's surface, the bridge included.

        :param samples: Samples.
        :param kwargs: Unused.
        :return: Mask of shape (n,).
        """
        footprint = self.in_source(samples) | self.in_target_xy(samples) | self.terrain.on_bridge(samples.data)
        return (footprint & self.on_surface(samples)).bool()

    def in_target(self, samples: DDTensor) -> torch.Tensor:
        """Tests samples for lying on the target island's surface.

        :param samples: Samples.
        :return: Mask of shape (n,).
        """
        return self.in_target_xy(samples) & self.on_surface(samples)

    def between(self, samples: DDTensor) -> torch.Tensor:
        """Tests whether (x, y) is in the band between the discs, at any height.

        :param samples: Samples.
        :return: Mask of shape (n,).
        """
        x, y = samples.data[:, 0], samples.data[:, 1]
        c, R = self.terrain.c, self.terrain.R
        return (x > -c + R) & (x < c - R) & (y.abs() <= R)

    def in_shortcut(self, samples: DDTensor) -> torch.Tensor:
        """Tests samples for invalid points between the islands, read by ABE's crossing diagnostics; valid bridge
        points are not shortcuts.

        :param samples: Samples.
        :return: Mask of shape (n,).
        """
        return self.between(samples) & ~self.validity(samples, {}).to(samples.data.device)

    def is_solved(self, batch: Batch[DDTensor]) -> bool:
        """Checks whether the batch has at least `solve_count` valid samples in the target.

        :param batch: Queried batch.
        :return: Whether the problem is solved.
        """
        hits = batch.valids.to(batch.samples.data.device) & self.in_target(batch.samples)
        return hits.sum().item() >= self.solve_count

    def disperse(
        self,
        env: Environment[DDTensor],
        latents: DDTensor,
        scale: float,
        noise: Callable[[int, int], torch.Tensor],
    ) -> DDTensor:
        """Disperses ambiently, or as Brownian motion on the surface run for the reference's clock.

        :param env: Environment of the current model.
        :param latents: Latents to perturb.
        :param scale: Scale of the perturbation.
        :param noise: ABE's reference sampler, carrying `clock` for the surface walk.
        :return: Perturbed latents; under "surface" they keep their signed distance to the surface.
        """
        if self.dispersal == "ambient":
            return super().disperse(env, latents, scale, noise)

        clock = getattr(noise, "clock", None)
        if clock is None:
            raise RuntimeError("surface dispersal needs ABE's reference clock (noise.clock)")

        p = latents.data.double()
        var = clock(len(p)).double().to(p.device).clamp(max=self.max_jump**2 / 2)
        u0 = self.terrain.closest_point(p)
        offset = ((p - self.terrain.lift(u0)) * self.terrain.normal(u0)).sum(1, keepdim=True)
        u1 = self.terrain.brownian_motion(u0, var, self.substeps)
        out = self.terrain.lift(u1) + offset * self.terrain.normal(u1)
        return DDTensor(out.to(latents.data.dtype))

    def progress(self, samples: DDTensor) -> torch.Tensor:
        """Computes x progress from the edge of the source (0) to the near edge of the target (1).

        :param samples: Samples.
        :return: Progress in [0, 1].
        """
        c, R = self.terrain.c, self.terrain.R
        return ((samples.data[:, 0] - (-c + R)) / max(2 * c - 2 * R, 1e-9)).clamp(0, 1)

    @property
    def feature_layer(self) -> str:
        """:return: "input", so the surrogate works on raw coordinates."""
        return "input"

    def postprocess_features(self, latents: DDTensor, feats: DDTensor) -> torch.Tensor:
        """Returns the raw coordinates as features.

        :param latents: Latents.
        :param feats: Features at the input layer.
        :return: Features of shape (n, 3).
        """
        return feats.data

    def compute_metrics(self, samples: DDTensor, kwargs: dict) -> dict[str, float]:
        """Computes validity, target coverage and where crossing mass sits relative to the terrain.

        :param samples: Model samples.
        :param kwargs: Unused.
        :return: Metrics.
        """
        valid = self.validity(samples, kwargs).to(samples.data.device)
        gap = self.surface_gap(samples)
        between = self.between(samples)
        prog = self.progress(samples)
        return {
            "frac_valid": valid.float().mean().item(),
            "frac_in_target": (valid & self.in_target(samples)).float().mean().item(),
            # Reached the target's footprint but not its surface
            "frac_target_xy": self.in_target_xy(samples).float().mean().item(),
            "frac_between": between.float().mean().item(),
            "frac_between_below": (between & (gap < -self.tol)).float().mean().item(),
            "frac_between_above": (between & (gap > self.tol)).float().mean().item(),
            "mean_abs_surface_gap": gap.abs().mean().item(),
            "source_surface_rate": (self.on_surface(samples) & self.in_source(samples)).float().sum().item()
                                   / max(self.in_source(samples).float().sum().item(), 1.0),
            "q99_progress": prog.quantile(0.99).item(),
        }

    @torch.no_grad()
    def visualize_sample(
        self,
        env: Environment[DDTensor],
        uncertainty: UncertaintyEstimator[DDTensor],
        batch: Batch[DDTensor],
    ) -> Figure:
        """Plots model samples and the batch in the (x, z) profile and (x, y) plane.

        :param env: Environment of the current model.
        :param uncertainty: Unused.
        :param batch: Queried batch.
        :return: The figure.
        """
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
        many = env.sample(2048, pbar=False).sample.data.cpu()
        data = batch.samples.data.cpu()
        valid = batch.valids.cpu()
        xs = torch.linspace(-3.6, 3.6, 400)
        axes[0].plot(xs, self.terrain.height(xs, torch.zeros_like(xs)), color="k", lw=1.5)
        axes[0].scatter(many[:, 0], many[:, 2], s=1, alpha=0.2, color="0.4")
        axes[0].scatter(data[valid][:, 0], data[valid][:, 2], s=4, label="valid")
        axes[0].scatter(data[~valid][:, 0], data[~valid][:, 2], s=4, label="invalid")
        axes[0].set_xlabel("x"); axes[0].set_ylabel("z"); axes[0].legend()
        axes[1].scatter(many[:, 0], many[:, 1], s=1, alpha=0.2, color="0.4")
        for cx in (-self.terrain.c, self.terrain.c):
            axes[1].add_patch(plt.Circle((cx, 0), self.terrain.R, fill=False, color="k"))
        if self.terrain.bridge > 0:
            w = self.terrain.bridge
            axes[1].add_patch(Rectangle((-self.terrain.c, -w / 2), 2 * self.terrain.c, w, fill=False, color="k"))
        axes[1].set_aspect("equal"); axes[1].set_xlabel("x"); axes[1].set_ylabel("y")
        fig.suptitle(f"terrain = {self.variant}")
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


class TerrainBaseModel(BaseModel[DDTensor]):
    """Flow model pre-trained on the source island's surface."""

    output_type = "velocity"

    def __init__(
        self,
        terrain: Terrain,
        ckpt: Optional[Path] = None,
        num_data: int = 2048,
        steps: int = 2500,
        device: Optional[torch.device] = None,
    ):
        """Loads the model from ckpt, or trains it on uniform disc points lifted to h and caches it.

        :param terrain: The terrain.
        :param ckpt: Checkpoint cache, or None to always train.
        :param num_data: Number of training points.
        :param steps: Training steps.
        :param device: Device.
        """
        super().__init__(device)
        device = self.device

        self._scheduler = OptimalTransportScheduler()
        self.model = MLP(3, 3).to(device)

        if ckpt is not None and ckpt.exists():
            self.load_state_dict(torch.load(ckpt, map_location=device))
            return

        r = terrain.R * torch.rand(num_data).sqrt()
        th = 2 * torch.pi * torch.rand(num_data)
        x, y = -terrain.c + r * torch.cos(th), r * torch.sin(th)
        data = torch.stack([x, y, terrain.height(x, y)], dim=-1)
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
        return DDTensor(torch.randn(n, 3, device=self.device)), {}

    def forward(self, x: DDTensor, t: torch.Tensor, **kwargs: Any) -> DDTensor:
        """Predicts the velocity.

        :param x: Current points.
        :param t: Times.
        :param kwargs: Unused.
        :return: Velocities.
        """
        return DDTensor(self.model(x.data, t))
