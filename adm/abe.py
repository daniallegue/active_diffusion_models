from typing import Any, Callable, Literal, Optional
from dataclasses import dataclass, replace
import argparse
import copy
import math

import torch
import torch.nn.functional as F
from diffusiongym import D, DDTensor, DummyReward, BaseModel, Environment, Sample, construct_env
from diffusiongym.utils import train_base_model, dict_to_device
from diffusiongym.base_models.one_dim_gmm import MLP

from .certified import CertifiedSet
from .ctmc import (
    CLOCKS, CTMCDisperser, CTMCReference, TwistNet, fit_twist, make_clock, per_particle, positive_stable,
)
from .explore import ExploreLoop, build_loop, build_parser
from .path_cost import (
    OracleStateCost, bridge_points, path_log_weight, per_step_scale, simulate_path,
    surrogate_state_cost, tilt_weights_with_offset,
)
from .utils import Batch, write_video


# Anchor cells expecting fewer hits than this among the certification samples carry no floor
MIN_CELL_HITS = 10


# Per-round metrics kept in the summary when the problem defines a shortcut region
HISTORY_KEYS = (
    "mu_band", "mu_band_A", "mu_cross_A", "mu_A", "pool_band", "pool_cross", "pool_left", "band_known",
    "path_alive", "path_cost", "beta", "ess", "ess_alive", "query_valid", "query_A", "query_A_cross",
    "query_A_dirty", "lineage_alive", "repriced_mass",
)


@dataclass(frozen=True)
class ABEConfig:
    """Hyperparameters of ABE; CLI flags are the field names prefixed with `abe_`."""

    # Reference process Q and dispersal
    step_size: float = 0.05          # eps, diffusion coefficient of Q
    disperse_time: float = 1.0       # tau_t, time the pool is simulated under Q
    reference: Literal["gaussian", "student", "levy", "poisson", "ctmc"] = "gaussian"  # "ctmc" jumps categorical fields
    reference_df: float = 2.0        # degrees of freedom of "student"
    reference_alpha: float = 1.5     # stability index of "levy", in (0, 2]
    disperse_steps: int = 1          # increments of the dispersal; 1 is a single displacement
    jump_rate: float = 0.2           # Poisson rate of jumps per unit time of "poisson"
    jump_scale: float = 1.0          # std of each jump of "poisson"
    max_jump: float = 5.0            # cap on the norm of a dispersal step, for heavy tails

    # Feynman-Kac state cost V along the dispersal; needs disperse_steps > 1
    state_cost: Literal["none", "surrogate", "oracle"] = "none"  # "oracle" is a diagnostic upper bound
    state_cost_form: Literal["surprise", "excess"] = "surprise"  # -log P(valid), or its excess over the prior
    state_cost_weight: float = 1.0   # weight on -log P(valid)
    state_cost_hard: bool = False    # also kill paths that cross mu + lambda sigma < 0
    lineage: bool = False            # re-price each positive's ancestral paths under the current cost

    # CTMC reference
    ctmc_clock: Literal["gaussian", "levy", "student", "poisson"] = "gaussian"  # see ctmc.make_clock
    ctmc_topology: Literal["none", "heat"] = "none"  # "heat" smooths per-atom/bond clocks over the molecule
    ctmc_heat_time: float = 1.0      # s of the heat kernels exp(-s L)

    # Twist of the CTMC reference, a learned proposal with an exact correction
    twist: bool = False
    twist_steps: int = 200           # log-variance steps per round
    twist_batch_size: int = 256      # paths per step
    twist_lr: float = 1e-3
    twist_hidden: int = 64
    twist_layers: int = 3

    # Dispersal from the frontier of verified positives (App B.1)
    frontier_frac: float = 0.5       # fraction of the pool that starts at the frontier instead of mu_theta
    frontier_size: int = 32          # k, |Phi_t|; 0 takes every positive, as before Definition A.11
    anchor_budget: int = 8           # k_a, persistent anchors L_t in the frontier
    sep_radius: float = 0.25         # R_sep, minimum distance in Z between two anchors

    # Surrogate and tilt
    feasibility_weight: float = 0.25 # lambda, x is feasible iff mu(x) + lambda sigma(x) >= 0
    tilt: float = 5.0                # beta, the realised beta_t is lower when the ESS floor binds
    ess_min: float = 0.1             # floor on ESS(w) / N, a safeguard outside Algorithm 1
    ess_over_alive: bool = False     # ESS as a fraction of the alive paths instead of N

    # Certified set S_t (Definition A.5)
    cert_lipschitz: float = 5.0      # L
    cert_conf: float = 1.0           # c_t

    # Exploration target and the bridge update
    pool_size: int = 1024            # N
    smooth_bandwidth: float = 0.02   # the kernel K: bandwidth h, or its floor when kernel_scale > 0
    kernel_scale: float = 0.5        # K: h = scale * median NN spacing of the pool, at least smooth_bandwidth; 0 fixes h
    bridge: Literal["cfm", "none"] = "cfm"  # "cfm" fits a flow from mu_theta to mu*_t and distills its endpoints
    bridge_steps: int = 500
    bridge_batch_size: int = 256
    bridge_lr: float = 1e-3

    # Query selection (App B.2)
    selection: Literal["sample", "greedy"] = "sample"  # B - 1 drawn from the weighted pool, or a diverse greedy batch
    query_budget: int = 16           # B, incl. the reserved query z_unc once S_t is non-empty
    proposal_size: int = 256         # "greedy": B', pool draws the batch is picked from
    exclusion_radius: float = 0.05   # "greedy": delta; also thins the certified set without a grid
    select_path_weight: bool = False # "greedy": rank by beta sigma + log w instead of sigma

    # Anchored target q_t = (1 - alpha) A_t + alpha mu*_t, A_t = omega A + (1 - omega) A_t^+ (Eq. 9, App B.3)
    archive_weight: float = 0.5      # omega; < 0 anchors to the current model mu_theta_t instead, as an ablation
    archive_size: int = 1024         # samples of mu_theta_0 whose valid ones form A

    # Bridge update (line 7)
    safety_weight: float = 0.1       # lambda_s, x is confidently valid iff mu(x) - lambda_s sigma(x) >= 0
    trust: Literal["penalty", "mixture"] = "mixture"  # flow matching on q_t, or q_t plus an adaptive Girsanov KL penalty
    trust_radius: float = 0.1        # rho, alpha = 1 - exp(-rho)
    trust_coef: float = 1.0          # mu, initial weight of "penalty", adapted to hit rho
    distill_size: int = 1024
    distill_check_every: int = 50    # 0 skips measuring the path KL of the update
    trust_samples: int = 256         # paths for the Girsanov KL estimate
    mixture_teacher: bool = True     # archive_weight < 0: regress the anchor onto the frozen old model, not its samples
    mixture_resample: bool = True    # "mixture": fresh draws from q_t every batch instead of a fixed sample
    mixture_ess_ref: float = 64.0    # alpha_eff = alpha min(1, ESS / ref); 0 keeps alpha

    # Acceptance of the update (App B.4)
    accept: Literal["certify", "kl"] = "certify"  # floors fixed at t = 0, or the path KL against tol * rho
    mixture_backtrack: int = 3       # halvings eta in {1/2, 1/4, ...} of the step theta_t -> theta' before retaining theta_t
    mixture_kl_tol: float = 1.5      # "kl": backtrack while the measured path KL exceeds tol * rho
    certify_samples: int = 256       # fresh samples of mu_theta' per check
    floor_valid: float = 0.5         # floor on basic validity, as a fraction of its lower bound at t = 0
    floor_cells: float = 0.25        # floor on the mass of every anchor cell, as a fraction of its lower bound at t = 0
    anchor_cells: int = 8            # cells, balls around random points of the archive A
    certify_z: float = 2.0           # z of the Wilson lower confidence bounds

    # Diagnostics
    diagnostic_substeps: int = 8     # Brownian bridge points between states for crossing diagnostics

    def __post_init__(self):
        """Validates the combination of options."""
        if self.select_path_weight and self.selection != "greedy":
            raise ValueError("select_path_weight ranks the greedy batch and needs selection='greedy'")

        if self.anchor_budget < 0 or (self.frontier_size > 0 and self.anchor_budget > self.frontier_size):
            raise ValueError(f"anchor_budget ({self.anchor_budget}) must be in [0, frontier_size={self.frontier_size}]")

        if self.frontier_size < 0:
            raise ValueError(f"frontier_size must be non-negative, got {self.frontier_size}")

        if self.cert_lipschitz <= 0:
            raise ValueError(f"cert_lipschitz must be positive, got {self.cert_lipschitz}")

        if self.archive_weight > 1:
            raise ValueError(f"archive_weight must be at most 1, got {self.archive_weight}")

        if not (0 <= self.floor_valid <= 1 and 0 <= self.floor_cells <= 1):
            raise ValueError("floor_valid and floor_cells are fractions of the t = 0 values, in [0, 1]")

        if self.accept == "certify" and (self.certify_samples < 1 or self.anchor_cells < 1):
            raise ValueError("accept='certify' needs certify_samples >= 1 and anchor_cells >= 1")

        if self.query_budget < 1:
            raise ValueError(f"query_budget must be at least 1, got {self.query_budget}")

        if not (0 < self.step_size < 1):
            raise ValueError(f"step_size must be in (0, 1), got {self.step_size}")

        if self.trust == "mixture" and self.trust_radius <= 0:
            raise ValueError(f"the mixture trust region needs trust_radius > 0, got {self.trust_radius}")

        if self.mixture_kl_tol <= 0:
            raise ValueError(f"mixture_kl_tol must be positive, got {self.mixture_kl_tol}")

        if self.disperse_steps < 1:
            raise ValueError(f"disperse_steps must be at least 1, got {self.disperse_steps}")

        if self.state_cost != "none" and self.disperse_steps == 1:
            raise ValueError(
                "a state cost needs disperse_steps > 1: a single displacement has no intermediate "
                "states to charge, and the feasibility mask already covers the endpoints"
            )

        if self.ctmc_clock != "gaussian" and self.reference != "ctmc":
            raise ValueError(f"ctmc_clock={self.ctmc_clock!r} only acts on reference='ctmc'")

        if self.ctmc_topology != "none" and self.reference != "ctmc":
            raise ValueError(f"ctmc_topology={self.ctmc_topology!r} only acts on reference='ctmc'")

        if self.ctmc_heat_time < 0:
            raise ValueError(f"ctmc_heat_time must be non-negative, got {self.ctmc_heat_time}")

        if self.twist and self.reference != "ctmc":
            raise ValueError("the twist is a proposal for the CTMC reference and needs reference='ctmc'")

        if self.twist and self.lineage:
            raise ValueError(
                "lineage re-prices ancestral paths by -int V alone, which would drop the twist's "
                "correction from every positive's weight"
            )

        if not (0 <= self.frontier_frac <= 1):
            raise ValueError(f"frontier_frac must be in [0, 1], got {self.frontier_frac}")

        if not (0 < self.ess_min <= 1):
            raise ValueError(f"ess_min must be in (0, 1], got {self.ess_min}")

        if self.selection == "greedy" and self.query_budget > self.proposal_size:
            raise ValueError(f"query_budget ({self.query_budget}) cannot exceed proposal_size ({self.proposal_size})")

    @property
    def mixture_alpha(self) -> float:
        """:return: Bridge weight alpha = 1 - exp(-rho), so KL(mu_theta || mixture target) <= rho."""
        return 1.0 - math.exp(-self.trust_radius)

    @staticmethod
    def construct_from_args(args: argparse.Namespace | dict) -> "ABEConfig":
        """Builds the config from the `abe_`-prefixed CLI arguments.

        :param args: Parsed arguments or their dict.
        :return: The config.
        """
        if isinstance(args, argparse.Namespace):
            args = vars(args)

        config_fields = set(ABEConfig.__dataclass_fields__)
        clean_kwargs = {k[4:]: v for k, v in args.items() if k.startswith("abe_") and k[4:] in config_fields}
        return ABEConfig(**clean_kwargs)


class ABELoop(ExploreLoop[D]):
    """Active Bridge Expansion on any latent type D; the problem setup supplies representation-specific ops."""

    def __init__(self, *args: Any, abe_config: ABEConfig, **kwargs: Any):
        """Sets up the loop; non-tensor latents fall back to bridge="none".

        :param args: Arguments of ExploreLoop.
        :param abe_config: ABE hyperparameters.
        :param kwargs: Keyword arguments of ExploreLoop.
        """
        super().__init__(*args, **kwargs)
        self.abe = abe_config

        x, sample_kwargs = self.base_model.sample_p0(1)
        if len(sample_kwargs) > 0:
            raise ValueError("ABE only supports unconditional problem setups")

        if self.abe.bridge != "none" and not isinstance(x, DDTensor):
            self.logger.warning(f"the {self.abe.bridge} bridge requires DDTensor latents, got {type(x).__name__}; using bridge='none'")
            self.abe = replace(self.abe, bridge="none")

        self._surrogate_fitted = False

        # Per positive, in the order of `positives`: the positive whose frontier particle found it
        # (-1 for a model sample), and the recorded paths as (indices, states) chunks
        self._lineage_parent: list[int] = []
        self._lineage_paths: list[tuple[torch.Tensor, list]] = []

        # Oracle crossing diagnostics, on problems with a shortcut region; a positive is clean if
        # neither its path nor any ancestor's passed through it
        self._diagnose = isinstance(x, DDTensor) and hasattr(self.problem, "in_shortcut")
        self._diag_gen = torch.Generator().manual_seed(torch.initial_seed() % 2**63)
        self._pos_clean: list[bool] = []
        self.trust_coef = self.abe.trust_coef

        # The CTMC reference is frozen at the first dispersal, to the pretrained model's marginals
        self.ctmc_reference: Optional[CTMCReference] = None
        self.twist: Optional[TwistNet] = None
        self._ctmc_paths: Optional[tuple[Any, torch.Tensor]] = None  # (record, -int V) of the last dispersal
        if self.abe.reference == "ctmc" and self.abe.twist:
            num_classes, _ = self.problem.categorical_fields()
            self.twist = TwistNet(num_classes, self.abe.twist_hidden, self.abe.twist_layers).to(self.device).eval()
            self.twist_opt = torch.optim.Adam(self.twist.parameters(), lr=self.abe.twist_lr)

        if isinstance(x, DDTensor):
            self.latent_shape = x.data.shape[1:]

        if self.abe.bridge != "none":
            dim = x.data[0].numel()
            self.bridge = MLP(dim, dim).to(self.base_model.device)
            self.bridge_opt = torch.optim.Adam(self.bridge.parameters(), lr=self.abe.bridge_lr)

        self._check_phi(x)

        # Persistent frontier anchors L_t, as indices into the positives in arrival order (Definition A.11)
        self._anchors: list[int] = []
        self._anchor_feats: Optional[torch.Tensor] = None

        # Certified set S_t (Definition A.5)
        grid = self.problem.certify_grid()
        self.certified: CertifiedSet[D] = CertifiedSet(
            self.abe.cert_lipschitz,
            self.abe.cert_conf,
            self.features,
            self.distance,
            take,
            cat,
            grid=grid.to(self.device) if grid is not None else None,
            thin_radius=self.abe.exclusion_radius,
        )

        # Frozen archive A, its anchor cells, and the acceptance floors, all fixed at t = 0 (line 1, App B.4)
        self._archive: Optional[D] = None
        self._cell_centres: Optional[torch.Tensor] = None
        self._cell_radius = 0.0
        self._floor_valid = 0.0
        self._floor_cells: Optional[torch.Tensor] = None

        # ABE has different phases than ActFlow, so the timings header is rewritten
        self.timing_heads = [
            "iteration", "eval", "archive", "disperse", "select", "query", "visualize", "uncertainty_update",
            "certified", "bridge", "finetune", "accept", "checkpoint",
        ]
        with open(self.timing_path, "w", newline="") as f:
            f.write(",".join(self.timing_heads) + "\n")

    @property
    def device(self) -> torch.device:
        """:return: Device of the flow model."""
        return self.base_model.device

    def _flat(self, x: DDTensor) -> torch.Tensor:
        """Flattens tensor latents.

        :param x: Latents.
        :return: Tensor of shape (n, d).
        """
        return x.data.flatten(1)

    def _unflat(self, x: torch.Tensor) -> DDTensor:
        """Restores the latent shape.

        :param x: Tensor of shape (n, d).
        :return: Latents.
        """
        return DDTensor(x.reshape(-1, *self.latent_shape))

    def _ft_optimizer(self) -> torch.optim.Optimizer:
        """:return: A fresh AdamW optimizer over the flow model for distillation."""
        return torch.optim.AdamW(
            self.base_model.parameters(),
            lr=self.config.ft_lr,
            weight_decay=self.config.ft_weight_decay,
        )

    @torch.no_grad()
    def sample_model(self, n: int) -> D:
        """Samples latents from the current flow model mu_theta.

        :param n: Number of samples.
        :return: Latents.
        """
        if n == 0:
            return take(self.sample_model(1), torch.arange(0))

        sample = self.env.batch_sample(n, self.config.sample_batch_size)
        return self.problem.postprocess_latents(Batch.from_sample(sample)).to(self.device)

    @torch.no_grad()
    def _check_phi(self, x: D):
        """Asserts phi = id where the problem claims it, so dispersing in X is dispersing in Z (line 4).

        :param x: Latents to check on.
        """
        if not self.problem.phi_is_identity:
            self.logger.warning(
                "phi is not the identity here: ABE disperses in X and only scores in Z = phi(X), "
                "which Algorithm 1 does not describe"
            )
            return

        if not isinstance(x, DDTensor):
            raise TypeError(f"phi = id needs tensor latents, got {type(x).__name__}")

        flat = self._flat(x).to(self.device)
        for name, feats in (("distance", self.features(x)), ("surrogate", self.uncertainty._get_feats(x))):
            if feats.shape != flat.shape or not torch.allclose(feats.to(self.device), flat):
                raise AssertionError(f"{type(self.problem).__name__} claims phi = id, but its {name} features differ from the latents")

    def basic_valid(self, x: D) -> torch.Tensor:
        """:return: The problem's cheap validity of latents, shape (n,)."""
        return self.problem.basic_validity(self.base_model.postprocess(x), {}).to(self.device).bool()

    @torch.no_grad()
    def init_archive(self) -> dict[str, float]:
        """Freezes the archive A of valid mu_theta_0 samples, its anchor cells, and the acceptance floors (line 1).

        :return: Diagnostics.
        """
        cfg = self.abe
        s0 = self.sample_model(cfg.archive_size)
        valid = self.problem.validity(self.base_model.postprocess(s0), {}).to(self.device).bool()
        self._archive = take(s0, valid.nonzero().squeeze(1))
        info = {"archive_size": float(len(self._archive)), "archive_valid": valid.float().mean().item()}
        if len(self._archive) == 0:
            self.logger.warning("no valid sample of mu_theta_0 for the archive: A_t falls back to A_t^+")

        if cfg.accept != "certify":
            return info

        # Floors on the lower bounds at t = 0, from the same mu_theta_0 sample, so theta_0 itself clears them;
        # cells are balls around archive points drawn at random, i.e., by density, that together cover A
        n0 = len(s0)
        self._floor_valid = cfg.floor_valid * wilson_lower(self.basic_valid(s0).float().mean().item(), n0, cfg.certify_z)
        if len(self._archive) > 0:
            feats = self.features(self._archive)
            centres = torch.randperm(len(feats), device=feats.device)[:cfg.anchor_cells]
            self._cell_centres = feats[centres]
            self._cell_radius = self.distance(feats, self._cell_centres).min(1).values.max().item()
            mass0 = self.cell_mass(self.features(s0))
            self._floor_cells = cfg.floor_cells * wilson_lower(mass0, n0, cfg.certify_z)
            # A lower bound from certify_samples draws cannot resolve a cell expecting few hits: it gets no floor
            self._floor_cells[mass0 * cfg.certify_samples < MIN_CELL_HITS] = 0.0
            info["cells_tested"] = float((self._floor_cells > 0).sum())

        info["floor_valid"] = self._floor_valid
        return info

    def cell_mass(self, feats: torch.Tensor) -> torch.Tensor:
        """Measures the share of points in each anchor cell.

        :param feats: Features of the points, shape (n, f).
        :return: Mass per cell, shape (cells,); points beyond every cell count for none.
        """
        d, nearest = self.distance(feats, self._cell_centres).min(1)
        inside = d <= self._cell_radius
        counts = torch.zeros(len(self._cell_centres), device=feats.device)
        counts.scatter_add_(0, nearest[inside], torch.ones(int(inside.sum()), device=feats.device))
        return counts / max(1, len(feats))

    @torch.no_grad()
    def certify_update(self) -> tuple[bool, dict[str, float]]:
        """Checks the current model against the floors fixed at t = 0 (App B.4).

        Lower confidence bounds on basic validity and on the mass of every anchor cell, from fresh samples.

        :return: Whether every bound clears its floor, and diagnostics.
        """
        cfg = self.abe
        x = self.sample_model(cfg.certify_samples)
        n = len(x)
        valid = self.basic_valid(x).float().mean().item()
        ok = wilson_lower(valid, n, cfg.certify_z) >= self._floor_valid
        info = {"cert_valid": valid}
        if self._cell_centres is not None:
            lcb = wilson_lower(self.cell_mass(self.features(x)), n, cfg.certify_z)
            cells_ok = lcb >= self._floor_cells
            ok = ok and bool(cells_ok.all())
            info["cert_cells_ok"] = cells_ok.float().mean().item()

        return ok, info

    @torch.no_grad()
    def kernel_bandwidth(self, points: D) -> float:
        """Bandwidth h of the one smoothing kernel K, used by every smoothed draw of the update (App B.3).

        :param points: Particles K smooths, e.g., the weighted pool.
        :return: kernel_scale times their median nearest-neighbour distance, at least smooth_bandwidth.
        """
        h = self.abe.smooth_bandwidth
        if self.abe.kernel_scale <= 0 or not isinstance(points, DDTensor) or len(points) < 2:
            return h

        x = self._flat(points)
        if len(x) > 2048:
            x = x[torch.randperm(len(x), device=x.device)[:2048]]
        d = torch.cdist(x, x)
        d.fill_diagonal_(float("inf"))
        return max(h, self.abe.kernel_scale * d.min(1).values.median().item())

    def smooth(self, x: D, h: float) -> D:
        """Draws from x * K.

        :param x: Points.
        :param h: Bandwidth of K.
        :return: Smoothed points.
        """
        return self.disperse(x, h, reference="gaussian")

    def disperse(self, x: D, scale: float, reference: Optional[str] = None, cfg: Optional[ABEConfig] = None) -> D:
        """Displaces latents once under the reference Q (line 4), as the problem setup defines.

        :param x: Latents.
        :param scale: Scale of the displacement.
        :param reference: Overrides cfg.reference.
        :param cfg: Overrides the config for this increment, e.g., a thinned Poisson rate.
        :return: Displaced latents.
        """
        if len(x) == 0 or scale <= 0:
            return x

        ref_cfg = cfg if cfg is not None else self.abe

        def noise(n: int, d: int) -> torch.Tensor:
            return sample_reference(n, d, scale, ref_cfg, self.device, reference)

        # Setups that run the reference's clock on their own geometry, e.g., Brownian motion on a
        # surface, read the reference and its random variance off `noise`
        noise.reference = reference or ref_cfg.reference  # type: ignore[attr-defined]
        noise.clock = lambda n: sample_clock(n, scale, ref_cfg, self.device, reference)  # type: ignore[attr-defined]
        return self.problem.disperse(self.env, x, scale, noise)

    def state_cost(self, has_data: bool) -> Optional[Any]:
        """Builds the state cost V of line 4.

        :param has_data: Whether any labels exist yet.
        :return: The cost, or None if there is none or the surrogate is not fitted.
        """
        if self.abe.state_cost == "oracle":
            return OracleStateCost(
                lambda x: self.problem.validity(self.base_model.postprocess(x), {}),
                self.abe.state_cost_weight,
                self.abe.state_cost_hard,
                self.device,
            )

        if self.abe.state_cost == "none" or not has_data or self.config.no_uncertainty:
            return None

        if not self._surrogate_fitted:
            return None

        return surrogate_state_cost(
            self.uncertainty.mean_and_uncertainty,
            self.abe.state_cost_weight,
            self.abe.state_cost_hard,
            self.abe.feasibility_weight,
            self.device,
            form=self.abe.state_cost_form,
        )

    def disperse_path(
        self, x: D, scale: float, has_data: bool, monitor: Optional[Callable[[int, D], None]] = None,
    ) -> tuple[D, torch.Tensor, dict[str, float]]:
        """Simulates the dispersal of line 4 as a path with its Feynman-Kac log weight.

        :param x: Start latents.
        :param scale: Scale of the whole dispersal.
        :param has_data: Whether any labels exist yet.
        :param monitor: Called as monitor(k, state) on every state.
        :return: Endpoints, log weights (incl. any twist correction), and diagnostics.
        """
        if self.abe.reference == "ctmc":
            return self.disperse_ctmc_path(x, has_data, monitor)

        return simulate_path(
            x,
            scale,
            self.abe.disperse_steps,
            lambda y, s, c: self.disperse(y, s, cfg=c),
            self.abe,
            self.state_cost(has_data),
            self.device,
            monitor,
        )

    def disperse_ctmc_path(
        self, x: D, has_data: bool, monitor: Optional[Callable[[int, D], None]] = None,
    ) -> tuple[D, torch.Tensor, dict[str, float]]:
        """Simulates the dispersal under the CTMC reference and keeps the paths for the twist.

        :param x: Start latents.
        :param has_data: Whether any labels exist yet.
        :param monitor: Called as monitor(k, state) on every state.
        :return: Endpoints, log weights plus twist correction, and diagnostics.
        """
        if self.ctmc_reference is None:
            num_classes, rates = self.problem.categorical_fields()
            pis = CTMCReference.marginals(self.problem.encode_categorical(x), num_classes)
            self.ctmc_reference = CTMCReference(rates, pis, self.device)
            self.logger.info("froze the CTMC reference: " + "; ".join(
                f"field {f} rate {r:g} pi {[round(v, 3) for v in self.ctmc_reference.pi[f, :k].tolist()]}"
                for f, (k, r) in enumerate(zip(num_classes, rates))
            ))

        # A Gaussian jump of std jump_scale is Brownian motion run for jump_scale^2 / step_size
        cfg = self.abe
        dt = cfg.disperse_time / cfg.disperse_steps
        clock = make_clock(
            cfg.ctmc_clock, dt, cfg.reference_alpha, cfg.reference_df, cfg.jump_rate, cfg.jump_scale ** 2 / cfg.step_size,
        )
        disperser = CTMCDisperser(
            self.ctmc_reference,
            self.problem.encode_categorical,
            self.problem.decode_categorical,
            cfg.disperse_steps,
            cfg.disperse_time,
            self.twist,
            clock,
            cfg.ctmc_clock,
            self.heat_clock_map if cfg.ctmc_topology == "heat" else None,
        )
        end, fk_log_w, info = simulate_path(
            x, 1.0, cfg.disperse_steps, disperser, cfg, self.state_cost(has_data), self.device, monitor,
        )
        self._ctmc_paths = (disperser.record, fk_log_w)

        log_ratio = disperser.log_ratio if disperser.log_ratio is not None else torch.zeros_like(fk_log_w)
        log_ratio = log_ratio.to(fk_log_w.device)
        info["twist_log_ratio_std"] = log_ratio.std().item() if len(log_ratio) > 1 else 0.0
        if disperser.record is not None and len(disperser.record.clocks) > 0:
            # Clock tail reach: share of particles with a coordinate run > 4x nominal, and changes per particle
            record = disperser.record
            owner, n = record.state.owner, len(record.state)
            total_clock = torch.stack(record.clocks).sum(0)
            longest = torch.zeros(n, device=total_clock.device).scatter_reduce(0, owner, total_clock, "amax", include_self=False)
            changed = per_particle((record.tokens[0] != record.tokens[-1]).float(), owner, n)
            info["clock_long"] = (longest > 4 * cfg.disperse_time).float().mean().item()
            info["ctmc_changed"] = changed.mean().item()
            info["ctmc_changed_max"] = changed.max().item()
        return end, fk_log_w + log_ratio, info

    def heat_clock_map(self, state: Any) -> Any:
        """Builds the problem's heat-kernel clock map.

        :param state: Categorical state.
        :return: The ClockMap.
        """
        return self.problem.heat_clock_map(state, self.abe.ctmc_heat_time)

    def fit_twist_on_pool(self, pool_score: torch.Tensor, beta: float, feasible: torch.Tensor) -> dict[str, float]:
        """Fits the twist on this round's paths towards the target -int V + beta alpha.

        :param pool_score: Acquisition score of the pool.
        :param beta: Tilt used for the pool.
        :param feasible: Feasibility mask of the pool.
        :return: The twist loss, or nothing without a twist.
        """
        if self.twist is None or self._ctmc_paths is None:
            return {}

        record, fk_log_w = self._ctmc_paths
        self._ctmc_paths = None
        base = (fk_log_w + beta * pool_score).masked_fill(~feasible, float("-inf"))
        loss = fit_twist(
            self.twist, self.twist_opt, self.ctmc_reference, record, base,
            self.abe.twist_steps, self.abe.twist_batch_size,
        )
        return {"twist_loss": loss}

    @torch.no_grad()
    def features(self, x: D) -> torch.Tensor:
        """Computes distance features, from the problem setup or else the uncertainty estimator.

        :param x: Latents.
        :return: Features of shape (n, f).
        """
        if len(x) == 0:
            return torch.zeros(0, 0, device=self.device)

        feats = self.problem.distance_features(x)
        if feats is None:
            feats = self.uncertainty._get_feats(x)

        return feats.to(self.device)

    def distance(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Computes pairwise distances under the problem's metric.

        :param a: Features of shape (n, f).
        :param b: Features of shape (m, f).
        :return: Distances of shape (n, m).
        """
        return self.problem.distance(a, b)

    @torch.no_grad()
    def acquisition(self, x: D, has_data: bool) -> tuple[torch.Tensor, torch.Tensor]:
        """Computes the acquisition score sigma(x) and the feasibility mask mu + lambda sigma >= 0.

        :param x: Latents.
        :param has_data: Whether any labels exist yet; without, scores are zero.
        :return: Scores and feasibility mask of shape (n,).
        """
        if not has_data or self.config.no_uncertainty:
            return torch.zeros(len(x), device=self.device), torch.ones(len(x), dtype=torch.bool, device=self.device)

        mean, uncert = self.uncertainty.mean_and_uncertainty(x)
        mean, uncert = mean.to(self.device), uncert.to(self.device)
        return uncert, mean + self.abe.feasibility_weight * uncert >= 0

    @torch.no_grad()
    def confidently_valid(self, x: D) -> torch.Tensor:
        """Applies the lower-confidence-bound rule mu - lambda_s sigma >= 0.

        :param x: Latents.
        :return: Mask of shape (n,); all False without a fitted surrogate.
        """
        if len(x) == 0 or not self._surrogate_fitted:
            return torch.zeros(len(x), dtype=torch.bool, device=self.device)

        mean, uncert = self.uncertainty.mean_and_uncertainty(x)
        return (mean - self.abe.safety_weight * uncert >= 0).to(self.device)

    def update_uncertainty_estimator(self, batches: list[Batch[D]]):
        """Fits the surrogate on validity labels centred to +-0.5, so the GP's zero prior means "unknown".

        :param batches: All queried batches so far.
        """
        self._surrogate_fitted = True
        self.uncertainty.set_data(
            [b.latents for b in batches],
            [b.valids.float() - 0.5 for b in batches],
            [b.kwargs for b in batches],
            standardize=False,
        )

    def positives(self, batches: list[Batch[D]]) -> D:
        """Collects all verified positives D^+.

        :param batches: All queried batches so far.
        :return: Latents of the valid queries.
        """
        return cat([take(b.latents, b.valids.nonzero().squeeze(1)) for b in batches]).to(self.device)

    def fit_bridge(self, source: D, target: D, target_weights: torch.Tensor, h: float) -> float:
        """Fits the flow-matching bridge from source to the target smoothed by K (line 7).

        :param source: Model samples.
        :param target: Target particles.
        :param target_weights: Normalised weights of the target.
        :param h: Bandwidth of K.
        :return: Mean training loss.
        """
        if self.abe.bridge == "none":
            return 0.0

        source, target = self._flat(source), self._flat(target)  # type: ignore
        bs = self.abe.bridge_batch_size
        loss_sum = 0.0

        self.bridge.train()
        for _ in range(self.abe.bridge_steps):
            # Straight paths between independently coupled pairs
            x0 = source[torch.randint(len(source), (bs,), device=self.device)]
            x1 = target[torch.multinomial(target_weights, bs, replacement=True)]
            x1 = x1 + h * torch.randn_like(x1)
            t = torch.rand(bs, 1, device=self.device)
            xt = (1 - t) * x0 + t * x1

            loss = F.mse_loss(self.bridge(xt, t.squeeze(1)), x1 - x0)
            self.bridge_opt.zero_grad()
            loss.backward()
            self.bridge_opt.step()
            loss_sum += loss.item()

        self.bridge.eval()
        return loss_sum / max(1, self.abe.bridge_steps)

    @torch.no_grad()
    def simulate_bridge(self, x0: DDTensor) -> DDTensor:
        """Integrates the fitted bridge ODE from t = 0 to 1 with Euler steps.

        :param x0: Start latents.
        :return: Bridge endpoints.
        """
        num_steps = self.config.num_steps
        dt = 1.0 / num_steps

        x = self._flat(x0).clone()
        for k in range(num_steps):
            t = torch.full((len(x),), k * dt, device=self.device)
            x = x + dt * self.bridge(x, t)

        return self._unflat(x)

    def lineage_log_weight(self, has_data: bool) -> Optional[torch.Tensor]:
        """Computes each positive's Feynman-Kac log weight over its whole ancestry under the current cost.

        :param has_data: Whether any labels exist yet.
        :return: Log weights per positive, or None without lineage.
        """
        # Model samples start a lineage clean, since the flow model keeps no record of its paths
        if not self.abe.lineage or len(self._lineage_parent) == 0:
            return None

        n = len(self._lineage_parent)
        own = torch.zeros(n, device=self.device)
        cost = self.state_cost(has_data)
        if cost is not None:
            for idx, states in self._lineage_paths:
                own[idx] = path_log_weight(states, cost, self.device)

        total = own.tolist()
        for j, parent in enumerate(self._lineage_parent):
            if parent >= 0:
                total[j] += total[parent]

        return torch.tensor(total, device=self.device)

    @torch.no_grad()
    def crossings(self, states: list, step_scale: float) -> tuple[torch.Tensor, torch.Tensor]:
        """Checks recorded paths, densified with Brownian bridge points, against the oracle.

        :param states: states[k] is state k of every path.
        :param step_scale: Per-increment scale of the bridge points.
        :return: Whether each path enters the shortcut region, and whether it leaves the valid set.
        """
        m = self.abe.diagnostic_substeps if self.abe.reference == "gaussian" else 0
        pts = [self._flat(x) for x in states]
        checks = list(pts)
        for a, b in zip(pts[:-1], pts[1:]):
            if m > 0:
                checks.extend(bridge_points(a, b, step_scale, m, self._diag_gen).unbind(0))

        band = torch.zeros(len(pts[0]), dtype=torch.bool, device=self.device)
        left = torch.zeros_like(band)
        for x in checks:
            samples = self.base_model.postprocess(self._unflat(x))
            band |= self.problem.in_shortcut(samples).to(self.device)
            left |= ~self.problem.validity(samples, {}).to(self.device).bool()

        return band, left

    def anchor_sampler(self, source: D, positives: D, h: float) -> tuple[Callable[[int], D], bool]:
        """Builds A_t = omega A + (1 - omega) A_t^+, with A_t^+ the positives D_{t+1}^+ smoothed by K (Eq. 9).

        :param source: Samples of the current model, the anchor of the archive_weight < 0 ablation.
        :param positives: D_{t+1}^+.
        :param h: Bandwidth of K.
        :return: A sampler of A_t, and whether it samples the current model.
        """
        cfg = self.abe
        archive = self._archive
        num_arch = 0 if archive is None else len(archive)
        num_pos = len(positives)
        if cfg.archive_weight < 0 or num_arch + num_pos == 0:
            return (lambda n: take(source, torch.randint(len(source), (n,), device=self.device))), True

        omega = cfg.archive_weight if num_pos > 0 else 1.0
        omega = omega if num_arch > 0 else 0.0

        def sample(n: int) -> D:
            if n == 0:
                return take(archive if num_arch > 0 else positives, torch.arange(0))
            n_arch = int(torch.distributions.Binomial(n, torch.tensor(omega)).sample()) if 0 < omega < 1 else round(omega * n)
            parts = [take(archive, torch.randint(num_arch, (n_arch,), device=self.device))] if n_arch > 0 else []
            if n - n_arch > 0:
                parts.append(self.smooth(take(positives, torch.randint(num_pos, (n - n_arch,), device=self.device)), h))
            return cat(parts)

        return sample, False

    def expand(self, source: D, pool: D, weights: torch.Tensor, positives: D) -> dict[str, Any]:
        """Fits theta_{t+1} to the bridge p_t -> q_t, q_t = (1 - alpha) A_t + alpha mu*_t, and accepts it (line 7).

        :param source: Samples of the current model mu_theta_t.
        :param pool: Pool particles of the half-bridge.
        :param weights: Their weights, which define q_hat_t.
        :param positives: D_{t+1}^+, for A_t^+.
        :return: Diagnostics.
        """
        cfg = self.abe
        info: dict[str, Any] = {}

        # mu*_t = q_hat_t * K over the confidently valid pool particles only (App B.3)
        with self._timer("bridge"):
            safe = self.confidently_valid(pool).float()
            w = weights.to(self.device).float() * safe
            info["safe_ends"] = (w.sum() / weights.sum().clamp_min(1e-12)).item()
            keep = (w > 0).nonzero().squeeze(1)
            particles, pw = take(pool, keep), w[keep] / w[keep].sum().clamp_min(1e-12)
            h = self.kernel_bandwidth(particles if len(keep) > 1 else positives)
            info["kernel_h"] = h

            alpha = 0.0
            sample_explore: Callable[[int], D] = lambda n: take(particles, torch.arange(0))
            if len(keep) > 0:
                ess = 1.0 / (pw ** 2).sum().item()
                alpha = cfg.mixture_alpha * (min(1.0, ess / cfg.mixture_ess_ref) if cfg.mixture_ess_ref > 0 else 1.0)
                info.update(bridge_ess=ess, mixture_alpha_eff=alpha)
                if cfg.bridge == "cfm":
                    # The fitted flow carries mu_theta_t to mu*_t; its endpoints already include K
                    info["bridge_loss"] = self.fit_bridge(source, particles, pw, h)
                    ends = self.simulate_bridge(source)  # type: ignore[arg-type]
                    sample_explore = lambda n: take(ends, torch.randint(len(ends), (n,), device=self.device))
                else:
                    def sample_explore(n: int) -> D:
                        if n == 0:
                            return take(particles, torch.arange(0))
                        return self.smooth(take(particles, torch.multinomial(pw, n, replacement=True)), h)

            sample_anchor, current_anchor = self.anchor_sampler(source, positives, h)

        with self._timer("finetune"):
            old_state = {k: v.detach().clone() for k, v in self.base_model.state_dict().items()}
            teacher_wanted = cfg.trust == "mixture" and current_anchor and cfg.mixture_teacher
            need_old = teacher_wanted or cfg.distill_check_every > 0 or cfg.accept == "kl"
            old_model = copy.deepcopy(self.base_model).eval().requires_grad_(False) if need_old else None

            if not cfg.mixture_resample or cfg.trust == "penalty":
                # A fixed sample of q_t, with the exploration part's share alpha
                n_explore = round(alpha * cfg.distill_size)
                fixed_explore = sample_explore(n_explore)
                fixed_anchor = sample_anchor(cfg.distill_size - n_explore)
                sample_explore = lambda n: take(fixed_explore, torch.randint(len(fixed_explore), (n,), device=self.device))
                sample_anchor = lambda n: take(fixed_anchor, torch.randint(len(fixed_anchor), (n,), device=self.device))
                target = cat([fixed_explore, fixed_anchor])
                info["target_explore"] = len(fixed_explore)

            if cfg.trust == "penalty":
                info.update(self.distill_penalized(target.to("cpu")))
            elif not cfg.mixture_resample and not teacher_wanted:
                train_base_model(
                    self.base_model,
                    self._ft_optimizer(),
                    [target.to("cpu")],
                    steps=self.config.ft_steps,
                    batch_size=self.config.ft_batch_size,
                    accumulate_steps=self.config.ft_accumulate_steps,
                    pbar=False,
                )
                info["distill_steps"] = self.config.ft_steps
            else:
                teacher = old_model if teacher_wanted else None
                info.update(self._train_mixture(sample_explore, sample_anchor, alpha, teacher))
                info["distill_steps"] = self.config.ft_steps
            self.base_model.eval()

        with self._timer("accept"):
            info.update(self.accept_update(old_state, old_model))

        return info

    def accept_update(self, old_state: dict[str, torch.Tensor], old_model: Optional[BaseModel[D]]) -> dict[str, float]:
        """Commits theta' if it clears the check, else backtracks theta_t + eta (theta' - theta_t), else retains theta_t (App B.4).

        :param old_state: Parameters theta_t.
        :param old_model: Frozen copy of theta_t, for the path KL; None skips it.
        :return: Diagnostics.
        """
        cfg = self.abe
        info: dict[str, float] = {}

        def kl() -> float:
            return self.path_kl(old_model, self.base_model) if old_model is not None else 0.0

        def check() -> tuple[bool, dict[str, float]]:
            if cfg.accept == "certify":
                return self.certify_update()
            moved = kl()
            return moved <= cfg.mixture_kl_tol * cfg.trust_radius, {"distill_moved": moved}

        if cfg.accept == "kl" and cfg.trust == "penalty":
            # The penalty adapts its own weight to the KL; there is nothing left to check
            return {}

        ok, stats = check()
        if cfg.accept == "kl":
            info["distill_moved_raw"] = stats["distill_moved"]

        eta, backtracks = 1.0, 0
        if not ok and cfg.mixture_backtrack > 0:
            new_state = {k: v.detach().clone() for k, v in self.base_model.state_dict().items()}
            while not ok and backtracks < cfg.mixture_backtrack:
                eta *= 0.5
                backtracks += 1
                self.base_model.load_state_dict({
                    k: old_state[k] + eta * (v - old_state[k]) if v.is_floating_point() else v
                    for k, v in new_state.items()
                })
                ok, stats = check()

        if not ok and cfg.accept == "certify":
            # Retain theta_t
            self.base_model.load_state_dict(old_state)
            eta = 0.0

        info.update(stats, distill_eta=eta, distill_backtracks=float(backtracks), update_accepted=float(eta > 0))
        if cfg.accept == "certify" and cfg.distill_check_every > 0:
            info["distill_moved"] = kl()

        return info

    def _train_mixture(
        self,
        sample_bridge: Callable[[int], D],
        sample_anchor: Callable[[int], D],
        bridge_frac: float,
        teacher: Optional[BaseModel[D]],
    ) -> dict[str, float]:
        """Flow matching on q_t = (1 - alpha) A_t + alpha mu*_t; the anchor part may instead regress onto a teacher.

        Every batch draws its bridge count from Binomial(batch_size, bridge_frac), so the bridge part has
        mass bridge_frac in expectation even when bridge_frac * batch_size < 1.

        :param sample_bridge: Draws n latents of the exploration part mu*_t.
        :param sample_anchor: Draws n latents of the anchor part A_t.
        :param bridge_frac: Mixture weight alpha of the exploration part.
        :param teacher: Frozen old model to regress the anchor part onto, or None for flow matching.
        :return: Mean per-sample losses of the two parts.
        """
        model = self.base_model
        bs = self.config.ft_batch_size
        accumulate_steps = self.config.ft_accumulate_steps
        counts = torch.distributions.Binomial(bs, torch.tensor(float(bridge_frac))).sample((self.config.ft_steps,)).long()

        opt = self._ft_optimizer()
        bridge_sum = anchor_sum = 0.0
        bridge_n = anchor_n = 0
        model.train()
        opt.zero_grad()
        for step in range(1, self.config.ft_steps + 1):
            n_bridge = int(counts[step - 1])
            n_anchor = bs - n_bridge
            loss = torch.zeros((), device=self.device)
            if n_bridge > 0:
                bridge_loss = model.train_loss(sample_bridge(n_bridge).to(self.device)).sum()
                loss = loss + bridge_loss
                bridge_sum += bridge_loss.item()
                bridge_n += n_bridge

            if n_anchor > 0:
                x1 = sample_anchor(n_anchor).to(self.device)
                if teacher is None:
                    anchor_loss = model.train_loss(x1).sum()
                else:
                    t = torch.rand(n_anchor, device=self.device)
                    xt = model.scheduler.alpha(x1, t) * x1 + model.scheduler.beta(x1, t) * x1.randn_like()
                    anchor_loss = model.train_loss(teacher_endpoint(teacher, xt, t), xt=xt, t=t).sum()
                loss = loss + anchor_loss
                anchor_sum += anchor_loss.item()
                anchor_n += n_anchor

            (loss / (bs * accumulate_steps)).backward()
            if step % accumulate_steps == 0:
                # Same clipping as `train_base_model`
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
                opt.step()
                opt.zero_grad()

        return {"distill_fm": bridge_sum / max(1, bridge_n), "distill_anchor": anchor_sum / max(1, anchor_n)}

    def distill_penalized(self, target: D) -> dict[str, Any]:
        """Trains with L_FM + mu KL(P_old || P_new), adapting mu to keep the KL near rho.

        :param target: Distillation target latents.
        :return: Diagnostics.
        """
        old_model = copy.deepcopy(self.base_model).eval().requires_grad_(False)
        rho = self.abe.trust_radius
        bs = self.config.ft_batch_size
        accumulate_steps = self.config.ft_accumulate_steps

        paths = self.sample_paths(old_model, self.base_model)
        env = self._path_env(old_model, self.base_model)
        span = (paths.timesteps[-1] - paths.timesteps[0]).item()
        opt = self._ft_optimizer()

        fm_sum = 0.0
        penalty_sum = 0.0
        kl = 0.0
        self.base_model.train()
        opt.zero_grad()
        for step in range(1, self.config.ft_steps + 1):
            x1 = take(target, torch.randint(len(target), (bs,))).to(self.device)
            fm = self.base_model.train_loss(x1).mean()

            # int_0^1 L(x_t, t) dt is span times the mean running cost at a uniform grid time
            i = int(torch.randint(len(paths.timesteps) - 1, ()))
            xt = take(paths.trajectory[i], torch.randint(len(paths), (bs,))).to(self.device)
            t = paths.timesteps[i].item() * torch.ones(bs, device=self.device)
            _, running_cost = env.drift(xt, t)
            penalty = span * running_cost.mean()

            loss = fm + self.trust_coef * penalty
            (loss / accumulate_steps).backward()
            if step % accumulate_steps == 0:
                # Same clipping as `train_base_model`
                torch.nn.utils.clip_grad_norm_(self.base_model.parameters(), 0.1)
                opt.step()
                opt.zero_grad()

            fm_sum += fm.item()
            penalty_sum += penalty.item()

            if step % self.abe.distill_check_every == 0 or step == self.config.ft_steps:
                self.base_model.eval()
                kl = self.path_kl(old_model, self.base_model, paths)
                self.base_model.train()

                if kl > 1.5 * rho:
                    self.trust_coef *= 2
                elif kl < rho / 1.5:
                    self.trust_coef /= 2

                # Keeps mu from running away while the model does not move, e.g., without data
                self.trust_coef = min(max(self.trust_coef, 1e-4), 1e4)

        self.base_model.eval()
        steps = max(1, self.config.ft_steps)
        return {
            "distill_steps": self.config.ft_steps,
            "distill_moved": kl,
            "distill_fm": fm_sum / steps,
            "distill_penalty": penalty_sum / steps,
            "trust_coef": self.trust_coef,
        }

    def _path_env(self, p: BaseModel[D], q: BaseModel[D]) -> Environment[D]:
        """Builds an environment that samples with p and measures its control relative to q.

        :param p: Sampling model.
        :param q: Reference model.
        :return: The environment.
        """
        env = construct_env(q, DummyReward(), self.config.num_steps)
        env.policy = p
        return env

    @torch.no_grad()
    def sample_paths(self, p: BaseModel[D], q: BaseModel[D]) -> Sample[D]:
        """Samples `trust_samples` SDE trajectories of model p.

        :param p: Sampling model.
        :param q: Reference model of the environment.
        :return: Trajectories.
        """
        return self._path_env(p, q).batch_sample(self.abe.trust_samples, self.config.sample_batch_size)

    @torch.no_grad()
    def path_kl(self, p: BaseModel[D], q: BaseModel[D], paths: Optional[Sample[D]] = None) -> float:
        """Estimates the Girsanov KL(P_p || P_q) between the path measures of two models.

        :param p: First model.
        :param q: Second model, with the same noise schedule.
        :param paths: Paths of p to reuse, or None to sample them.
        :return: The KL estimate.
        """
        if paths is None:
            paths = self.sample_paths(p, q)

        # KL = E_p int 1/2 ||u_p - u_q||^2 dt, the running cost of the environment
        env = self._path_env(p, q)
        kwargs = dict_to_device(paths.kwargs, self.device)
        kl = torch.zeros(len(paths), device=self.device)
        for i, (t0, t1) in enumerate(zip(paths.timesteps[:-1], paths.timesteps[1:])):
            x = paths.trajectory[i].to(self.device)
            t = t0 * torch.ones(len(paths), device=self.device)
            _, running_cost = env.drift(x, t, **kwargs)
            kl += (t1 - t0) * running_cost.to(self.device)

        return kl.mean().item()

    def query(self, x: D) -> Batch[D]:
        """Queries the verifier (line 11).

        :param x: Latents to query.
        :return: Batch with validity labels.
        """
        latents = x.to("cpu")
        samples = self.base_model.postprocess(latents.to(self.device)).to("cpu")
        valids = self.problem.validity(samples, {}).cpu().bool()
        return Batch(samples=samples, latents=latents, rewards=torch.zeros(len(x)), valids=valids, kwargs={})

    def frontier_set(self, positives: D, score: torch.Tensor) -> torch.Tensor:
        """Picks Phi_t = L_t + the top-(k - |L_t|) of D_t^+ \\ L_t by sigma_t (App B.1, Definition A.11).

        :param positives: D_t^+.
        :param score: sigma_t of each positive.
        :return: Indices of Phi_t into the positives; every positive when frontier_size is 0.
        """
        k = self.abe.frontier_size
        if k == 0 or len(positives) <= k:
            return torch.arange(len(positives), device=self.device)

        anchors = torch.tensor(self._anchors, dtype=torch.long, device=self.device)
        rest = torch.ones(len(positives), dtype=torch.bool, device=self.device)
        rest[anchors] = False
        rest_idx = rest.nonzero().squeeze(1)
        top = rest_idx[torch.topk(score[rest_idx], min(k - len(anchors), len(rest_idx))).indices]
        return torch.cat([anchors, top])

    @torch.no_grad()
    def update_anchors(self, new_positives: D, first: int):
        """Appends each arriving positive to L_t while |L_t| < k_a and it is R_sep away from every anchor; never removes.

        :param new_positives: Positives that just arrived, in order.
        :param first: Index of the first of them among all positives.
        """
        cfg = self.abe
        if cfg.frontier_size == 0 or len(new_positives) == 0 or len(self._anchors) >= cfg.anchor_budget:
            return

        feats = self.features(new_positives)
        for j in range(len(feats)):
            if len(self._anchors) >= cfg.anchor_budget:
                break

            f = feats[j:j + 1]
            if self._anchor_feats is None:
                self._anchor_feats = f
            elif self.distance(f, self._anchor_feats).min() > cfg.sep_radius:
                self._anchor_feats = torch.cat([self._anchor_feats, f])
            else:
                continue
            self._anchors.append(first + j)

    def frontier_starts(
        self, source: D, positives: D, has_data: bool, lineage_log_w: Optional[torch.Tensor],
    ) -> tuple[D, torch.Tensor, int, Optional[Callable[[float], torch.Tensor]]]:
        """Picks the pool's start points: model samples, plus draws from Phi_t.

        Phi_t is drawn from at the configured tilt; the returned correction re-weights each frontier
        particle to w(beta) = softmax(beta sigma_t(Phi_t)) at whatever beta_t the pool settles on, so the
        frontier and the pool are tilted at the same, realised beta_t.

        :param source: Model samples.
        :param positives: Verified positives.
        :param has_data: Whether any labels exist yet.
        :param lineage_log_w: Lineage log weights of the positives, or None.
        :return: Start points, the parent positive of each (-1 for a model sample), the frontier size,
            and the beta-dependent log weight correction of the pool, or None.
        """
        cfg = self.abe
        num_frontier = round(cfg.frontier_frac * cfg.pool_size) if len(positives) > 0 else 0
        num_model = cfg.pool_size - num_frontier
        starts = take(source, torch.arange(num_model))
        start_parent = torch.full((num_model,), -1, dtype=torch.long)
        if num_frontier == 0:
            return starts, start_parent, 0, None

        score, _ = self.acquisition(positives, has_data)
        phi = self.frontier_set(positives, score)
        phi_score = score[phi]
        phi_offset = torch.zeros_like(phi_score)
        if lineage_log_w is not None and lineage_log_w[phi].isfinite().any():
            # Resampling by lineage weight is the particle system's resampling step
            phi_offset = lineage_log_w[phi].to(phi_score.device)

        proposal, _ = tilt_weights_with_offset(phi_score, cfg.tilt, cfg.ess_min, phi_offset)
        draw = torch.multinomial(proposal, num_frontier, replacement=True)
        log_proposal = proposal[draw].log()

        def correction(beta: float) -> torch.Tensor:
            out = torch.zeros(cfg.pool_size, device=phi_score.device)
            out[num_model:] = torch.log_softmax(beta * phi_score + phi_offset, dim=0)[draw] - log_proposal
            return out

        starts = cat([starts, take(positives, phi[draw])])
        start_parent = torch.cat([start_parent, phi[draw].cpu()])
        return starts, start_parent, num_frontier, correction

    def select_queries(
        self, pool: D, weights: torch.Tensor, beta: float, path_log_w: torch.Tensor, has_data: bool,
    ) -> tuple[D, torch.Tensor, dict[str, float]]:
        """Draws the queries from the weighted pool, plus the reserved z_unc in argmax_{S_t} sigma_t (App B.2).

        :param pool: Pool particles.
        :param weights: Their normalised weights.
        :param beta: Realised tilt of the pool.
        :param path_log_w: Path log weights of the pool.
        :param has_data: Whether any labels exist yet.
        :return: Queries, the pool index of each (-1 for z_unc), and diagnostics.
        """
        cfg = self.abe
        info: dict[str, float] = {}
        reserve = has_data and self._surrogate_fitted and not self.config.no_uncertainty and len(self.certified) > 0
        n = cfg.query_budget - int(reserve)

        if cfg.selection == "sample":
            idx = torch.multinomial(weights, n, replacement=True) if n > 0 else torch.zeros(0, dtype=torch.long, device=weights.device)
        else:
            cand = torch.multinomial(weights, cfg.proposal_size, replacement=True).unique()
            cand_pool = take(pool, cand)
            rank, _ = self.acquisition(cand_pool, has_data)
            if cfg.select_path_weight:
                rank = beta * rank + path_log_w[cand]
            picked = greedy_diverse(self.features(cand_pool), rank, n, cfg.exclusion_radius, self.distance)
            idx = cand[picked]

        queries = take(pool, idx)
        idx = idx.to(self.device)
        if reserve:
            z_unc, unc = self.certified.most_uncertain(self.uncertainty.mean_and_uncertainty)
            queries = cat([queries, z_unc.to(self.device)])
            idx = torch.cat([idx, torch.full((1,), -1, dtype=torch.long, device=self.device)])
            info["z_unc_sigma"] = unc

        return queries, idx, info

    def explore_loop(self, num_iterations: int, samples_per_iter: Optional[int] = None) -> dict[str, Any]:
        """Runs ABE.

        :param num_iterations: Number of rounds.
        :param samples_per_iter: Unused; each round queries `query_budget` samples.
        :return: Summary of the run.
        """
        cfg = self.abe
        batches: list[Batch[D]] = []
        total_samples = 0
        total_valid_samples = 0
        samples_to_solve = None
        samples_to_solve_clean = None
        totals = {"query_A": 0, "query_A_cross": 0, "query_A_dirty": 0}
        history: list[dict[str, float]] = []

        # The frozen archive A of valid mu_theta_0 samples, captured once before the loop (line 1)
        if cfg.archive_weight >= 0 or cfg.accept == "certify":
            with self._timer("archive"):
                archive_info = self.init_archive()
            self.logger.info(", ".join(f"{k}: {v:.3f}" for k, v in archive_info.items()))

        for i in range(num_iterations):
            with self._timer("eval"):
                metrics = {}
                if i % self.config.eval_every == 0:
                    metrics = self.eval_model(i)

            # The surrogate was fitted on D_t at the end of the previous round (line 3)
            has_data = len(batches) > 0

            # EXPLORE: the half-bridge from the model and the frontier, tilted by e^{beta_t sigma_t} (line 4)
            with self._timer("disperse"):
                source = self.sample_model(cfg.pool_size)
                positives = self.positives(batches) if has_data else take(source, torch.arange(0))
                lineage_log_w = self.lineage_log_weight(has_data)
                starts, start_parent, num_frontier, start_correction = self.frontier_starts(
                    source, positives, has_data, lineage_log_w
                )

                states: list = []
                scale = math.sqrt(cfg.step_size * cfg.disperse_time)
                pool, path_log_w, path_info = self.disperse_path(
                    starts, scale, has_data,
                    (lambda k, x: states.append(x)) if (self._diagnose or cfg.lineage) else None,
                )
                pool_score, pool_feasible = self.acquisition(pool, has_data)
                weights, beta = tilt_weights_with_offset(
                    pool_score, cfg.tilt, cfg.ess_min, path_log_w, pool_feasible, cfg.ess_over_alive,
                    beta_offset=start_correction,
                )
                metrics.update(self.fit_twist_on_pool(pool_score, beta, pool_feasible))

                pool_cross = None
                if self._diagnose:
                    step_scale = per_step_scale(scale, cfg.disperse_steps, cfg.reference, cfg.reference_alpha)
                    pool_band, pool_left = self.crossings(states, step_scale)
                    # A crossing passes through the band with its two ends on different sides of A
                    side = [self.problem.in_target(self.base_model.postprocess(s)).to(self.device) for s in (states[0], states[-1])]
                    pool_cross = pool_band & (side[0] != side[1])
                    metrics.update(self.pool_diagnostics(pool, weights, pool_band, pool_cross, pool_left))

            # Draw the queries from the weighted pool itself, plus z_unc from S_t (line 4, App B.2)
            with self._timer("select"):
                queries, query_idx, select_info = self.select_queries(pool, weights, beta, path_log_w, has_data)
                metrics.update(select_info)

            # QUERY: y_t = v(z_t), D_{t+1} = D_t u {(z_t, y_t)} (line 5)
            with self._timer("query"):
                batch = self.query(queries)
                total_samples += len(batch)
                total_valid_samples += batch.valids.int().sum().item()
                solved = self.problem.is_solved(batch)
                if solved and samples_to_solve is None:
                    samples_to_solve = total_samples

                query_diag = self.record_positives(batch, query_idx, start_parent, states, pool_cross)
                if self._diagnose:
                    metrics.update(query_diag)
                    for k in totals:
                        totals[k] += query_diag[k]
                    if query_diag["query_A"] > query_diag["query_A_dirty"] and samples_to_solve_clean is None:
                        samples_to_solve_clean = total_samples

            batches.append(batch)
            new_positives = take(batch.latents, batch.valids.nonzero().squeeze(1)).to(self.device)
            self.update_anchors(new_positives, len(positives))

            with self._timer("visualize"):
                if not self.config.no_visualize:
                    self.visualize_iter(batch, i)

                metrics["queried"] = total_samples
                metrics["query_valid"] = batch.valids.float().mean().item()
                metrics["frontier"] = num_frontier
                metrics["anchors"] = len(self._anchors)
                metrics["pool_feasible"] = pool_feasible.float().mean().item()
                metrics["beta"] = beta
                metrics.update(path_info)
                metrics["ess"] = effective_sample_size(weights)
                metrics["ess_alive"] = metrics["ess"] * len(weights) / max(1, int(path_log_w.isfinite().sum()))

            # Fit the surrogate on D_{t+1}, for line 3 of the next round and the confidence filter of mu*_t
            with self._timer("uncertainty_update"):
                if not self.config.no_uncertainty:
                    self.update_uncertainty_estimator(batches)

            # S_{t+1} = S_t u D_{t+1}^+ u reach(S_t), once per round after the surrogate fit (Definition A.5)
            with self._timer("certified"):
                fitted = self._surrogate_fitted and not self.config.no_uncertainty
                metrics.update(self.certified.update(
                    new_positives,
                    self.uncertainty.mean_and_uncertainty if fitted else None,
                    candidates=pool if self.certified.grid is None else None,
                ))

            # EXPAND: fit theta_{t+1} to the bridge p_t -> q_t, q_t = (1 - alpha) A_t + alpha mu*_t (lines 6-7)
            update_positives = self.positives(batches)
            update_weights = weights
            if cfg.lineage:
                update_weights, update_positives, lineage_info = self.reprice_for_update(
                    weights, path_log_w, states, update_positives
                )
                metrics.update(lineage_info)

            metrics.update(self.expand(source, pool, update_weights, update_positives))
            if self._diagnose:
                history.append({k: metrics[k] for k in HISTORY_KEYS if k in metrics})

            metrics["max_vram"] = torch.cuda.max_memory_allocated() * 1e-9
            self.logger.info(f"(iter={i:05d}) {', '.join([f'{k}: {v:.2f}' for k, v in metrics.items()])}")

            with self._timer("checkpoint"):
                self.save_checkpoint(i)

            self._flush_timings(i)

            if solved and self.config.stop_when_solved:
                self.logger.info(f"solved at iteration {i} after {total_samples} queries")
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
        if self._diagnose:
            summary.update({
                "samples_to_solve_clean": samples_to_solve_clean,
                "positives_A": totals["query_A"],
                "positives_A_cross": totals["query_A_cross"],
                "positives_A_dirty": totals["query_A_dirty"],
                "rounds": history,
            })

        return summary

    def pool_diagnostics(
        self, pool: D, weights: torch.Tensor, band: torch.Tensor, cross: torch.Tensor, left: torch.Tensor,
    ) -> dict[str, float]:
        """Measures with the oracle how much target mass the pool carries across the shortcut region.

        :param pool: Pool endpoints.
        :param weights: Normalised pool weights.
        :param band: Whether each path entered the shortcut region.
        :param cross: Whether each path crossed through it between sides.
        :param left: Whether each path left the valid set.
        :return: Diagnostics, incl. band_known, the share of the region the surrogate calls invalid.
        """
        samples = self.base_model.postprocess(pool)
        in_A = self.problem.in_target(samples).to(self.device) & self.problem.validity(samples, {}).to(self.device).bool()
        out = {
            "pool_left": left.float().mean().item(),
            "pool_band": band.float().mean().item(),
            "pool_cross": cross.float().mean().item(),
            "mu_band": weights[band].sum().item(),
            "mu_A": weights[in_A].sum().item(),
            "mu_band_A": weights[band & in_A].sum().item(),
            "mu_cross_A": weights[cross & in_A].sum().item(),
        }

        box = getattr(self.problem, "shortcut_box", None)
        if box is not None and self._surrogate_fitted and not self.config.no_uncertainty:
            xmin, xmax, ymin, ymax = box
            gx, gy = torch.meshgrid(torch.linspace(xmin, xmax, 21), torch.linspace(ymin, ymax, 7), indexing="ij")
            grid = DDTensor(torch.stack([gx.flatten(), gy.flatten()], dim=1).reshape(-1, *self.latent_shape)).to(self.device)
            mean, unc = self.uncertainty.mean_and_uncertainty(grid)
            out["band_known"] = (mean + self.abe.feasibility_weight * unc < 0).float().mean().item()

        return out

    def record_positives(
        self, batch: Batch[D], target_idx: torch.Tensor, start_parent: torch.Tensor,
        states: list, pool_cross: Optional[torch.Tensor],
    ) -> dict[str, float]:
        """Appends the lineage (parent, path, cleanliness) of this round's new positives.

        :param batch: Queried batch.
        :param target_idx: Pool index of each query, -1 for z_unc, which starts a lineage of its own.
        :param start_parent: Parent positive of each pool particle (-1 for a model sample).
        :param states: Recorded pool paths.
        :param pool_cross: Whether each pool path crossed the shortcut region, or None.
        :return: Query diagnostics on problems with a shortcut region, else nothing.
        """
        valid = batch.valids.to(self.device)
        new = valid.nonzero().squeeze(1)
        tidx = target_idx[new].tolist()
        first = len(self._lineage_parent)

        parents, own_cross = [], []
        for t in tidx:
            if t >= 0:
                parents.append(int(start_parent[t]))
                own_cross.append(bool(pool_cross[t]) if pool_cross is not None else False)
            else:
                parents.append(-1)
                own_cross.append(False)

        clean = [not b and (p < 0 or self._pos_clean[p]) for p, b in zip(parents, own_cross)]
        self._lineage_parent.extend(parents)
        self._pos_clean.extend(clean)

        if self.abe.lineage and len(new) > 0:
            t = torch.tensor(tidx, device=self.device)
            gidx = torch.arange(first, first + len(new), device=self.device)
            from_pool = t >= 0
            if from_pool.any():
                self._lineage_paths.append((gidx[from_pool], [take(s, t[from_pool]) for s in states]))

        if not self._diagnose:
            return {}

        in_A = self.problem.in_target(batch.samples).to(self.device)[new].tolist()
        return {
            "query_A": sum(in_A),
            "query_A_cross": sum(a and b for a, b in zip(in_A, own_cross)),
            "query_A_dirty": sum(a and not c for a, c in zip(in_A, clean)),
        }

    def reprice_for_update(
        self, weights: torch.Tensor, path_log_w: torch.Tensor, states: list, positives: D,
    ) -> tuple[torch.Tensor, D, dict[str, float]]:
        """Re-prices the pool under the just-updated surrogate and drops positives whose lineage died.

        :param weights: Normalised pool weights.
        :param path_log_w: Path log weights the pool was weighted with.
        :param states: Recorded pool paths.
        :param positives: All positives, incl. this round's.
        :return: Pool weights for mu*_t, the surviving positives for A_t^+, and diagnostics.
        """
        cost = self.state_cost(True)
        lineage = self.lineage_log_weight(True)

        new_weights = weights
        if cost is not None and len(states) > 0:
            alive = weights > 0
            logits = torch.full_like(weights, float("-inf"))
            logits[alive] = weights[alive].log() - path_log_w[alive] + path_log_weight(states, cost, self.device)[alive]
            if logits.isfinite().any():
                new_weights = torch.softmax(logits, dim=0)

        info = {"repriced_mass": (new_weights - weights).abs().sum().item() / 2}
        if lineage is not None and len(lineage) > 0:
            keep = lineage.isfinite()
            info["lineage_alive"] = keep.float().mean().item()
            positives = take(positives, keep.nonzero().squeeze(1))

        return new_weights, positives, info


class Empty:
    """Empty set of latents, for latent types that cannot be empty, e.g., batched graphs."""

    def __len__(self) -> int:
        """:return: 0."""
        return 0

    def to(self, device: Any) -> "Empty":
        """:return: self."""
        return self


def take(x: D, idx: torch.Tensor) -> D:
    """Selects latents by index, for any latent type.

    :param x: Latents.
    :param idx: Indices.
    :return: Selected latents, or Empty.
    """
    if isinstance(x, DDTensor):
        return DDTensor(x.data[idx.to(x.data.device)])  # type: ignore

    if len(idx) == 0:
        return Empty()  # type: ignore

    return type(x).collate([x[int(i)] for i in idx.tolist()])


def cat(xs: list[D]) -> D:
    """Concatenates latents of any type, dropping empty sets unless all are empty.

    :param xs: Latents to concatenate.
    :return: Concatenated latents.
    """
    non_empty = [x for x in xs if len(x) > 0]
    if len(non_empty) == 0:
        return xs[0]

    return type(non_empty[0]).collate(non_empty)


def sample_reference(
    n: int,
    d: int,
    s: float,
    cfg: ABEConfig,
    device: torch.device,
    reference: Optional[str] = None,
) -> torch.Tensor:
    """Samples displacements under the reference Q, capped at max_jump in norm.

    :param n: Number of displacements.
    :param d: Dimension.
    :param s: Scale.
    :param cfg: Config with the reference's parameters.
    :param device: Device of the output.
    :param reference: Overrides cfg.reference.
    :return: Displacements of shape (n, d).
    """
    # gaussian: s G; student: s G / sqrt(chi2 / df); levy: sqrt(A) s G, A positive (alpha/2)-stable;
    # poisson: s G plus N ~ Poisson(jump_rate tau) Gaussian jumps of std jump_scale
    reference = reference or cfg.reference
    g = torch.randn(n, d, device=device)

    if reference == "gaussian":
        disp = s * g
    elif reference == "student":
        chi2 = torch.distributions.Chi2(torch.tensor(float(cfg.reference_df))).sample((n, 1)).to(device)
        disp = s * g / torch.sqrt(chi2 / cfg.reference_df)
    elif reference == "levy":
        disp = s * torch.sqrt(positive_stable(cfg.reference_alpha / 2, n, device)).unsqueeze(1) * g
    elif reference == "poisson":
        num_jumps = torch.poisson(torch.full((n, 1), cfg.jump_rate * cfg.disperse_time, device=device))
        disp = s * g + cfg.jump_scale * torch.sqrt(num_jumps) * torch.randn(n, d, device=device)
    else:
        raise ValueError(f"unknown reference {reference}")

    norm = disp.norm(dim=1, keepdim=True)
    return disp * (cfg.max_jump / norm).clamp(max=1.0)


def sample_clock(
    n: int,
    s: float,
    cfg: ABEConfig,
    device: torch.device,
    reference: Optional[str] = None,
) -> torch.Tensor:
    """Samples the random variance of each `sample_reference` displacement, for setups with their own geometry.

    :param n: Number of clocks.
    :param s: Scale.
    :param cfg: Config with the reference's parameters.
    :param device: Device of the output.
    :param reference: Overrides cfg.reference.
    :return: Variances of shape (n,); max_jump is not applied.
    """
    reference = reference or cfg.reference
    if reference == "gaussian":
        return torch.full((n,), s**2, device=device)
    if reference == "student":
        chi2 = torch.distributions.Chi2(torch.tensor(float(cfg.reference_df))).sample((n,)).to(device)
        return s**2 * cfg.reference_df / chi2
    if reference == "levy":
        return s**2 * positive_stable(cfg.reference_alpha / 2, n, device)
    if reference == "poisson":
        num_jumps = torch.poisson(torch.full((n,), cfg.jump_rate * cfg.disperse_time, device=device))
        return s**2 + cfg.jump_scale**2 * num_jumps
    raise ValueError(f"unknown reference {reference}")


@torch.no_grad()
def teacher_endpoint(model: BaseModel[D], xt: D, t: torch.Tensor) -> D:
    """Converts a model's prediction at x_t into the endpoint x1_hat its own train_loss would regress to.

    :param model: Teacher model.
    :param xt: Noisy latents.
    :param t: Times, shape (n,).
    :return: Teacher endpoint.
    """
    if model.output_type == "endpoint":
        # Matches the call inside FlowMol's train_loss; other models ignore the keywords
        return model(xt, t, apply_softmax=False, remove_com=False)

    pred = model(xt, t)
    sched = model.scheduler
    alpha, beta = sched.alpha(xt, t), sched.beta(xt, t)
    if model.output_type == "velocity":
        # v = a' x1 + b' x0 and x_t = a x1 + b x0, so (b v - b' x_t) = (b a' - b' a) x1
        alpha_dot, beta_dot = sched.alpha_dot(xt, t), sched.beta_dot(xt, t)
        return (beta * pred - beta_dot * xt) / (beta * alpha_dot - beta_dot * alpha)
    if model.output_type == "epsilon":
        return (xt - beta * pred) / alpha
    if model.output_type == "score":
        return (xt + beta * beta * pred) / alpha

    raise ValueError(f"unknown output type {model.output_type!r}")


def effective_sample_size(weights: torch.Tensor) -> float:
    """Computes the ESS of normalised weights.

    :param weights: Normalised weights.
    :return: ESS as a fraction of the number of particles.
    """
    return (1.0 / (weights.pow(2).sum() * len(weights))).item()


def wilson_lower(p: torch.Tensor | float, n: int, z: float) -> torch.Tensor | float:
    """Computes the Wilson score lower confidence bound of a proportion.

    :param p: Observed proportions.
    :param n: Number of trials.
    :param z: Normal quantile of the bound.
    :return: Lower bounds, of the type of p.
    """
    p_t = torch.as_tensor(p, dtype=torch.float32)
    centre = p_t + z * z / (2 * n)
    margin = z * torch.sqrt(p_t * (1 - p_t) / n + z * z / (4 * n * n))
    lower = ((centre - margin) / (1 + z * z / n)).clamp_min(0.0)
    return lower.item() if isinstance(p, float) else lower.to(p.device)


def greedy_diverse(
    x: torch.Tensor,
    score: torch.Tensor,
    budget: int,
    radius: float,
    distance: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] = torch.cdist,
) -> torch.Tensor:
    """Greedily picks high-score points at least `radius` apart, skipping -inf scores.

    :param x: Features of shape (n, f).
    :param score: Score per point.
    :param budget: Maximum number of points.
    :param radius: Exclusion radius.
    :param distance: Pairwise distance between features.
    :return: Indices of the picked points, possibly fewer than budget.
    """
    picked: list[int] = []
    for j in torch.argsort(score, descending=True).tolist():
        if len(picked) == budget or score[j] == float("-inf"):
            break

        if picked and distance(x[j:j+1], x[picked]).min() < radius:
            continue

        picked.append(j)

    return torch.tensor(picked, dtype=torch.long, device=x.device)


def main(args: argparse.Namespace):
    """Runs ABE from parsed CLI arguments.

    :param args: Parsed arguments.
    """
    loop = build_loop(
        args,
        reward=DummyReward(),
        mean_weight=0,
        loop_cls=ABELoop,
        abe_config=ABEConfig.construct_from_args(args),
    )
    loop.explore_loop(loop.config.num_iters)


def add_extra_args(parser: argparse.ArgumentParser):
    """Adds the ABE script's arguments.

    :param parser: Parser to extend.
    """
    parser.add_argument("--no_uncertainty", action="store_true")
    add_abe_args(parser)


def add_abe_args(parser: argparse.ArgumentParser):
    """Adds one `--abe_<field>` argument per ABEConfig field.

    :param parser: Parser to extend.
    """
    defaults = ABEConfig()
    parser.add_argument("--abe_step_size", type=float, default=defaults.step_size, help="eps")
    parser.add_argument("--abe_disperse_time", type=float, default=defaults.disperse_time, help="tau_t")
    parser.add_argument("--abe_reference", type=str, choices=["gaussian", "student", "levy", "poisson", "ctmc"], default=defaults.reference,
                        help="Q; 'ctmc' jumps the problem's categorical fields, e.g., atoms and bonds")
    parser.add_argument("--abe_ctmc_clock", type=str, choices=list(CLOCKS), default=defaults.ctmc_clock,
                        help="Clock of the CTMC reference; reuses --abe_reference_alpha/_df and --abe_jump_rate/_scale")
    parser.add_argument("--abe_ctmc_topology", type=str, choices=["none", "heat"], default=defaults.ctmc_topology,
                        help="'heat' smooths per-atom and per-bond clocks over the molecule with heat kernels")
    parser.add_argument("--abe_ctmc_heat_time", type=float, default=defaults.ctmc_heat_time,
                        help="s of the heat kernels exp(-s L); 0 gives every atom and bond its own clock")
    parser.add_argument("--abe_twist", action="store_true",
                        help="Learn a proposal for the CTMC reference; its correction keeps the target exact")
    parser.add_argument("--abe_twist_steps", type=int, default=defaults.twist_steps)
    parser.add_argument("--abe_twist_batch_size", type=int, default=defaults.twist_batch_size)
    parser.add_argument("--abe_twist_lr", type=float, default=defaults.twist_lr)
    parser.add_argument("--abe_twist_hidden", type=int, default=defaults.twist_hidden)
    parser.add_argument("--abe_twist_layers", type=int, default=defaults.twist_layers)
    parser.add_argument("--abe_reference_df", type=float, default=defaults.reference_df)
    parser.add_argument("--abe_reference_alpha", type=float, default=defaults.reference_alpha)
    parser.add_argument("--abe_jump_rate", type=float, default=defaults.jump_rate)
    parser.add_argument("--abe_jump_scale", type=float, default=defaults.jump_scale)
    parser.add_argument("--abe_max_jump", type=float, default=defaults.max_jump)
    parser.add_argument("--abe_frontier_frac", type=float, default=defaults.frontier_frac)
    parser.add_argument("--abe_frontier_size", type=int, default=defaults.frontier_size,
                        help="k, size of the frontier Phi_t; 0 resamples from every positive")
    parser.add_argument("--abe_anchor_budget", type=int, default=defaults.anchor_budget,
                        help="k_a, persistent anchors in the frontier")
    parser.add_argument("--abe_sep_radius", type=float, default=defaults.sep_radius, help="R_sep between anchors")
    parser.add_argument("--abe_cert_lipschitz", type=float, default=defaults.cert_lipschitz,
                        help="L of the certified set S_t")
    parser.add_argument("--abe_cert_conf", type=float, default=defaults.cert_conf, help="c_t of the certified set S_t")
    parser.add_argument("--abe_disperse_steps", type=int, default=defaults.disperse_steps,
                        help="Increments of the dispersal; >1 is needed for any state cost")
    parser.add_argument("--abe_state_cost", type=str, choices=["none", "surrogate", "oracle"], default=defaults.state_cost,
                        help="V along the path: 'surrogate' charges -log P(valid), 'oracle' reads true validity (unbudgeted)")
    parser.add_argument("--abe_state_cost_form", type=str, choices=["surprise", "excess"], default=defaults.state_cost_form,
                        help="'excess' charges only -log P(valid) beyond the prior's log 2")
    parser.add_argument("--abe_state_cost_weight", type=float, default=defaults.state_cost_weight)
    parser.add_argument("--abe_state_cost_hard", action="store_true",
                        help="Also kill paths that cross mu + lambda sigma < 0")
    parser.add_argument("--abe_lineage", action="store_true",
                        help="Re-price every positive's ancestral paths under the current cost")
    parser.add_argument("--abe_ess_over_alive", action="store_true",
                        help="Measure the ESS floor against the alive paths instead of the whole pool")
    parser.add_argument("--abe_select_path_weight", action="store_true",
                        help="'greedy': rank candidates by beta sigma + log w")
    parser.add_argument("--abe_diagnostic_substeps", type=int, default=defaults.diagnostic_substeps)
    parser.add_argument("--abe_feasibility_weight", type=float, default=defaults.feasibility_weight, help="lambda")
    parser.add_argument("--abe_tilt", type=float, default=defaults.tilt, help="beta_t")
    parser.add_argument("--abe_ess_min", type=float, default=defaults.ess_min, help="As a fraction of the pool size")
    parser.add_argument("--abe_pool_size", type=int, default=defaults.pool_size, help="N")
    parser.add_argument("--abe_smooth_bandwidth", type=float, default=defaults.smooth_bandwidth,
                        help="Bandwidth of the kernel K, or its floor when --abe_kernel_scale > 0")
    parser.add_argument("--abe_kernel_scale", type=float, default=defaults.kernel_scale,
                        help="K: bandwidth as a multiple of the pool's median NN spacing; 0 fixes it at smooth_bandwidth")
    parser.add_argument("--abe_bridge", type=str, choices=["cfm", "none"], default=defaults.bridge)
    parser.add_argument("--abe_bridge_steps", type=int, default=defaults.bridge_steps)
    parser.add_argument("--abe_bridge_batch_size", type=int, default=defaults.bridge_batch_size)
    parser.add_argument("--abe_bridge_lr", type=float, default=defaults.bridge_lr)
    parser.add_argument("--abe_selection", type=str, choices=["sample", "greedy"], default=defaults.selection,
                        help="'sample': B - 1 draws with replacement from the weighted pool; 'greedy': a diverse batch")
    parser.add_argument("--abe_proposal_size", type=int, default=defaults.proposal_size, help="'greedy': B'")
    parser.add_argument("--abe_query_budget", type=int, default=defaults.query_budget, help="B")
    parser.add_argument("--abe_exclusion_radius", type=float, default=defaults.exclusion_radius,
                        help="'greedy': delta; also thins the certified set on problems without a grid")
    parser.add_argument("--abe_archive_weight", type=float, default=defaults.archive_weight,
                        help="omega, mass of the frozen archive A in A_t; -1 anchors to the current model instead")
    parser.add_argument("--abe_archive_size", type=int, default=defaults.archive_size,
                        help="Samples of the pretrained model whose valid ones form A")
    parser.add_argument("--abe_safety_weight", type=float, default=defaults.safety_weight, help="lambda_s")
    parser.add_argument("--abe_trust", type=str, choices=["penalty", "mixture"], default=defaults.trust)
    parser.add_argument("--abe_trust_radius", type=float, default=defaults.trust_radius, help="rho")
    parser.add_argument("--abe_trust_coef", type=float, default=defaults.trust_coef, help="mu")
    parser.add_argument("--abe_distill_size", type=int, default=defaults.distill_size)
    parser.add_argument("--abe_distill_check_every", type=int, default=defaults.distill_check_every)
    parser.add_argument("--abe_trust_samples", type=int, default=defaults.trust_samples)
    parser.add_argument("--abe_mixture_teacher", action=argparse.BooleanOptionalAction, default=defaults.mixture_teacher,
                        help="With --abe_archive_weight -1: regress the anchor onto the frozen old model instead of its samples")
    parser.add_argument("--abe_mixture_resample", action=argparse.BooleanOptionalAction, default=defaults.mixture_resample,
                        help="'mixture': fresh draws from q_t every batch instead of a fixed sample")
    parser.add_argument("--abe_mixture_ess_ref", type=float, default=defaults.mixture_ess_ref,
                        help="alpha_eff = alpha min(1, ESS / ref) of the pool; 0 disables")
    parser.add_argument("--abe_accept", type=str, choices=["certify", "kl"], default=defaults.accept,
                        help="Accept the update by floors fixed at t = 0, or by the path KL against tol * rho")
    parser.add_argument("--abe_mixture_backtrack", type=int, default=defaults.mixture_backtrack,
                        help="Max halvings of the parameter step before the update is retained; 0 disables")
    parser.add_argument("--abe_mixture_kl_tol", type=float, default=defaults.mixture_kl_tol)
    parser.add_argument("--abe_certify_samples", type=int, default=defaults.certify_samples,
                        help="'certify': fresh model samples per check")
    parser.add_argument("--abe_floor_valid", type=float, default=defaults.floor_valid,
                        help="'certify': floor on basic validity, as a fraction of its value at t = 0")
    parser.add_argument("--abe_floor_cells", type=float, default=defaults.floor_cells,
                        help="'certify': floor on every anchor cell's mass, as a fraction of its value at t = 0")
    parser.add_argument("--abe_anchor_cells", type=int, default=defaults.anchor_cells,
                        help="'certify': number of anchor cells, balls around random points of the archive")
    parser.add_argument("--abe_certify_z", type=float, default=defaults.certify_z,
                        help="'certify': z of the Wilson lower confidence bounds")


if __name__ == "__main__":
    parser = build_parser(add_extra_args)
    args = parser.parse_args()
    main(args)
