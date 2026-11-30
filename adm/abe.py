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

from .ctmc import (
    CLOCKS, CTMCDisperser, CTMCReference, TwistNet, fit_twist, make_clock, per_particle, positive_stable,
)
from .explore import ExploreLoop, build_loop, build_parser
from .path_cost import (
    OracleStateCost, bridge_points, path_log_weight, per_step_scale, simulate_path,
    surrogate_state_cost, tilt_weights_with_offset,
)
from .utils import Batch, write_video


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

    # Dispersal from the frontier of verified positives
    frontier_frac: float = 0.5       # fraction of the pool that starts at positives instead of mu_theta

    # Surrogate and tilt
    feasibility_weight: float = 0.25 # lambda, x is feasible iff mu(x) + lambda sigma(x) >= 0
    tilt: float = 5.0                # beta_t
    ess_min: float = 0.1             # floor on ESS(w) / N
    ess_over_alive: bool = False     # ESS as a fraction of the alive paths instead of N

    # Target and bridge
    pool_size: int = 1024            # N
    positive_mass: Optional[float] = None  # gamma, mass of D^+ in the target; None weighs each like a pool particle
    smooth_bandwidth: float = 0.02   # bandwidth h of Smooth
    bridge: Literal["cfm", "none"] = "cfm"
    bridge_steps: int = 500
    bridge_batch_size: int = 256
    bridge_lr: float = 1e-3

    # Proposal, selection and querying
    proposal_size: int = 256         # B'
    query_budget: int = 16           # B
    exclusion_radius: float = 0.05   # delta
    select_path_weight: bool = False # rank candidates by beta alpha + log w instead of alpha

    # Distillation
    safety_weight: float = 0.1       # lambda_s, x is confidently valid iff mu(x) - lambda_s sigma(x) >= 0
    trust: Literal["penalty", "mixture"] = "penalty"  # adaptive Girsanov KL penalty, or a closed-form mixture target
    trust_radius: float = 0.1        # rho
    trust_coef: float = 1.0          # mu, initial weight of "penalty", adapted to hit rho
    distill_size: int = 1024
    distill_check_every: int = 50
    trust_samples: int = 256         # paths for the Girsanov KL estimate
    mixture_teacher: bool = True     # "mixture": regress the anchor half onto the frozen old model, not its samples
    mixture_backtrack: int = 3       # "mixture": max halvings of the step theta_old -> theta_new while KL > tol rho
    mixture_kl_tol: float = 1.5      # "mixture": backtrack while the measured path KL exceeds tol * rho
    mixture_resample: bool = True    # "mixture": fresh smoothed draws from the weighted particles every batch
    mixture_bandwidth_scale: float = 0.5  # "mixture_resample": h = scale * median NN spacing, at least smooth_bandwidth
    mixture_ess_ref: float = 64.0    # "mixture_resample": alpha_eff = alpha min(1, ESS / ref); 0 keeps alpha

    # Diagnostics
    diagnostic_substeps: int = 8     # Brownian bridge points between states for crossing diagnostics

    def __post_init__(self):
        """Validates the combination of options."""
        if self.positive_mass is not None and not (0 <= self.positive_mass < 1):
            raise ValueError(f"positive_mass must be in [0, 1), got {self.positive_mass}")

        if (self.lineage or self.select_path_weight) and self.bridge != "none":
            raise ValueError(
                "lineage and select_path_weight need each candidate's pool path, which only "
                "bridge='none' keeps: a fitted bridge proposes from fresh model samples"
            )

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

        if self.query_budget > self.proposal_size:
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

        # ABE has different phases than ActFlow, so the timings header is rewritten
        self.timing_heads = [
            "iteration", "eval", "disperse", "bridge", "propose", "select", "query", "visualize",
            "finetune", "uncertainty_update", "checkpoint",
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

    def fit_bridge(self, source: D, target: D, target_weights: torch.Tensor) -> float:
        """Fits the flow-matching bridge from source to the smoothed weighted target (line 8).

        :param source: Model samples.
        :param target: Target particles.
        :param target_weights: Normalised weights of the target.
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
            x1 = x1 + self.abe.smooth_bandwidth * torch.randn_like(x1)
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

    def propose(self, n: int, target: D, target_weights: torch.Tensor) -> D:
        """Samples the bridge endpoint M_1 (line 9).

        :param n: Number of proposals.
        :param target: Target particles.
        :param target_weights: Normalised weights of the target.
        :return: Proposals.
        """
        return self.propose_indexed(n, target, target_weights)[0]

    def propose_indexed(self, n: int, target: D, target_weights: torch.Tensor) -> tuple[D, torch.Tensor]:
        """Samples the bridge endpoint; without a bridge, resamples the target and smooths it.

        :param n: Number of proposals.
        :param target: Target particles.
        :param target_weights: Normalised weights of the target.
        :return: Proposals, and the target index of each (-1 when proposed by a bridge).
        """
        if self.abe.bridge != "none":
            return self.simulate_bridge(self.sample_model(n)), torch.full((n,), -1, device=self.device)  # type: ignore

        idx = torch.multinomial(target_weights, n, replacement=True)
        return self.disperse(take(target, idx), self.abe.smooth_bandwidth, reference="gaussian"), idx

    def mix_target(self, weights: torch.Tensor, num_positives: int, positive_log_w: Optional[torch.Tensor]) -> torch.Tensor:
        """Computes the weights of the target cat([pool, positives]) (line 7).

        :param weights: Normalised pool weights.
        :param num_positives: Number of positives.
        :param positive_log_w: Lineage log weights of the positives, or None for uniform.
        :return: Normalised target weights.
        """
        # Without gamma each positive weighs like a pool particle; with gamma, D^+ gets mass gamma in total
        cfg = self.abe
        if cfg.positive_mass is None:
            target_weights = torch.cat([len(weights) * weights, torch.ones(num_positives, device=self.device)])
            return target_weights / target_weights.sum()

        gamma = cfg.positive_mass if num_positives > 0 else 0.0
        pos = torch.full((num_positives,), 1.0 / max(1, num_positives), device=self.device)
        if positive_log_w is not None and positive_log_w.isfinite().any():
            pos = torch.softmax(positive_log_w, dim=0)

        return torch.cat([(1 - gamma) * weights, gamma * pos])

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

    def distill(self, bridge_endpoints: D, positives: D, anchor: Optional[D] = None) -> dict[str, Any]:
        """Distills the confidently valid bridge endpoints into the flow model within the trust region (line 12).

        :param bridge_endpoints: Samples of the bridge endpoint.
        :param positives: Verified positives, added to the safe endpoints.
        :param anchor: Model samples to reuse as anchor; any shortfall is sampled.
        :return: Diagnostics, plus the distillation "target" and its bridge count "target_bridge".
        """
        num_anchor = self.abe.distill_size - len(bridge_endpoints)
        if anchor is None:
            anchor = self.sample_model(num_anchor)
        else:
            k = min(len(anchor), num_anchor)
            anchor = take(anchor, torch.randperm(len(anchor))[:k])
            if k < num_anchor:
                anchor = cat([anchor, self.sample_model(num_anchor - k)])

        safe_endpoints = self.confidently_valid(bridge_endpoints)
        safe_anchor = self.confidently_valid(anchor)
        info: dict[str, Any] = {
            "safe_ends": safe_endpoints.float().mean().item() if len(bridge_endpoints) > 0 else 0.0,
            "safe_anchor": safe_anchor.float().mean().item() if len(anchor) > 0 else 0.0,
        }

        bridge_pool = cat([take(bridge_endpoints, safe_endpoints.nonzero().squeeze(1)), positives])
        if self.abe.trust == "mixture":
            # The mixture bound needs the anchor to be mu_theta itself, so it is not filtered
            anchor_pool = anchor
        else:
            anchor_pool = take(anchor, safe_anchor.nonzero().squeeze(1)) if safe_anchor.any() else bridge_pool
        if len(bridge_pool) == 0:
            bridge_pool = anchor_pool

        if len(bridge_pool) == 0:
            return {
                **info, "distill_steps": 0, "distill_moved": 0.0,
                "target": take(anchor, torch.arange(0)), "target_bridge": 0,
            }

        bridge_endpoints = take(bridge_pool, torch.randint(len(bridge_pool), (len(bridge_endpoints),), device=self.device))
        anchor = take(anchor_pool, torch.randint(len(anchor_pool), (len(anchor),), device=self.device))

        target = cat([bridge_endpoints, anchor])
        info.update(target=target, target_bridge=len(bridge_endpoints))
        if self.abe.trust == "mixture":
            num_bridge = len(bridge_endpoints)
            fixed_bridge = bridge_endpoints
            return {**info, **self.distill_mixture(
                lambda n: take(fixed_bridge, torch.randint(num_bridge, (n,), device=self.device)),
                anchor, num_bridge / max(1, len(target)), target=target.to("cpu"),
            )}

        return {**info, **self.distill_penalized(target.to("cpu"))}

    def distill_resampled(self, particles: D, weights: torch.Tensor, positives: D, anchor: D) -> dict[str, Any]:
        """Mixture distillation whose bridge part is a smoothed weighted particle set, not a fixed sample of it.

        :param particles: Bridge particles, e.g. the weighted pool or bridge endpoints.
        :param weights: Their weights, normalised or not.
        :param positives: Verified positives, added to the bridge part.
        :param anchor: Model samples for the anchor part.
        :return: Diagnostics.
        """
        cfg = self.abe
        safe = self.confidently_valid(particles).float()
        w = weights.to(self.device).float() * safe
        safe_mass = (w.sum() / weights.sum().clamp_min(1e-12)).item()
        info: dict[str, Any] = {"safe_ends": safe_mass}

        # Positives weigh as in the fixed-sample version: one draw each next to alpha N safe endpoints
        num_pos = len(positives)
        nominal = cfg.mixture_alpha * cfg.distill_size * safe_mass
        pos_share = num_pos / (nominal + num_pos) if num_pos > 0 else 0.0
        parts = [w / w.sum() * (1 - pos_share) if w.sum() > 0 else w]
        if num_pos > 0:
            parts.append(torch.full((num_pos,), pos_share / num_pos, device=self.device))
            if w.sum() == 0:
                parts[-1] = parts[-1] / pos_share
        pw = torch.cat(parts)
        points = cat([particles, positives]) if num_pos > 0 else particles

        keep = (pw > 0).nonzero().squeeze(1)
        if len(keep) == 0:
            return {**info, "distill_steps": 0, "distill_moved": 0.0, "mixture_alpha_eff": 0.0}

        points, pw = take(points, keep), pw[keep] / pw[keep].sum()
        ess = 1.0 / (pw ** 2).sum().item()
        alpha_eff = cfg.mixture_alpha * (min(1.0, ess / cfg.mixture_ess_ref) if cfg.mixture_ess_ref > 0 else 1.0)
        h = self._bridge_bandwidth(points)
        info.update(bridge_ess=ess, mixture_alpha_eff=alpha_eff, bridge_h=h, target_bridge=len(points))

        def sample_bridge(n: int) -> D:
            idx = torch.multinomial(pw, n, replacement=True)
            return self.disperse(take(points, idx), h, reference="gaussian")

        return {**info, **self.distill_mixture(sample_bridge, anchor.to(self.device), alpha_eff)}

    @torch.no_grad()
    def _bridge_bandwidth(self, points: D) -> float:
        """:return: mixture_bandwidth_scale times the median nearest-neighbour distance, at least smooth_bandwidth."""
        h = self.abe.smooth_bandwidth
        if self.abe.mixture_bandwidth_scale <= 0 or not isinstance(points, DDTensor) or len(points) < 2:
            return h

        x = self._flat(points)
        if len(x) > 2048:
            x = x[torch.randperm(len(x), device=x.device)[:2048]]
        d = torch.cdist(x, x)
        d.fill_diagonal_(float("inf"))
        return max(h, self.abe.mixture_bandwidth_scale * d.min(1).values.median().item())

    def distill_mixture(
        self, sample_bridge: Callable[[int], D], anchor: D, bridge_frac: float, target: Optional[D] = None,
    ) -> dict[str, Any]:
        """Trains by flow matching on alpha M_1 + (1 - alpha) mu_theta, whose KL to mu_theta is <= rho.

        :param sample_bridge: Draws n latents of the bridge part.
        :param anchor: Model samples of the anchor part.
        :param bridge_frac: Share of the bridge part in every batch, alpha or less.
        :param target: The whole fixed target; without the teacher, plain flow matching on it reproduces
            the original mixture exactly.
        :return: Diagnostics; the path KL is measured at the end unless distill_check_every is 0.
        """
        cfg = self.abe
        measure = cfg.distill_check_every > 0
        need_old = measure or cfg.mixture_teacher
        old_model = copy.deepcopy(self.base_model).eval().requires_grad_(False) if need_old else None

        info: dict[str, Any] = {"distill_steps": self.config.ft_steps, "mixture_alpha": cfg.mixture_alpha}
        if target is not None and not cfg.mixture_teacher:
            train_base_model(
                self.base_model,
                self._ft_optimizer(),
                [target],
                steps=self.config.ft_steps,
                batch_size=self.config.ft_batch_size,
                accumulate_steps=self.config.ft_accumulate_steps,
                pbar=False,
            )
        else:
            teacher = old_model if cfg.mixture_teacher else None
            info.update(self._train_mixture(sample_bridge, anchor, bridge_frac, teacher))
        self.base_model.eval()

        if not measure:
            return info

        kl = self.path_kl(old_model, self.base_model)
        info["distill_moved_raw"] = kl
        eta, backtracks = 1.0, 0
        if cfg.mixture_backtrack > 0 and kl > cfg.mixture_kl_tol * cfg.trust_radius:
            old_state = old_model.state_dict()
            new_state = {k: v.detach().clone() for k, v in self.base_model.state_dict().items()}
            while backtracks < cfg.mixture_backtrack and kl > cfg.mixture_kl_tol * cfg.trust_radius:
                eta *= 0.5
                backtracks += 1
                self.base_model.load_state_dict({
                    k: old_state[k] + eta * (v - old_state[k]) if v.is_floating_point() else v
                    for k, v in new_state.items()
                })
                kl = self.path_kl(old_model, self.base_model)

        info.update(distill_moved=kl, distill_eta=eta, distill_backtracks=backtracks)
        return info

    def _train_mixture(
        self, sample_bridge: Callable[[int], D], anchor: D, bridge_frac: float, teacher: Optional[BaseModel[D]],
    ) -> dict[str, float]:
        """Flow matching on the bridge part, and on the anchor part either flow matching or teacher regression.

        Every batch draws its bridge count from Binomial(batch_size, bridge_frac), so the bridge part has
        mass bridge_frac in expectation even when bridge_frac * batch_size < 1.

        :param sample_bridge: Draws n latents of the bridge part.
        :param anchor: Model samples of the anchor part.
        :param bridge_frac: Mixture weight of the bridge part.
        :param teacher: Frozen old model to regress the anchor part onto, or None for flow matching.
        :return: Mean per-sample losses of the two parts.
        """
        model = self.base_model
        bs = self.config.ft_batch_size
        accumulate_steps = self.config.ft_accumulate_steps
        frac = bridge_frac if len(anchor) > 0 else 1.0
        counts = torch.distributions.Binomial(bs, torch.tensor(float(frac))).sample((self.config.ft_steps,)).long()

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
                x1 = take(anchor, torch.randint(len(anchor), (n_anchor,), device=self.device)).to(self.device)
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

    def _frontier_starts(
        self, source: D, positives: D, has_data: bool, lineage_log_w: Optional[torch.Tensor],
    ) -> tuple[D, torch.Tensor, int]:
        """Picks the pool's start points: model samples plus positives resampled by acquisition.

        :param source: Model samples.
        :param positives: Verified positives.
        :param has_data: Whether any labels exist yet.
        :param lineage_log_w: Lineage log weights of the positives, or None.
        :return: Start points, the parent positive of each (-1 for a model sample), and the frontier size.
        """
        cfg = self.abe
        num_frontier = round(cfg.frontier_frac * cfg.pool_size) if len(positives) > 0 else 0
        starts = take(source, torch.arange(cfg.pool_size - num_frontier))
        start_parent = torch.full((cfg.pool_size - num_frontier,), -1, dtype=torch.long)
        if num_frontier == 0:
            return starts, start_parent, 0

        frontier_score, _ = self.acquisition(positives, has_data)
        if lineage_log_w is None:
            frontier_weights, _ = tilt_weights(frontier_score, cfg.tilt, cfg.ess_min)
        else:
            # Resampling by lineage weight is the particle system's resampling step, so no further correction
            frontier_weights, _ = tilt_weights_with_offset(frontier_score, cfg.tilt, cfg.ess_min, lineage_log_w)
        frontier_idx = torch.multinomial(frontier_weights, num_frontier, replacement=True)
        starts = cat([starts, take(positives, frontier_idx)])
        start_parent = torch.cat([start_parent, frontier_idx.cpu()])
        return starts, start_parent, num_frontier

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

        for i in range(num_iterations):
            with self._timer("eval"):
                metrics = {}
                if i % self.config.eval_every == 0:
                    metrics = self.eval_model(i)

            # The surrogate was updated on D_t at the end of the previous round (line 3)
            has_data = len(batches) > 0

            # Disperse under Q from the model and the frontier, and tilt towards acquisition (lines 4-6)
            with self._timer("disperse"):
                source = self.sample_model(cfg.pool_size)
                positives = self.positives(batches) if has_data else take(source, torch.arange(0))
                lineage_log_w = self.lineage_log_weight(has_data)
                starts, start_parent, num_frontier = self._frontier_starts(source, positives, has_data, lineage_log_w)

                states: list = []
                scale = math.sqrt(cfg.step_size * cfg.disperse_time)
                pool, path_log_w, path_info = self.disperse_path(
                    starts, scale, has_data,
                    (lambda k, x: states.append(x)) if (self._diagnose or cfg.lineage) else None,
                )
                pool_score, pool_feasible = self.acquisition(pool, has_data)
                weights, beta = tilt_weights_with_offset(
                    pool_score, cfg.tilt, cfg.ess_min, path_log_w, pool_feasible, cfg.ess_over_alive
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

            # Build the target from the tilted pool and the positives, and fit the bridge (lines 7-8)
            with self._timer("bridge"):
                target = cat([pool, positives])
                target_weights = self.mix_target(weights, len(positives), lineage_log_w)
                target_offset = torch.cat([
                    path_log_w,
                    lineage_log_w if lineage_log_w is not None else torch.zeros(len(positives), device=self.device),
                ])
                bridge_loss = self.fit_bridge(source, target, target_weights)

            # Propose candidates from the bridge endpoint (line 9)
            with self._timer("propose"):
                candidates, cand_idx = self.propose_indexed(cfg.proposal_size, target, target_weights)

            # Select a diverse batch with high acquisition (line 10)
            with self._timer("select"):
                cand_score, cand_feasible = self.acquisition(candidates, has_data)
                if not cand_feasible.any():
                    cand_feasible = torch.ones_like(cand_feasible)

                rank = cand_score
                if cfg.select_path_weight:
                    rank = beta * cand_score + target_offset[cand_idx]

                selected = greedy_diverse(
                    self.features(candidates),
                    rank.masked_fill(~cand_feasible, float("-inf")),
                    cfg.query_budget,
                    cfg.exclusion_radius,
                    self.distance,
                )

            # Query the verifier on the selected samples only (line 11)
            with self._timer("query"):
                batch = self.query(take(candidates, selected))
                total_samples += len(batch)
                total_valid_samples += batch.valids.int().sum().item()
                solved = self.problem.is_solved(batch)
                if solved and samples_to_solve is None:
                    samples_to_solve = total_samples

                query_diag = self.record_positives(
                    batch, cand_idx[selected], len(pool), start_parent, states, pool_cross, positives
                )
                if self._diagnose:
                    metrics.update(query_diag)
                    for k in totals:
                        totals[k] += query_diag[k]
                    if query_diag["query_A"] > query_diag["query_A_dirty"] and samples_to_solve_clean is None:
                        samples_to_solve_clean = total_samples

            batches.append(batch)

            with self._timer("visualize"):
                if not self.config.no_visualize:
                    self.visualize_iter(batch, i)

                metrics["queried"] = total_samples
                metrics["query_valid"] = batch.valids.float().mean().item()
                metrics["frontier"] = num_frontier
                metrics["pool_feasible"] = pool_feasible.float().mean().item()
                metrics["beta"] = beta
                metrics.update(path_info)
                metrics["ess"] = effective_sample_size(weights)
                metrics["ess_alive"] = metrics["ess"] * len(weights) / max(1, int(path_log_w.isfinite().sum()))
                metrics["bridge_loss"] = bridge_loss

            # Update the surrogate on D_{t+1} already, so the distillation filter sees the newest labels
            with self._timer("uncertainty_update"):
                if not self.config.no_uncertainty:
                    self.update_uncertainty_estimator(batches)

            # Distill the bridge into the flow model (line 12)
            with self._timer("finetune"):
                distill_positives = self.positives(batches)
                distill_weights = target_weights
                if cfg.lineage:
                    distill_weights, distill_positives, lineage_info = self.reprice_for_distill(
                        weights, path_log_w, states, positives, distill_positives
                    )
                    metrics.update(lineage_info)

                if cfg.trust == "mixture" and cfg.mixture_resample:
                    # The weighted pool itself, or bridge endpoints of the pool's model samples: no extra sampling
                    if cfg.bridge == "none":
                        particles, particle_w = target, distill_weights
                    else:
                        particles = self.simulate_bridge(source)  # type: ignore[arg-type]
                        particle_w = torch.ones(len(particles), device=self.device)
                    distilled = self.distill_resampled(particles, particle_w, distill_positives, source)
                else:
                    num_bridge = round(cfg.mixture_alpha * cfg.distill_size) if cfg.trust == "mixture" else cfg.distill_size
                    bridge_endpoints = self.propose(num_bridge, target, distill_weights)
                    # The mixture's anchor reuses the pool's model samples, which costs no extra sampling
                    anchor = source if cfg.trust == "mixture" else None
                    distilled = self.distill(bridge_endpoints, distill_positives, anchor=anchor)
                metrics.update({k: v for k, v in distilled.items() if k not in ("target", "target_bridge")})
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
        self, batch: Batch[D], target_idx: torch.Tensor, num_pool: int, start_parent: torch.Tensor,
        states: list, pool_cross: Optional[torch.Tensor], positives: D,
    ) -> dict[str, float]:
        """Appends the lineage (parent, path, cleanliness) of this round's new positives.

        :param batch: Queried batch.
        :param target_idx: Target index each query was resampled from.
        :param num_pool: Number of pool particles at the start of the target.
        :param start_parent: Parent positive of each pool particle (-1 for a model sample).
        :param states: Recorded pool paths.
        :param pool_cross: Whether each pool path crossed the shortcut region, or None.
        :param positives: Positives at the end of the target.
        :return: Query diagnostics on problems with a shortcut region, else nothing.
        """
        valid = batch.valids.to(self.device)
        new = valid.nonzero().squeeze(1)
        tidx = target_idx[new].tolist()
        first = len(self._lineage_parent)

        # A candidate resampled from D^+ has its source positive as parent and a jitter as path
        parents, own_cross = [], []
        for t in tidx:
            if 0 <= t < num_pool:
                parents.append(int(start_parent[t]))
                own_cross.append(bool(pool_cross[t]) if pool_cross is not None else False)
            else:
                parents.append(t - num_pool if t >= num_pool else -1)
                own_cross.append(False)

        clean = [not b and (p < 0 or self._pos_clean[p]) for p, b in zip(parents, own_cross)]
        self._lineage_parent.extend(parents)
        self._pos_clean.extend(clean)

        if self.abe.lineage and len(new) > 0:
            t = torch.tensor(tidx, device=self.device)
            gidx = torch.arange(first, first + len(new), device=self.device)
            from_pool = (t >= 0) & (t < num_pool)
            if from_pool.any():
                self._lineage_paths.append((gidx[from_pool], [take(s, t[from_pool]) for s in states]))

            from_pos = t >= num_pool
            if from_pos.any():
                ends = take(batch.latents.to(self.device), new[from_pos])
                self._lineage_paths.append((gidx[from_pos], [take(positives, t[from_pos] - num_pool), ends]))

        if not self._diagnose:
            return {}

        in_A = self.problem.in_target(batch.samples).to(self.device)[new].tolist()
        return {
            "query_A": sum(in_A),
            "query_A_cross": sum(a and b for a, b in zip(in_A, own_cross)),
            "query_A_dirty": sum(a and not c for a, c in zip(in_A, clean)),
        }

    def reprice_for_distill(
        self, weights: torch.Tensor, path_log_w: torch.Tensor, states: list, positives: D, all_positives: D,
    ) -> tuple[torch.Tensor, D, dict[str, float]]:
        """Re-prices the round's target under the just-updated surrogate and drops dead lineages.

        :param weights: Normalised pool weights.
        :param path_log_w: Path log weights the pool was weighted with.
        :param states: Recorded pool paths.
        :param positives: Positives in this round's target.
        :param all_positives: All positives, incl. this round's.
        :return: Distillation weights, the surviving positives, and diagnostics.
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

        lineage_pos = lineage[: len(positives)] if lineage is not None else None
        distill_weights = self.mix_target(new_weights, len(positives), lineage_pos)

        info = {"repriced_mass": (new_weights - weights).abs().sum().item() / 2}
        if lineage is not None and len(lineage) > 0:
            keep = lineage.isfinite()
            info["lineage_alive"] = keep.float().mean().item()
            all_positives = take(all_positives, keep.nonzero().squeeze(1))

        return distill_weights, all_positives, info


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


def tilt_weights(
    score: torch.Tensor,
    beta: float,
    ess_min: float,
    feasible: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, float]:
    """Computes weights w ~ exp(beta score) on feasible points, bisecting beta down to meet the ESS floor.

    :param score: Score per particle.
    :param beta: Tilt.
    :param ess_min: Floor on ESS as a fraction of the particles.
    :param feasible: Feasibility mask, or None for all feasible.
    :return: Normalised weights and the beta used.
    """
    if feasible is None or not feasible.any():
        feasible = torch.ones_like(score, dtype=torch.bool)

    def weights_at(b: float) -> torch.Tensor:
        return torch.softmax((b * score).masked_fill(~feasible, float("-inf")), dim=0)

    weights = weights_at(beta)
    if effective_sample_size(weights) >= ess_min:
        return weights, beta

    lo, hi = 0.0, beta
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        if effective_sample_size(weights_at(mid)) >= ess_min:
            lo = mid
        else:
            hi = mid

    return weights_at(lo), lo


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
    parser.add_argument("--abe_positive_mass", type=float, default=defaults.positive_mass,
                        help="gamma, total mass of the positives in the target; unset weighs each like a pool particle")
    parser.add_argument("--abe_select_path_weight", action="store_true",
                        help="Rank candidates by beta alpha + log w")
    parser.add_argument("--abe_diagnostic_substeps", type=int, default=defaults.diagnostic_substeps)
    parser.add_argument("--abe_feasibility_weight", type=float, default=defaults.feasibility_weight, help="lambda")
    parser.add_argument("--abe_tilt", type=float, default=defaults.tilt, help="beta_t")
    parser.add_argument("--abe_ess_min", type=float, default=defaults.ess_min, help="As a fraction of the pool size")
    parser.add_argument("--abe_pool_size", type=int, default=defaults.pool_size, help="N")
    parser.add_argument("--abe_smooth_bandwidth", type=float, default=defaults.smooth_bandwidth)
    parser.add_argument("--abe_bridge", type=str, choices=["cfm", "none"], default=defaults.bridge)
    parser.add_argument("--abe_bridge_steps", type=int, default=defaults.bridge_steps)
    parser.add_argument("--abe_bridge_batch_size", type=int, default=defaults.bridge_batch_size)
    parser.add_argument("--abe_bridge_lr", type=float, default=defaults.bridge_lr)
    parser.add_argument("--abe_proposal_size", type=int, default=defaults.proposal_size, help="B'")
    parser.add_argument("--abe_query_budget", type=int, default=defaults.query_budget, help="B")
    parser.add_argument("--abe_exclusion_radius", type=float, default=defaults.exclusion_radius, help="delta")
    parser.add_argument("--abe_safety_weight", type=float, default=defaults.safety_weight, help="lambda_s")
    parser.add_argument("--abe_trust", type=str, choices=["penalty", "mixture"], default=defaults.trust)
    parser.add_argument("--abe_trust_radius", type=float, default=defaults.trust_radius, help="rho")
    parser.add_argument("--abe_trust_coef", type=float, default=defaults.trust_coef, help="mu")
    parser.add_argument("--abe_distill_size", type=int, default=defaults.distill_size)
    parser.add_argument("--abe_distill_check_every", type=int, default=defaults.distill_check_every)
    parser.add_argument("--abe_trust_samples", type=int, default=defaults.trust_samples)
    parser.add_argument("--abe_mixture_teacher", action=argparse.BooleanOptionalAction, default=defaults.mixture_teacher,
                        help="'mixture': regress the anchor onto the frozen old model's velocity instead of its samples")
    parser.add_argument("--abe_mixture_backtrack", type=int, default=defaults.mixture_backtrack,
                        help="'mixture': max halvings of the parameter step while the path KL exceeds tol * rho; 0 disables")
    parser.add_argument("--abe_mixture_kl_tol", type=float, default=defaults.mixture_kl_tol)
    parser.add_argument("--abe_mixture_resample", action=argparse.BooleanOptionalAction, default=defaults.mixture_resample,
                        help="'mixture': draw fresh smoothed bridge points every batch from the weighted particles")
    parser.add_argument("--abe_mixture_bandwidth_scale", type=float, default=defaults.mixture_bandwidth_scale,
                        help="Bandwidth h as a multiple of the particles' median NN spacing; 0 keeps smooth_bandwidth")
    parser.add_argument("--abe_mixture_ess_ref", type=float, default=defaults.mixture_ess_ref,
                        help="alpha_eff = alpha min(1, ESS / ref) for the resampled bridge; 0 disables")


if __name__ == "__main__":
    parser = build_parser(add_extra_args)
    args = parser.parse_args()
    main(args)
