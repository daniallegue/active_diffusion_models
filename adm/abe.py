"""Active Bridge Expansion (ABE), Algorithm 1 of the v8 paper.

Each round t:

    3  fit the validity surrogate (mu_hat_t, sigma_t) on phi(D_t)
    4  EXPLORE: draw queries from the half-bridge
           Q_t^exp ∝ R_t exp(beta_t [sigma_t - alpha_t psi_t]),  R_t = p_t^phi Gamma,
           psi_t = (mu_hat_t + lambda sigma_t)_-,
       B - 1 of them from the dispersed pool, plus one reserved query argmax_{S_t} sigma_t
    5  QUERY the verifier and append the accepted designs to D^+_{t+1}
    6  FORM the verified target q_t = sum_y w_t(y) (delta_phi(y) * K), w_t balanced over
       the R_sep-groups of D^+_{t+1}
    7  EXPAND: fit theta_{t+1} to the bridge p_t^phi -> q_t, i.e. flow matching on q_t from theta_t

D^+_0 holds the valid samples of the pretrained model (line 1); D_0 is empty, so the surrogate only
ever sees queried designs.
"""

from typing import Any, Callable, Literal, Optional
from dataclasses import dataclass
import argparse
import math
import warnings

import torch
from diffusiongym import D, DDTensor, DummyReward

from .ctmc import CLOCKS, CTMCDisperser, CTMCReference, TwistNet, fit_twist, make_clock, per_particle, positive_stable
from .explore import ExploreLoop, build_loop, build_parser
from .dispersal import bridge_points, per_step_scale, simulate_path
from .utils import Batch, write_video


# Per-round metrics kept in the summary when the problem defines a shortcut region
HISTORY_KEYS = (
    "mu_band", "mu_band_A", "mu_cross_A", "mu_A", "pool_band", "pool_cross", "pool_left", "band_known",
    "beta", "ess", "psi_mass", "query_valid", "query_A", "query_A_cross", "groups", "certified",
)


@dataclass(frozen=True)
class ABEConfig:
    """Hyperparameters of ABE; CLI flags are the field names prefixed with `abe_`."""

    # Dispersal kernel Gamma of the reference R_t = p_t^phi Gamma
    step_size: float = 0.05          # eps, diffusion coefficient of Gamma
    disperse_time: float = 1.0       # tau, time the model samples are dispersed for
    reference: Literal["gaussian", "student", "levy", "poisson", "adaptive", "ctmc"] = "gaussian"  # "ctmc" jumps categorical fields
    reference_df: float = 2.0        # degrees of freedom of "student"
    reference_alpha: float = 1.5     # stability index of "levy", in (0, 2]
    disperse_steps: int = 1          # increments of the dispersal; same endpoint law, finer crossing diagnostics
    jump_rate: float = 0.2           # Poisson rate of jumps per unit time of "poisson"
    jump_scale: float = 1.0          # std of each jump of "poisson"
    max_jump: float = 5.0            # cap on the norm of a dispersal step, for heavy tails

    # Adaptive step size ("adaptive"): Gamma's clock is learned from which step sizes open new R_sep groups
    adapt_bins: int = 12             # step sizes, log-spaced from s/4 to max_jump
    adapt_floor: float = 0.1         # mass kept on the Levy clock, so Gamma_t >= floor * Gamma_levy (reachability)
    adapt_decay: float = 0.9         # per-round discount of the discovery counts
    adapt_signal: Literal["groups", "distance"] = "groups"  # a new group scores 1, or its distance to the nearest / R_sep

    # CTMC dispersal
    ctmc_clock: Literal["gaussian", "levy", "student", "poisson"] = "gaussian"  # see ctmc.make_clock
    ctmc_topology: Literal["none", "heat"] = "none"  # "heat" smooths per-atom/bond clocks over the molecule
    ctmc_heat_time: float = 1.0      # s of the heat kernels exp(-s L)

    # Twist of the CTMC dispersal, a learned proposal with an exact correction
    twist: bool = False
    twist_steps: int = 200           # log-variance steps per round
    twist_batch_size: int = 256      # paths per step
    twist_lr: float = 1e-3
    twist_hidden: int = 64
    twist_layers: int = 3

    # Half-bridge (line 4)
    pool_size: int = 1024            # N, particles of R_t per round
    tilt: float = 5.0                # beta_t
    cost_weight: float = 1.0         # alpha_t, weight of the soft invalidity cost psi_t
    cost_lambda: float = 0.25        # lambda in psi_t = (mu_hat + lambda sigma)_-; Lemma A.7 needs lambda >= c_t
    cost_scale: Literal["margin", "probability", "calibrated"] = "margin"  # units of psi_t; see half_bridge_score
    explore_weight: float = 1.0      # weight of sigma_t in the score; sigma predicts INVALID on molecules
    calib_min: int = 64              # queries of each class before "calibrated" trusts its Platt fit
    ess_min: float = 0.1             # floor on ESS(w) / N; beta_t is lowered to meet it and the realised value logged
    query_budget: int = 16           # B, incl. the reserved query
    exclusion_radius: float = 0.05   # delta, of the net the certified set is stored on

    # Reserved uncertainty query on the certified set S_t
    reserved_query: bool = True
    confidence: float = 0.25         # c_t, calibration width
    lipschitz: float = 10.0          # L, of the validity function in the metric of phi

    # Verified target (line 6) and update (line 7)
    init_samples: int = 1024         # draws of mu_theta_0 verified for D^+_0 (line 1)
    sep_radius: float = 0.1          # R_sep, resolution of the balanced weighting
    smooth_bandwidth: float = 0.02   # bandwidth h of the smoothing kernel K
    fit_steps: int = 300             # fine-tuning steps per round towards q_t (line 7); more lowers eps_fit

    # Diagnostics
    diagnostic_substeps: int = 8     # Brownian bridge points between states for crossing diagnostics

    def __post_init__(self):
        """Validates the combination of options."""
        if not (0 < self.step_size < 1):
            raise ValueError(f"step_size must be in (0, 1), got {self.step_size}")

        if self.disperse_steps < 1:
            raise ValueError(f"disperse_steps must be at least 1, got {self.disperse_steps}")

        if self.reference == "adaptive":
            if self.disperse_steps != 1:
                raise ValueError("the adaptive reference draws one step size per particle, so it needs disperse_steps=1")

            if self.adapt_signal not in ("groups", "distance"):
                raise ValueError(f"unknown adapt_signal {self.adapt_signal!r}")

            if self.adapt_bins < 2 or not (0 < self.adapt_floor <= 1) or not (0 < self.adapt_decay <= 1):
                raise ValueError("adaptive needs adapt_bins >= 2, adapt_floor in (0, 1] and adapt_decay in (0, 1]")

        if self.ctmc_clock != "gaussian" and self.reference != "ctmc":
            raise ValueError(f"ctmc_clock={self.ctmc_clock!r} only acts on reference='ctmc'")

        if self.ctmc_topology != "none" and self.reference != "ctmc":
            raise ValueError(f"ctmc_topology={self.ctmc_topology!r} only acts on reference='ctmc'")

        if self.ctmc_heat_time < 0:
            raise ValueError(f"ctmc_heat_time must be non-negative, got {self.ctmc_heat_time}")

        if self.twist and self.reference != "ctmc":
            raise ValueError("the twist is a proposal for the CTMC reference and needs reference='ctmc'")

        if not (0 < self.ess_min <= 1):
            raise ValueError(f"ess_min must be in (0, 1], got {self.ess_min}")

        if self.query_budget < 1:
            raise ValueError(f"query_budget must be at least 1, got {self.query_budget}")

        if self.cost_weight < 0 or self.cost_lambda < 0 or self.confidence < 0:
            raise ValueError("cost_weight, cost_lambda and confidence must be non-negative")

        if self.fit_steps < 1:
            raise ValueError(f"fit_steps must be at least 1, got {self.fit_steps}")

        if self.lipschitz <= 0 or self.sep_radius <= 0:
            raise ValueError("lipschitz and sep_radius must be positive")

        if self.cost_lambda < self.confidence:
            warnings.warn(
                f"cost_lambda={self.cost_lambda} < confidence={self.confidence}: psi_t may then penalise "
                "valid designs (Lemma A.7 needs lambda >= c_t)",
                RuntimeWarning,
                stacklevel=2,
            )

    @staticmethod
    def construct_from_args(args: argparse.Namespace | dict) -> "ABEConfig":
        """Builds the config from the `abe_`-prefixed CLI arguments; unknown keys are ignored.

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

    # ABE has different phases than ActFlow
    TIMING_HEADS = [
        "iteration", "eval", "disperse", "select", "query", "visualize", "finetune",
        "uncertainty_update", "checkpoint",
    ]

    def __init__(self, *args: Any, abe_config: ABEConfig, **kwargs: Any):
        """Sets up the loop.

        :param args: Arguments of ExploreLoop.
        :param abe_config: ABE hyperparameters.
        :param kwargs: Keyword arguments of ExploreLoop.
        """
        super().__init__(*args, **kwargs)
        self.abe = abe_config

        x, sample_kwargs = self.base_model.sample_p0(1)
        if len(sample_kwargs) > 0:
            raise ValueError("ABE only supports unconditional problem setups")

        self._surrogate_fitted = False

        # Per round: the queries, their labels, and (mu_hat, sigma) at query time, to rebuild the surrogate offline
        self._trace: list[dict[str, Any]] = []

        # Verified designs D^+ with their features and balanced groups (line 6)
        self._pos: Optional[D] = None
        self._pos_feats: Optional[torch.Tensor] = None
        self._pos_group = torch.zeros(0, dtype=torch.long, device=self.device)
        self._centres: Optional[torch.Tensor] = None

        # Certified set S_t, stored on a delta-net, as points and their features
        self._cert: Optional[D] = None
        self._cert_feats: Optional[torch.Tensor] = None
        self._cert_queried: Optional[torch.Tensor] = None
        self._platt: Optional[tuple[float, float]] = None

        # Oracle crossing diagnostics, on problems with a shortcut region
        self._diagnose = isinstance(x, DDTensor) and hasattr(self.problem, "in_shortcut")
        self._diag_gen = torch.Generator().manual_seed(torch.initial_seed() % 2**63)

        # The CTMC reference is frozen at the first dispersal, to the pretrained model's marginals
        self.ctmc_reference: Optional[CTMCReference] = None
        self.twist: Optional[TwistNet] = None
        self._ctmc_paths: Optional[Any] = None  # record of the last dispersal, for the twist
        if self.abe.reference == "ctmc" and self.abe.twist:
            num_classes, _ = self.problem.categorical_fields()
            self.twist = TwistNet(num_classes, self.abe.twist_hidden, self.abe.twist_layers).to(self.device).eval()
            self.twist_opt = torch.optim.Adam(self.twist.parameters(), lr=self.abe.twist_lr)

        # Learned step-size law of the adaptive reference
        self.adaptive: Optional[AdaptiveClock] = None
        if self.abe.reference == "adaptive":
            self.adaptive = AdaptiveClock(math.sqrt(self.abe.step_size * self.abe.disperse_time), self.abe, self.device)

        if isinstance(x, DDTensor):
            self.latent_shape = x.data.shape[1:]

    @property
    def device(self) -> torch.device:
        """:return: Device of the flow model."""
        return self.base_model.device

    # ------------------------------------------------------------------ resuming

    def extra_state(self) -> dict[str, Any]:
        """Collects what ABE carries between rounds: D^+, the certified set, the trace, and the references.

        :return: A picklable dict for `load_extra_state`.
        """
        state: dict[str, Any] = {
            "surrogate_fitted": self._surrogate_fitted,
            "trace": self._trace,
            "pos": self._pos,
            "pos_feats": self._pos_feats,
            "pos_group": self._pos_group,
            "centres": self._centres,
            "cert": self._cert,
            "cert_feats": self._cert_feats,
            "cert_queried": self._cert_queried,
            "platt": self._platt,
            "diag_gen": self._diag_gen.get_state(),
            "ctmc": None,
            "twist": None,
            "adaptive": None,
        }
        if self.ctmc_reference is not None:
            ref = self.ctmc_reference
            state["ctmc"] = {"rates": ref.rates, "pi": [ref.pi[f, :k] for f, k in enumerate(ref.num_classes)]}

        if self.twist is not None:
            state["twist"] = {"net": self.twist.state_dict(), "opt": self.twist_opt.state_dict()}

        if self.adaptive is not None:
            a = self.adaptive
            state["adaptive"] = {k: getattr(a, k) for k in ("grid", "prior", "weights", "queries", "found", "last")}

        return state

    def load_extra_state(self, state: dict[str, Any], progress: dict[str, Any]):
        """Restores what `extra_state` saved.

        :param state: The saved dict.
        :param progress: The saved progress; unused, as the batches are restored by the base class.
        """
        dev = self.device

        def back(x: Any) -> Any:
            return None if x is None else x.to(dev)

        self._surrogate_fitted = state["surrogate_fitted"]
        self._trace = state["trace"]
        self._pos, self._pos_feats, self._pos_group = back(state["pos"]), back(state["pos_feats"]), state["pos_group"].to(dev)
        self._centres = back(state["centres"])
        self._cert, self._cert_feats, self._cert_queried = back(state["cert"]), back(state["cert_feats"]), back(state["cert_queried"])
        self._platt = state["platt"]
        self._diag_gen.set_state(state["diag_gen"])

        if state["ctmc"] is not None:
            self.ctmc_reference = CTMCReference(state["ctmc"]["rates"].tolist(), state["ctmc"]["pi"], dev)

        if state["twist"] is not None and self.twist is not None:
            self.twist.load_state_dict(state["twist"]["net"])
            self.twist_opt.load_state_dict(state["twist"]["opt"])

        if state["adaptive"] is not None and self.adaptive is not None:
            for k, v in state["adaptive"].items():
                setattr(self.adaptive, k, back(v))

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

    # ------------------------------------------------------------------ reference R_t = p_t Gamma

    def disperse(self, x: D, scale: float, reference: Optional[str] = None, cfg: Optional[ABEConfig] = None) -> D:
        """Displaces latents once under Gamma, as the problem setup defines.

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
            return sample_reference(n, d, scale, ref_cfg, self.device, reference, self.adaptive)

        # Setups that run the reference's clock on their own geometry, e.g., Brownian motion on a
        # surface, read the reference and its random variance off `noise`
        noise.reference = reference or ref_cfg.reference  # type: ignore[attr-defined]
        noise.clock = lambda n: sample_clock(n, scale, ref_cfg, self.device, reference, self.adaptive)  # type: ignore[attr-defined]
        return self.problem.disperse(self.env, x, scale, noise)

    def smooth(self, x: D) -> D:
        """Applies the smoothing kernel K of the verified target.

        :param x: Latents.
        :return: Smoothed latents.
        """
        return self.disperse(x, self.abe.smooth_bandwidth, reference="gaussian")

    def disperse_path(self, x: D, monitor: Optional[Callable[[int, D], None]] = None) -> tuple[D, torch.Tensor, dict[str, float]]:
        """Draws from R_t: disperses model samples under Gamma.

        :param x: Model samples.
        :param monitor: Called as monitor(k, state) on every state.
        :return: Endpoints, log weights against R_t (zero), and diagnostics.
        """
        if self.abe.reference == "ctmc":
            return self.disperse_ctmc_path(x, monitor)

        scale = math.sqrt(self.abe.step_size * self.abe.disperse_time)
        end = simulate_path(x, scale, self.abe.disperse_steps, lambda y, s, c: self.disperse(y, s, cfg=c), self.abe, monitor)
        return end, torch.zeros(len(x), device=self.device), {}

    def disperse_ctmc_path(self, x: D, monitor: Optional[Callable[[int, D], None]] = None) -> tuple[D, torch.Tensor, dict[str, float]]:
        """Disperses under the CTMC reference and keeps the paths for the twist.

        :param x: Model samples.
        :param monitor: Called as monitor(k, state) on every state.
        :return: Endpoints, twist log correction, and diagnostics.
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
        end = simulate_path(x, 1.0, cfg.disperse_steps, disperser, cfg, monitor)
        self._ctmc_paths = disperser.record

        log_ratio = disperser.log_ratio if disperser.log_ratio is not None else torch.zeros(len(x))
        log_ratio = log_ratio.to(self.device)
        info = {"twist_log_ratio_std": log_ratio.std().item() if len(log_ratio) > 1 else 0.0}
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
        return end, log_ratio, info

    def heat_clock_map(self, state: Any) -> Any:
        """Builds the problem's heat-kernel clock map.

        :param state: Categorical state.
        :return: The ClockMap.
        """
        return self.problem.heat_clock_map(state, self.abe.ctmc_heat_time)

    def fit_twist_on_pool(self, logits: torch.Tensor) -> dict[str, float]:
        """Fits the twist on this round's paths towards the half-bridge's terminal tilt.

        :param logits: beta_t (sigma_t - alpha_t psi_t) of the pool.
        :return: The twist loss, or nothing without a twist.
        """
        if self.twist is None or self._ctmc_paths is None:
            return {}

        record, self._ctmc_paths = self._ctmc_paths, None
        loss = fit_twist(
            self.twist, self.twist_opt, self.ctmc_reference, record, logits, self.abe.twist_steps, self.abe.twist_batch_size,
        )
        return {"twist_loss": loss}

    # ------------------------------------------------------------------ surrogate and half-bridge

    @torch.no_grad()
    def features(self, x: D) -> torch.Tensor:
        """Computes phi, from the problem setup or else the uncertainty estimator.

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
    def surrogate(self, x: D) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluates (mu_hat_t, sigma_t), with sigma_t a standard deviation whatever the estimator returns.

        :param x: Latents.
        :return: Mean and width of shape (n,).
        """
        mean, uncert = self.uncertainty.mean_and_uncertainty(x)
        mean, uncert = mean.to(self.device), uncert.to(self.device)
        if getattr(self.uncertainty, "returns_variance", False):
            uncert = uncert.clamp_min(0).sqrt()

        return mean, uncert

    @property
    def _psi_threshold(self) -> float:
        """:return: The psi_t above which a design counts as penalised, matched to the cost scale."""
        return 0.5 if self.abe.cost_scale in ("probability", "calibrated") else 0.0

    def fit_calibration(self) -> dict[str, float]:
        """Platt-scales mu_hat to p(valid), so psi_t's threshold follows the data instead of sitting at zero.

        The surrogate is fit on +-0.5 labels of which most are positive, so mu_hat regresses well above zero
        -- on QM9 it is +0.33 +- 0.10 and negative on 0.25% of queries, which is why (mu_hat + lambda sigma)_-
        never fires however well mu_hat ranks. A two-parameter logistic on the (mu_hat, valid) pairs already
        in the trace puts the decision boundary where the classes actually balance.

        The pairs are the mu_hat recorded when each design was queried, not what today's surrogate would say,
        so the fit lags the GP by design: it is a running calibration set, and refitting it needs no labels.

        :return: Diagnostics, empty until both classes are represented `calib_min` times.
        """
        mu, y = [], []
        for e in self._trace:
            if "mu" in e:
                mu += e["mu"].tolist()
                y += [float(v) for v in e["valid"]]
        if len(mu) < self.abe.calib_min:
            return {}

        x = torch.tensor(mu, device=self.device)
        t = torch.tensor(y, device=self.device)
        if min(t.sum().item(), (1 - t).sum().item()) < 2:
            return {}

        # Standardised input, so the two parameters are on comparable scales for the optimiser
        mu_m, mu_s = x.mean(), x.std().clamp_min(1e-6)
        z = (x - mu_m) / mu_s
        a = torch.zeros(1, device=self.device, requires_grad=True)
        b = torch.zeros(1, device=self.device, requires_grad=True)
        opt = torch.optim.LBFGS([a, b], max_iter=100, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(a * z + b, t)
            loss.backward()
            return loss

        opt.step(closure)  # type: ignore[arg-type]
        with torch.no_grad():
            # Fold the standardisation back in, so the stored pair applies to raw mu_hat
            self._platt = (float(a / mu_s), float(b - a * mu_m / mu_s))
            p = torch.sigmoid(a * z + b)
            return {"calib_a": self._platt[0], "calib_b": self._platt[1],
                    "calib_brier": ((p - t) ** 2).mean().item()}

    @torch.no_grad()
    def half_bridge_score(self, x: D) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Computes the terminal reward sigma_t - alpha_t psi_t of the half-bridge (line 4).

        Two scales for psi_t:

        - "margin", the default: psi_t = (mu_hat + lambda sigma)_-, in the units of the +-0.5 labels. It is
          zero wherever the pessimistic estimate is non-negative, so a surrogate whose mu_hat never goes
          negative never penalises anything, whatever its confidence.
        - "probability": psi_t = Phi(-lambda - mu_hat / sigma), the posterior probability that a design is
          invalid, with lambda holding the threshold back by lambda standard deviations exactly as it does in
          the margin form. It is scale-free, so it is readable across problems and unaffected by a mis-scaled
          prior variance, and it exceeds 1/2 exactly where the margin form is positive. It is never exactly
          zero, so alpha_t weighs a penalty that is always on.
        - "calibrated": psi_t = p(invalid | mu_hat) from `fit_calibration`, with lambda a logit-scale margin.
          Unlike the other two it does not assume the decision boundary is mu_hat = 0, which on an
          imbalanced label set it is not. Falls back to "margin" until the Platt fit exists.

        :param x: Latents.
        :return: Score, sigma_t and psi_t of shape (n,); all zero without a fitted surrogate.
        """
        if not self._surrogate_fitted:
            zeros = torch.zeros(len(x), device=self.device)
            return zeros, zeros, zeros

        mean, sigma = self.surrogate(x)
        if self.abe.cost_scale == "calibrated" and self._platt is not None:
            a, b = self._platt
            psi = torch.sigmoid(-(a * mean + b) - self.abe.cost_lambda)
        elif self.abe.cost_scale == "probability":
            z = mean / sigma.clamp_min(1e-6)
            psi = torch.distributions.Normal(0.0, 1.0).cdf(-self.abe.cost_lambda - z)
        else:
            psi = (-(mean + self.abe.cost_lambda * sigma)).clamp_min(0)
        return self.abe.explore_weight * sigma - self.abe.cost_weight * psi, sigma, psi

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

    # ------------------------------------------------------------------ certified set S_t

    def _add_to_net(self, x: D, feats: torch.Tensor, queried: bool = False):
        """Adds points to the certified set, skipping any within delta of a stored point or of each other.

        :param x: Latents.
        :param feats: Their features.
        :param queried: Whether these points have already gone to the verifier, so the reserved query skips them.
        """
        if len(x) == 0:
            return

        keep = torch.ones(len(x), dtype=torch.bool, device=self.device)
        if self._cert_feats is not None and len(self._cert_feats) > 0:
            keep = self.distance(feats, self._cert_feats).min(1).values >= self.abe.exclusion_radius

        idx = keep.nonzero().squeeze(1)
        if len(idx) == 0:
            return

        picked = idx[greedy_diverse(feats[idx], torch.zeros(len(idx), device=self.device), len(idx),
                                    self.abe.exclusion_radius, self.distance)]
        x, feats = take(x, picked), feats[picked]
        self._cert = x if self._cert is None else cat([self._cert, x])
        self._cert_feats = feats if self._cert_feats is None else torch.cat([self._cert_feats, feats])
        flags = torch.full((len(x),), queried, dtype=torch.bool, device=self.device)
        self._cert_queried = flags if self._cert_queried is None else torch.cat([self._cert_queried, flags])

    @torch.no_grad()
    def grow_certified(self, candidates: D) -> int:
        """Takes one reachability step: adds every candidate z with mu_hat(z') - c sigma(z') >= L d(z, z') for some z' in S.

        :param candidates: Latents to test, e.g., this round's pool.
        :return: Number of candidates found reachable.
        """
        if self._cert is None or not self._surrogate_fitted or len(candidates) == 0:
            return 0

        mean, sigma = self.surrogate(self._cert)
        radius = (mean - self.abe.confidence * sigma) / self.abe.lipschitz
        src = radius > 0
        if not src.any():
            return 0

        feats = self.features(candidates)
        reach = (self.distance(feats, self._cert_feats[src]) <= radius[src][None]).any(1)
        idx = reach.nonzero().squeeze(1)
        self._add_to_net(take(candidates, idx), feats[idx])
        return len(idx)

    @torch.no_grad()
    def reserved(self) -> Optional[D]:
        """Picks the reserved query argmax_{z in S_t} sigma_t(z), over the points S_t not already verified.

        S_t collects both this round's reachable candidates and every verified design, so without the mask the
        argmax re-queries a known-valid molecule whenever reachability finds nothing: a wasted query whose
        answer is already in D^+. Returning None instead hands that query back to the pool.

        :return: One latent, or None without a surrogate, a certified set, or an unqueried point in it.
        """
        if not self.abe.reserved_query or self._cert is None or not self._surrogate_fitted:
            return None

        fresh = (~self._cert_queried).nonzero().squeeze(1)
        if len(fresh) == 0:
            return None

        _, sigma = self.surrogate(take(self._cert, fresh))
        pick = fresh[sigma.argmax()]
        self._cert_queried[pick] = True
        return take(self._cert, pick.reshape(1))

    # ------------------------------------------------------------------ verified target q_t

    def add_positives(self, x: D):
        """Appends verified designs to D^+ and assigns each to a group greedily, in order of arrival (Lemma A.16).

        A design opens a new group if it is farther than R_sep from every group centre; otherwise it joins
        the nearest. The centres are R_sep-separated, so their number is at most the packing number.

        :param x: Verified designs.
        :return: Per design, 0 if it joined a group, else its distance to the nearest earlier centre (R_sep if none).
        """
        if len(x) == 0:
            return torch.zeros(0, device=self.device)

        feats = self.features(x)
        groups, opened = [], []
        centres = self._centres if self._centres is not None else feats[:0]
        for j in range(len(x)):
            f = feats[j:j + 1]
            if len(centres) > 0:
                d = self.distance(f, centres)[0]
                k = int(d.argmin())
                if d[k] <= self.abe.sep_radius:
                    groups.append(k)
                    opened.append(0.0)
                    continue

            opened.append(float(d[k]) if len(centres) > 0 else self.abe.sep_radius)
            centres = torch.cat([centres, f])
            groups.append(len(centres) - 1)

        self._centres = centres
        self._pos = x if self._pos is None else cat([self._pos, x])
        self._pos_feats = feats if self._pos_feats is None else torch.cat([self._pos_feats, feats])
        self._pos_group = torch.cat([self._pos_group, torch.tensor(groups, dtype=torch.long, device=self.device)])
        self._add_to_net(x, feats, queried=True)
        return torch.tensor(opened, device=self.device)

    def balanced_weights(self) -> torch.Tensor:
        """Computes w_t (Definition A.15): mass 1/M_t per group, split uniformly inside it.

        :return: Weights of D^+, summing to one.
        """
        counts = torch.bincount(self._pos_group)
        num_groups = int((counts > 0).sum())
        return 1.0 / (num_groups * counts[self._pos_group].float())

    def fit_to_target(self) -> dict[str, float]:
        """Fits theta_{t+1} to q_t by flow matching from theta_t, drawing fresh smoothed designs every batch (line 7).

        :return: Diagnostics.
        """
        if self._pos is None or len(self._pos) == 0:
            self.logger.warning("D^+ is empty, so there is no verified target to fit")
            return {"fit_loss": float("nan")}

        model = self.base_model
        weights = self.balanced_weights()
        bs = self.config.ft_batch_size
        accumulate_steps = self.config.ft_accumulate_steps
        opt = torch.optim.AdamW(model.parameters(), lr=self.config.ft_lr, weight_decay=self.config.ft_weight_decay)

        loss_sum = 0.0
        model.train()
        opt.zero_grad()
        for step in range(1, self.abe.fit_steps + 1):
            idx = torch.multinomial(weights, bs, replacement=True)
            x1 = self.smooth(take(self._pos, idx)).to(self.device)
            loss = model.train_loss(x1).mean()
            (loss / accumulate_steps).backward()
            if step % accumulate_steps == 0:
                # Same clipping as `train_base_model`
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
                opt.step()
                opt.zero_grad()

            loss_sum += loss.item()

        model.eval()
        return {"fit_loss": loss_sum / max(1, self.abe.fit_steps), "target_ess": 1.0 / weights.pow(2).sum().item()}

    # ------------------------------------------------------------------ verifier

    def query(self, x: D) -> Batch[D]:
        """Queries the verifier (line 5).

        :param x: Latents to query.
        :return: Batch with validity labels.
        """
        latents = x.to("cpu")
        samples = self.base_model.postprocess(latents.to(self.device)).to("cpu")
        valids = self.problem.validity(samples, {}).cpu().bool()
        return Batch(samples=samples, latents=latents, rewards=torch.zeros(len(x)), valids=valids, kwargs={})

    # ------------------------------------------------------------------ loop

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
        totals = {"query_A": 0, "query_A_cross": 0}
        history: list[dict[str, float]] = []
        adapt_weights: list[list[float]] = []
        solved = False
        start = 0

        if self.config.resume:
            start, progress = self.load_state()
            batches = progress["batches"]
            total_samples = progress["total_samples"]
            total_valid_samples = progress["total_valid_samples"]
            samples_to_solve = progress["samples_to_solve"]
            samples_to_solve_clean = progress["samples_to_solve_clean"]
            totals = progress["totals"]
            history = progress["history"]
            adapt_weights = progress["adapt_weights"]
            init_valid = progress["init_valid"]
        else:
            # D^+_0 <- valid samples of mu_theta_0 (line 1); these do not enter D_0 or the query count
            init = self.query(self.sample_model(cfg.init_samples))
            self.add_positives(take(init.latents.to(self.device), init.valids.nonzero().squeeze(1).to(self.device)))
            init_valid = int(init.valids.sum())
            self.logger.info(f"D^+_0: {init_valid} of {cfg.init_samples} pretrained samples valid, "
                             f"{len(self._centres) if self._centres is not None else 0} groups")

        # Last finished iteration; a run that was already solved when stopped has nothing left to do
        i = start - 1
        if samples_to_solve is not None and self.config.stop_when_solved:
            start = num_iterations

        for i in range(start, num_iterations):
            with self._timer("eval"):
                metrics = {}
                if i % self.config.eval_every == 0:
                    metrics = self.eval_model(i)

            # The surrogate was fitted on D_t at the end of the previous round (line 3)
            with self._timer("disperse"):
                states: list = []
                source = self.sample_model(cfg.pool_size)
                pool, log_w, path_info = self.disperse_path(source, (lambda k, x: states.append(x)) if self._diagnose else None)
                if self.adaptive is not None:
                    pool_clock = self.adaptive.last
                    if pool_clock is None or len(pool_clock) != len(pool):
                        raise RuntimeError("the adaptive clock must be drawn once per pool particle")
                score, sigma, psi = self.half_bridge_score(pool)
                weights, beta = tilt_weights(score, cfg.tilt, cfg.ess_min, log_w)
                metrics.update(self.fit_twist_on_pool(beta * score))
                metrics.update(path_info)

                pool_cross = None
                if self._diagnose:
                    scale = math.sqrt(cfg.step_size * cfg.disperse_time)
                    step_scale = per_step_scale(scale, cfg.disperse_steps, cfg.reference, cfg.reference_alpha)
                    pool_band, pool_left = self.crossings(states, step_scale)
                    # A crossing passes through the band with its two ends on different sides of A
                    side = [self.problem.in_target(self.base_model.postprocess(s)).to(self.device) for s in (states[0], states[-1])]
                    pool_cross = pool_band & (side[0] != side[1])
                    metrics.update(self.pool_diagnostics(pool, weights, pool_band, pool_cross, pool_left))

            # B - 1 draws of Q_t^exp, plus the reserved query on the certified set (line 4)
            with self._timer("select"):
                reachable = self.grow_certified(pool) if cfg.reserved_query else 0
                z_unc = self.reserved()
                q_idx = torch.multinomial(weights, cfg.query_budget - (z_unc is not None), replacement=True)
                queries = take(pool, q_idx)
                if z_unc is not None:
                    queries = cat([queries, z_unc])
                    q_idx = torch.cat([q_idx, torch.full((1,), -1, dtype=torch.long, device=self.device)])

            # Query the verifier and append the accepted designs to D^+ (line 5)
            with self._timer("query"):
                batch = self.query(queries)
                self.record(i, batch, z_unc is not None)
                total_samples += len(batch)
                total_valid_samples += batch.valids.int().sum().item()
                solved = self.problem.is_solved(batch)
                if solved and samples_to_solve is None:
                    samples_to_solve = total_samples

                valid_idx = batch.valids.nonzero().squeeze(1).to(self.device)
                opened = self.add_positives(take(batch.latents.to(self.device), valid_idx))
                if self.adaptive is not None:
                    # Credit each pool query (not the reserved one) to its step size: did it open a new group, and
                    # under "distance" how far from the groups it already had
                    opened_q = torch.zeros(len(batch), device=self.device)
                    opened_q[valid_idx] = opened
                    from_pool = q_idx >= 0
                    reward = opened_q[from_pool] / cfg.sep_radius if cfg.adapt_signal == "distance" else (opened_q[from_pool] > 0).float()
                    self.adaptive.update(pool_clock[q_idx[from_pool]], reward)
                    adapt_weights.append(self.adaptive.weights.tolist())
                    metrics["adapt_step"] = self.adaptive.step()
                    metrics["adapt_opened"] = (opened_q[from_pool] > 0).float().sum().item()
                    metrics["adapt_reward"] = reward.sum().item()
                if self._diagnose:
                    query_diag = self.query_diagnostics(batch, q_idx, pool_cross)
                    metrics.update(query_diag)
                    for k in totals:
                        totals[k] += query_diag[k]
                    if query_diag["query_A"] > query_diag["query_A_cross"] and samples_to_solve_clean is None:
                        samples_to_solve_clean = total_samples

            batches.append(batch)

            with self._timer("visualize"):
                if not self.config.no_visualize:
                    self.visualize_iter(batch, i)

                metrics["queried"] = total_samples
                metrics["query_valid"] = batch.valids.float().mean().item()
                metrics["reserved_valid"] = float(batch.valids[-1]) if z_unc is not None else float("nan")
                metrics["beta"] = beta
                metrics["ess"] = effective_sample_size(weights)
                metrics["psi_mass"] = weights[psi > self._psi_threshold].sum().item()
                metrics["psi_mean"] = (weights * psi).sum().item()
                metrics["sigma_mean"] = (weights * sigma).sum().item()
                metrics["positives"] = len(self._pos) if self._pos is not None else 0
                metrics["groups"] = len(self._centres) if self._centres is not None else 0
                metrics["certified"] = len(self._cert) if self._cert is not None else 0
                metrics["reachable"] = reachable
                # Recalibrate on this round's answers, then report what the surrogate is worth
                metrics.update(self.fit_calibration())
                metrics.update(self.surrogate_auc())

            # Fit theta_{t+1} to the verified target q_t (lines 6-7)
            with self._timer("finetune"):
                metrics.update(self.fit_to_target())

            # Fit the surrogate on D_{t+1} for the next round (line 3)
            with self._timer("uncertainty_update"):
                if not self.config.no_uncertainty:
                    self.update_uncertainty_estimator(batches)
                    if getattr(self.uncertainty, "args", {}).get("gp_fit_steps", 0) > 0:
                        metrics.update({f"gp_ls{k}": v for k, v in enumerate(self.uncertainty.lengthscale)})
                        metrics["gp_noise"] = self.uncertainty.noise
                        metrics["gp_outputscale"] = self.uncertainty.outputscale
                        # Exact, so the surrogate can be rebuilt offline; the log rounds to 2 decimals
                        self._trace[-1]["gp_ls"] = self.uncertainty.lengthscale
                        self._trace[-1]["gp_noise"] = metrics["gp_noise"]
                        self._trace[-1]["gp_outputscale"] = metrics["gp_outputscale"]
                    metrics.update(self.feature_diagnostics(pool))

            if self._diagnose:
                history.append({k: metrics[k] for k in HISTORY_KEYS if k in metrics})

            if torch.cuda.is_available():
                metrics["max_vram"] = torch.cuda.max_memory_allocated() * 1e-9
            self.logger.info(f"(iter={i:05d}) {', '.join([f'{k}: {v:.2f}' for k, v in metrics.items()])}")

            with self._timer("checkpoint"):
                self.save_checkpoint(i)
                torch.save(self._trace, self.config.folder / "queries.pt")
                self.save_state(i, {
                    "batches": batches,
                    "total_samples": total_samples,
                    "total_valid_samples": total_valid_samples,
                    "samples_to_solve": samples_to_solve,
                    "samples_to_solve_clean": samples_to_solve_clean,
                    "totals": totals,
                    "history": history,
                    "adapt_weights": adapt_weights,
                    "init_valid": init_valid,
                })

            self.log_iteration(i, metrics)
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
            "init_samples": cfg.init_samples,
            "init_valid": init_valid,
            "groups": len(self._centres) if self._centres is not None else 0,
            "solved": samples_to_solve is not None,
            "samples_to_solve": samples_to_solve,
        }
        if self.adaptive is not None:
            summary["adapt_grid"] = self.adaptive.grid.tolist()
            summary["adapt_prior"] = self.adaptive.prior.tolist()
            summary["adapt_weights"] = adapt_weights
        if self._diagnose:
            summary.update({
                "samples_to_solve_clean": samples_to_solve_clean,
                "positives_A": totals["query_A"],
                "positives_A_cross": totals["query_A_cross"],
                "rounds": history,
            })

        self.tracker.summary(summary)
        self.tracker.finish()
        return summary

    @torch.no_grad()
    def record(self, round_: int, batch: Batch[D], reserved: bool):
        """Appends a round's queries to the trace saved as queries.pt.

        :param round_: Round.
        :param batch: Queried batch.
        :param reserved: Whether the last query is the reserved one.
        """
        entry: dict[str, Any] = {"round": round_, "valid": batch.valids.cpu(), "reserved": reserved}
        if isinstance(batch.latents, DDTensor):
            entry["z"] = batch.latents.data.cpu()
        if self._surrogate_fitted:
            mean, sigma = self.surrogate(batch.latents.to(self.device))
            entry["mu"], entry["sigma"] = mean.cpu(), sigma.cpu()
        self._trace.append(entry)

    def surrogate_auc(self) -> dict[str, float]:
        """Measures how well the surrogate ranks queried designs by validity, over the whole trace.

        An AUC near 1/2 means the half-bridge has nothing to steer with, however the score is shaped; well
        above it means any failure to steer is in psi_t or the tilt, not in the surrogate. AUC(sigma) below
        1/2 says sigma_t marks designs that turn out INVALID, so the explore term works against validity.

        :return: AUC of mu_hat and of sigma against validity, empty until both classes appear.
        """
        mu, sg, y = [], [], []
        for e in self._trace:
            if "mu" in e:
                mu += e["mu"].tolist()
                sg += e["sigma"].tolist()
                y += [bool(v) for v in e["valid"]]
        if not mu or len(set(y)) < 2:
            return {}

        label = torch.tensor(y)
        n1, n0 = int(label.sum()), int((~label).sum())

        def auc(score: list[float]) -> float:
            # Mann-Whitney U over mid-ranks, so ties count a half
            s = torch.tensor(score)
            order = s.argsort()
            ranks = torch.empty_like(s)
            ranks[order] = torch.arange(1, len(s) + 1, dtype=s.dtype)
            for v in torch.unique(s):
                tie = s == v
                if tie.sum() > 1:
                    ranks[tie] = ranks[tie].mean()
            return ((ranks[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)).item()

        return {"auc_mu": auc(mu), "auc_sigma": auc(sg), "auc_n": float(len(mu))}

    # ------------------------------------------------------------------ oracle diagnostics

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

    @torch.no_grad()
    def feature_diagnostics(self, pool: D) -> dict[str, float]:
        """Describes the features phi the surrogate sees, which set the scale of sigma_t.

        A kernel reads only phi, so when sigma_t collapses the cause is usually here rather than in the GP:
        a linear kernel gives prior variance proportional to ||phi||^2, and features that barely vary over
        the pool, or that sit far from every verified design in a metric the kernel cannot see, both show up
        as a near-constant sigma_t.

        :param pool: This round's pool.
        :return: Feature norm, spread, effective rank, and distance from the pool to D^+.
        """
        feats = self.features(pool)
        if feats.numel() == 0:
            return {}

        out = {
            "feat_dim": float(feats.shape[1]),
            "feat_norm": feats.norm(dim=1).mean().item(),
            "feat_spread": feats.std(dim=0).mean().item() if len(feats) > 1 else 0.0,
        }
        if len(feats) > 1:
            # Effective rank: exp of the entropy of the normalised spectrum, so 1 means the pool is a single
            # direction and feat_dim means it fills the space
            sv = torch.linalg.svdvals(feats - feats.mean(0, keepdim=True))
            p = sv / sv.sum().clamp_min(1e-12)
            out["feat_erank"] = torch.exp(-(p * p.clamp_min(1e-12).log()).sum()).item()
        if self._pos_feats is not None and len(self._pos_feats) > 0:
            out["feat_pos_dist"] = self.distance(feats, self._pos_feats).min(1).values.mean().item()

        return out

    def pool_diagnostics(
        self, pool: D, weights: torch.Tensor, band: torch.Tensor, cross: torch.Tensor, left: torch.Tensor,
    ) -> dict[str, float]:
        """Measures with the oracle how much half-bridge mass the pool carries across the shortcut region.

        :param pool: Pool endpoints.
        :param weights: Normalised pool weights.
        :param band: Whether each path entered the shortcut region.
        :param cross: Whether each path crossed through it between sides.
        :param left: Whether each path left the valid set.
        :return: Diagnostics, incl. band_known, the share of the region psi_t penalises.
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
        if box is not None and self._surrogate_fitted:
            xmin, xmax, ymin, ymax = box
            gx, gy = torch.meshgrid(torch.linspace(xmin, xmax, 21), torch.linspace(ymin, ymax, 7), indexing="ij")
            grid = DDTensor(torch.stack([gx.flatten(), gy.flatten()], dim=1).reshape(-1, *self.latent_shape)).to(self.device)
            _, _, psi = self.half_bridge_score(grid)
            out["band_known"] = (psi > self._psi_threshold).float().mean().item()

        return out

    def query_diagnostics(self, batch: Batch[D], q_idx: torch.Tensor, pool_cross: Optional[torch.Tensor]) -> dict[str, float]:
        """Counts this round's positives in A, and those whose dispersal path crossed the shortcut region.

        :param batch: Queried batch.
        :param q_idx: Pool index of each query, -1 for the reserved query.
        :param pool_cross: Whether each pool path crossed the shortcut region.
        :return: Counts.
        """
        in_A = self.problem.in_target(batch.samples).to(self.device) & batch.valids.to(self.device)
        crossed = torch.zeros_like(in_A)
        from_pool = q_idx >= 0
        if pool_cross is not None and from_pool.any():
            crossed[from_pool] = pool_cross[q_idx[from_pool]]

        return {"query_A": int(in_A.sum()), "query_A_cross": int((in_A & crossed).sum())}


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


class AdaptiveClock:
    """Learned step-size law of the "adaptive" reference: the random variance (clock) of each displacement.

    With probability `adapt_floor` a draw is the Levy clock, so Gamma_t >= floor * Gamma_levy every round. Otherwise
    it is the square of a step size from a log grid, picked with weights pi_k r_k: pi is the Levy clock's own law on
    the grid, so the clock starts out as Levy, and r_k is the discounted mean reward of queries of step size k: 1 per
    new R_sep group, or under adapt_signal="distance" the new group's distance to the nearest earlier one / R_sep, shrunk towards the pooled rate by one round of pseudo-queries. A draw is credited to the grid step nearest its realised step
    size, whichever branch drew it.
    """

    def __init__(self, s: float, cfg: ABEConfig, device: torch.device):
        """Starts the clock at the Levy law.

        :param s: Base scale sqrt(step_size * disperse_time).
        :param cfg: Config with the adapt_* fields and reference_alpha.
        :param device: Device of the draws.
        """
        self.s, self.cfg, self.device = s, cfg, device
        self.grid = torch.logspace(math.log10(s / 4), math.log10(cfg.max_jump), cfg.adapt_bins, device=device)
        counts = torch.bincount(self.bin(self.levy(200_000)), minlength=cfg.adapt_bins).float()
        self.prior = (counts + 1) / (counts + 1).sum()
        self.weights = self.prior.clone()
        self.queries = torch.zeros(cfg.adapt_bins, device=device)
        self.found = torch.zeros(cfg.adapt_bins, device=device)
        self.last: Optional[torch.Tensor] = None

    def levy(self, n: int) -> torch.Tensor:
        """:return: n draws of the Levy clock."""
        return self.s**2 * positive_stable(self.cfg.reference_alpha / 2, n, self.device)

    def bin(self, var: torch.Tensor) -> torch.Tensor:
        """:return: Index of the grid step nearest, in log, to each step size sqrt(var)."""
        return (0.5 * var.clamp(min=1e-30).log()[:, None] - self.grid.log()[None]).abs().argmin(1)

    def sample(self, n: int) -> torch.Tensor:
        """Draws n clocks and keeps them in `last`, so queries can be credited to their step size.

        :param n: Number of clocks.
        :return: Variances of shape (n,).
        """
        var = self.grid[torch.multinomial(self.weights, n, replacement=True)] ** 2
        floor = torch.rand(n, device=self.device) < self.cfg.adapt_floor
        self.last = torch.where(floor, self.levy(n), var)
        return self.last

    def update(self, var: torch.Tensor, opened: torch.Tensor):
        """Credits one round of queries and reweights the grid.

        :param var: Clocks of the queried particles.
        :param opened: Reward of each query: 1 or its distance / R_sep if it opened a new group, else 0.
        """
        k = self.bin(var.to(self.device))
        self.queries = self.cfg.adapt_decay * self.queries + torch.bincount(k, minlength=len(self.grid)).float()
        self.found = self.cfg.adapt_decay * self.found + torch.bincount(
            k, weights=opened.float().to(self.device), minlength=len(self.grid))
        pooled = self.found.sum() / self.queries.sum().clamp(min=1e-12)
        if pooled <= 0:
            return

        # One round of pseudo-queries at the pooled rate, so a single discovery moves a step size by ~2x, not ~10x
        rate = (self.found + self.cfg.query_budget * pooled) / (self.queries + self.cfg.query_budget)
        self.weights = self.prior * rate / (self.prior * rate).sum()

    def step(self) -> float:
        """:return: Geometric mean of the grid step size under the current weights."""
        return (self.weights * self.grid.log()).sum().exp().item()


def sample_reference(
    n: int,
    d: int,
    s: float,
    cfg: ABEConfig,
    device: torch.device,
    reference: Optional[str] = None,
    adaptive: Optional[AdaptiveClock] = None,
) -> torch.Tensor:
    """Samples displacements under Gamma, capped at max_jump in norm.

    :param n: Number of displacements.
    :param d: Dimension.
    :param s: Scale.
    :param cfg: Config with the reference's parameters.
    :param device: Device of the output.
    :param reference: Overrides cfg.reference.
    :param adaptive: Clock of "adaptive".
    :return: Displacements of shape (n, d).
    """
    # gaussian: s G; student: s G / sqrt(chi2 / df); levy: sqrt(A) s G, A positive (alpha/2)-stable;
    # poisson: s G plus N ~ Poisson(jump_rate tau) Gaussian jumps of std jump_scale; adaptive: sqrt(A) G, A learned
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
    elif reference == "adaptive":
        disp = torch.sqrt(adaptive.sample(n)).unsqueeze(1) * g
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
    adaptive: Optional[AdaptiveClock] = None,
) -> torch.Tensor:
    """Samples the random variance of each `sample_reference` displacement, for setups with their own geometry.

    :param n: Number of clocks.
    :param s: Scale.
    :param cfg: Config with the reference's parameters.
    :param device: Device of the output.
    :param reference: Overrides cfg.reference.
    :param adaptive: Clock of "adaptive".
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
    if reference == "adaptive":
        return adaptive.sample(n)
    raise ValueError(f"unknown reference {reference}")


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
    log_offset: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, float]:
    """Computes w ∝ exp(beta score + log_offset), bisecting beta down to meet the ESS floor.

    :param score: Terminal reward per particle.
    :param beta: Tilt.
    :param ess_min: Floor on ESS as a fraction of the particles.
    :param log_offset: Fixed log weight per particle, e.g., the twist correction.
    :return: Normalised weights and the beta used.
    """
    offset = torch.zeros_like(score) if log_offset is None else log_offset.to(score.device)

    def weights_at(b: float) -> torch.Tensor:
        return torch.softmax(b * score + offset, dim=0)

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
    # Dispersal kernel Gamma
    parser.add_argument("--abe_step_size", type=float, default=defaults.step_size, help="eps")
    parser.add_argument("--abe_disperse_time", type=float, default=defaults.disperse_time, help="tau")
    parser.add_argument("--abe_reference", type=str, choices=["gaussian", "student", "levy", "poisson", "adaptive", "ctmc"], default=defaults.reference,
                        help="Gamma; 'ctmc' jumps the problem's categorical fields, e.g., atoms and bonds")
    parser.add_argument("--abe_reference_df", type=float, default=defaults.reference_df)
    parser.add_argument("--abe_reference_alpha", type=float, default=defaults.reference_alpha)
    parser.add_argument("--abe_disperse_steps", type=int, default=defaults.disperse_steps)
    parser.add_argument("--abe_jump_rate", type=float, default=defaults.jump_rate)
    parser.add_argument("--abe_jump_scale", type=float, default=defaults.jump_scale)
    parser.add_argument("--abe_max_jump", type=float, default=defaults.max_jump)
    parser.add_argument("--abe_adapt_bins", type=int, default=defaults.adapt_bins, help="Step sizes of 'adaptive'")
    parser.add_argument("--abe_adapt_floor", type=float, default=defaults.adapt_floor, help="Levy mass of 'adaptive'")
    parser.add_argument("--abe_adapt_decay", type=float, default=defaults.adapt_decay,
                        help="Per-round discount of the discovery counts of 'adaptive'")
    parser.add_argument("--abe_adapt_signal", type=str, choices=["groups", "distance"], default=defaults.adapt_signal,
                        help="What a new group is worth to 'adaptive': 1, or its distance to the nearest group / R_sep")
    parser.add_argument("--abe_ctmc_clock", type=str, choices=list(CLOCKS), default=defaults.ctmc_clock,
                        help="Clock of the CTMC reference; reuses --abe_reference_alpha/_df and --abe_jump_rate/_scale")
    parser.add_argument("--abe_ctmc_topology", type=str, choices=["none", "heat"], default=defaults.ctmc_topology,
                        help="'heat' smooths per-atom and per-bond clocks over the molecule with heat kernels")
    parser.add_argument("--abe_ctmc_heat_time", type=float, default=defaults.ctmc_heat_time,
                        help="s of the heat kernels exp(-s L); 0 gives every atom and bond its own clock")
    parser.add_argument("--abe_twist", action="store_true",
                        help="Learn a proposal for the CTMC reference; its correction keeps the half-bridge exact")
    parser.add_argument("--abe_twist_steps", type=int, default=defaults.twist_steps)
    parser.add_argument("--abe_twist_batch_size", type=int, default=defaults.twist_batch_size)
    parser.add_argument("--abe_twist_lr", type=float, default=defaults.twist_lr)
    parser.add_argument("--abe_twist_hidden", type=int, default=defaults.twist_hidden)
    parser.add_argument("--abe_twist_layers", type=int, default=defaults.twist_layers)
    # Half-bridge
    parser.add_argument("--abe_pool_size", type=int, default=defaults.pool_size, help="N")
    parser.add_argument("--abe_tilt", type=float, default=defaults.tilt, help="beta_t")
    parser.add_argument("--abe_cost_weight", type=float, default=defaults.cost_weight, help="alpha_t")
    parser.add_argument("--abe_cost_lambda", type=float, default=defaults.cost_lambda, help="lambda in psi_t")
    parser.add_argument("--abe_cost_scale", type=str, choices=["margin", "probability", "calibrated"],
                        default=defaults.cost_scale,
                        help="Units of psi_t: 'margin' is (mu_hat + lambda sigma)_-, 'probability' is the "
                             "posterior probability of invalidity, 'calibrated' is a Platt fit of p(invalid) "
                             "that does not assume the boundary sits at mu_hat = 0")
    parser.add_argument("--abe_explore_weight", type=float, default=defaults.explore_weight,
                        help="Weight of sigma_t in the score; sigma predicts INVALID on molecules (AUC 0.44)")
    parser.add_argument("--abe_calib_min", type=int, default=defaults.calib_min,
                        help="Queries before 'calibrated' trusts its Platt fit")
    parser.add_argument("--abe_ess_min", type=float, default=defaults.ess_min, help="As a fraction of the pool size")
    parser.add_argument("--abe_query_budget", type=int, default=defaults.query_budget, help="B")
    parser.add_argument("--abe_exclusion_radius", type=float, default=defaults.exclusion_radius, help="delta")
    # Reserved query
    parser.add_argument("--abe_reserved_query", action=argparse.BooleanOptionalAction, default=defaults.reserved_query,
                        help="Spend one query a round on argmax sigma_t over the certified set S_t")
    parser.add_argument("--abe_confidence", type=float, default=defaults.confidence, help="c_t")
    parser.add_argument("--abe_lipschitz", type=float, default=defaults.lipschitz, help="L")
    # Verified target and update
    parser.add_argument("--abe_init_samples", type=int, default=defaults.init_samples, help="Pretrained draws verified for D^+_0")
    parser.add_argument("--abe_sep_radius", type=float, default=defaults.sep_radius, help="R_sep")
    parser.add_argument("--abe_smooth_bandwidth", type=float, default=defaults.smooth_bandwidth, help="Bandwidth of K")
    parser.add_argument("--abe_fit_steps", type=int, default=defaults.fit_steps,
                        help="Fine-tuning steps per round; ABE ignores --ft_steps, which only ActFlow reads")
    parser.add_argument("--abe_diagnostic_substeps", type=int, default=defaults.diagnostic_substeps)


if __name__ == "__main__":
    parser = build_parser(add_extra_args)
    args = parser.parse_args()
    main(args)
