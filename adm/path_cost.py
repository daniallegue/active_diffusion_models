from typing import Callable, Optional, Protocol
from dataclasses import replace
import math
import warnings

import torch

StateCost = Callable[[object], tuple[torch.Tensor, torch.Tensor]]


class Disperser(Protocol):
    """One increment of the reference process; takes cfg per step so the Poisson rate can be thinned."""

    def __call__(self, x, scale: float, cfg):
        """Displaces latents by one increment.

        :param x: Current latents.
        :param scale: Scale of the increment.
        :param cfg: Reference config of the increment, from thinned_config.
        :return: Displaced latents.
        """
        ...


def thinned_config(cfg, num_steps: int):
    """Returns the reference config of one increment; only the Poisson rate needs thinning.

    :param cfg: ABEConfig of the whole dispersal.
    :param num_steps: Number of increments.
    :return: Config whose Poisson jump count sums back to the whole dispersal's.
    """
    if num_steps <= 1 or cfg.reference != "poisson":
        return cfg

    return replace(cfg, disperse_time=cfg.disperse_time / num_steps)


def per_step_scale(scale: float, num_steps: int, reference: str, alpha: float) -> float:
    """Computes the increment scale that keeps the endpoint law when splitting a dispersal.

    :param scale: Scale of the whole dispersal.
    :param num_steps: Number of increments.
    :param reference: Reference name; "levy" splits as n^{1/alpha}, the rest as sqrt(n).
    :param alpha: Stability index of "levy".
    :return: Per-increment scale.
    """
    # Exact for gaussian, levy and thinned poisson; student-t is not stable, so its bulk shifts
    # (its tail survives), see tests/test_path_cost.py for the measured distortion
    if num_steps <= 1:
        return scale

    if reference == "levy":
        return scale / num_steps ** (1.0 / max(alpha, 1e-3))

    return scale / math.sqrt(num_steps)


def _charge(state_cost: StateCost, state, k: int, num_steps: int) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Evaluates the cost at state k with its trapezoid factor.

    :param state_cost: Cost returning (V, alive); with `interior_only` endpoints are free.
    :param state: Latents at step k.
    :param k: Index of the state in 0..num_steps.
    :param num_steps: Number of increments of the path.
    :return: V, the alive mask, and the trapezoid factor.
    """
    v, ok = state_cost(state)
    v = v.clamp_min(0.0)
    endpoint = k == 0 or k == num_steps
    if endpoint and getattr(state_cost, "interior_only", False):
        return torch.zeros_like(v), torch.ones_like(ok), 0.0

    return v, ok, 0.5 if endpoint else 1.0


@torch.no_grad()
def path_log_weight(
    states: list,
    state_cost: StateCost,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Re-prices recorded paths by their Feynman-Kac log weight -int V under a (newer) cost.

    :param states: states[k] is state k of every path, as recorded by simulate_path's monitor.
    :param state_cost: Cost returning (V, alive).
    :param device: Device of the output.
    :return: Log weights of shape (n,), -inf for killed paths.
    """
    num_steps = len(states) - 1
    n = len(states[0]) if states else 0
    log_w = torch.zeros(n, device=device)
    alive = torch.ones(n, dtype=torch.bool, device=device)
    if n == 0 or num_steps < 1:
        return log_w

    dt = 1.0 / num_steps
    for k, state in enumerate(states):
        v, ok, factor = _charge(state_cost, state, k, num_steps)
        alive &= ok.to(alive.device)
        log_w = log_w - factor * dt * v.to(log_w.device)

    return log_w.masked_fill(~alive, float("-inf"))


@torch.no_grad()
def bridge_points(xa: torch.Tensor, xb: torch.Tensor, s: float, m: int, generator: torch.Generator) -> torch.Tensor:
    """Samples interior points of a Brownian bridge between two recorded states.

    :param xa: Start states of shape (n, d).
    :param xb: End states of shape (n, d).
    :param s: Per-increment scale.
    :param m: Number of interior points.
    :param generator: Private RNG, so diagnostics do not move the run's RNG.
    :return: Points of shape (m, n, d).
    """
    u = torch.arange(1, m + 1, device=xa.device, dtype=xa.dtype)[:, None, None] / (m + 1)
    noise = torch.randn((m, *xa.shape), generator=generator, dtype=xa.dtype).to(xa.device)
    return (1 - u) * xa + u * xb + s * torch.sqrt(u * (1 - u)) * noise


@torch.no_grad()
def simulate_path(
    x0,
    scale: float,
    num_steps: int,
    disperse: Disperser,
    cfg,
    state_cost: Optional[StateCost] = None,
    device: Optional[torch.device] = None,
    monitor: Optional[Callable[[int, object], None]] = None,
) -> tuple[object, torch.Tensor, dict[str, float]]:
    """Simulates the reference in increments and accumulates the Feynman-Kac log weight -int V.

    :param x0: Start latents.
    :param scale: Scale of the whole dispersal.
    :param num_steps: Number of increments; 1 with no cost is a single displacement.
    :param disperse: Takes one increment.
    :param cfg: ABEConfig of the dispersal.
    :param state_cost: Cost returning (V, alive), or None for zero weights.
    :param device: Device of the weights.
    :param monitor: Called as monitor(k, state) on every state; must not use the global RNG.
    :return: Endpoint, log weights of shape (n,) (-inf if killed), and diagnostics.
    """
    n = len(x0)
    if n == 0 or scale <= 0 or num_steps < 1:
        return x0, torch.zeros(n, device=device), {}

    reference = cfg.reference
    if num_steps > 1 and reference == "student":
        warnings.warn(
            f"the Student-t reference is not a stable law, so splitting dispersal into {num_steps} "
            "steps shifts the bulk of its endpoint law (the tail survives); see per_step_scale for "
            "the measured distortion",
            RuntimeWarning,
            stacklevel=2,
        )

    step_cfg = thinned_config(cfg, num_steps)
    s = per_step_scale(scale, num_steps, reference, cfg.reference_alpha)
    dt = 1.0 / num_steps  # tau is carried by `scale`, so the integral is over the unit interval

    x = x0
    log_w = torch.zeros(n, device=device)
    alive = torch.ones(n, dtype=torch.bool, device=device)
    cost_sum = torch.zeros(n, device=device)

    def accumulate(state, k: int):
        nonlocal log_w, alive, cost_sum
        if monitor is not None:
            monitor(k, state)

        if state_cost is None:
            return

        v, ok, factor = _charge(state_cost, state, k, num_steps)
        alive &= ok.to(alive.device)
        contribution = factor * dt * v.to(log_w.device)
        cost_sum = cost_sum + contribution
        log_w = log_w - contribution

    accumulate(x, 0)
    for k in range(num_steps):
        x = disperse(x, s, step_cfg)
        accumulate(x, k + 1)

    # Killed particles keep their position, so the batch stays rectangular, but cannot be selected
    log_w = log_w.masked_fill(~alive, float("-inf"))

    finite = log_w.isfinite()
    info = {
        "path_alive": alive.float().mean().item(),
        "path_cost": cost_sum[finite].mean().item() if finite.any() else float("inf"),
    }
    return x, log_w, info


def surrogate_state_cost(
    mean_and_uncertainty: Callable[[object], tuple[torch.Tensor, torch.Tensor]],
    weight: float,
    hard: bool,
    feasibility_weight: float,
    device: torch.device,
    floor: float = 1e-6,
    form: str = "surprise",
) -> StateCost:
    """Builds the state cost V(x) = -weight log P(valid) from the surrogate, with P = Phi(mu / sigma).

    :param mean_and_uncertainty: Surrogate returning (mu, sigma) of latents.
    :param weight: Weight of the cost.
    :param hard: Also kill paths that cross mu + lambda sigma < 0.
    :param feasibility_weight: lambda of the hard rule.
    :param device: Device of the outputs.
    :param floor: Lower clamp of sigma and P(valid).
    :param form: "surprise" charges -log P; "excess" only its excess over the prior's log 2.
    :return: Cost returning (V, alive).
    """
    if form not in ("surprise", "excess"):
        raise ValueError(f"unknown state cost form {form!r}")

    normal = torch.distributions.Normal(0.0, 1.0)

    def cost(state) -> tuple[torch.Tensor, torch.Tensor]:
        n = len(state)
        if n == 0:
            return torch.zeros(0, device=device), torch.ones(0, dtype=torch.bool, device=device)

        mean, uncert = mean_and_uncertainty(state)
        mean, uncert = mean.to(device), uncert.to(device).clamp_min(floor)

        p_valid = normal.cdf(mean / uncert).clamp(floor, 1.0)
        v = -weight * p_valid.log()
        if form == "excess":
            v = (v + weight * math.log(0.5)).clamp_min(0.0)

        alive = torch.ones(n, dtype=torch.bool, device=device)
        if hard:
            alive = mean + feasibility_weight * uncert >= 0

        return v, alive

    return cost


class OracleStateCost:
    """Diagnostic state cost from true validity, charging interior states only; its queries are unbudgeted."""

    interior_only = True

    def __init__(self, valid: Callable[[object], torch.Tensor], weight: float, hard: bool, device: torch.device):
        """Stores the oracle.

        :param valid: True validity of latents.
        :param weight: Cost per unit time on invalid states.
        :param hard: Kill paths through invalid states.
        :param device: Device of the outputs.
        """
        self.valid, self.weight, self.hard, self.device = valid, weight, hard, device

    def __call__(self, state) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluates the cost.

        :param state: Latents.
        :return: V and the alive mask.
        """
        ok = self.valid(state).to(self.device).bool()
        v = self.weight * (~ok).float()
        return v, ok if self.hard else torch.ones_like(ok)


def tilt_weights_with_offset(
    score: torch.Tensor,
    beta: float,
    ess_min: float,
    log_offset: Optional[torch.Tensor] = None,
    feasible: Optional[torch.Tensor] = None,
    ess_over_alive: bool = False,
) -> tuple[torch.Tensor, float]:
    """Computes weights w ~ exp(beta score + log_offset), lowering only beta to meet the ESS floor.

    :param score: Acquisition score per particle.
    :param beta: Tilt.
    :param ess_min: Floor on ESS as a fraction of the particles.
    :param log_offset: Fixed log weight per particle, e.g., the path weight; -inf if killed.
    :param feasible: Feasibility mask, or None for all feasible.
    :param ess_over_alive: Measure ESS against the particles left alive instead of all.
    :return: Normalised weights and the beta used.
    """
    if feasible is None or not feasible.any():
        feasible = torch.ones_like(score, dtype=torch.bool)

    offset = torch.zeros_like(score) if log_offset is None else log_offset
    alive = feasible & offset.isfinite()
    if not alive.any():
        # Everything was killed: fall back to the feasible set without the path weight
        alive, offset = feasible, torch.zeros_like(score)

    def weights_at(b: float) -> torch.Tensor:
        logits = (b * score + offset).masked_fill(~alive, float("-inf"))
        return torch.softmax(logits, dim=0)

    killed = int((~offset.isfinite()).sum()) if ess_over_alive else 0
    count = max(1, len(score) - killed)

    def ess(w: torch.Tensor) -> float:
        return (1.0 / (w.pow(2).sum() * count)).item()

    weights = weights_at(beta)
    if ess(weights) >= ess_min:
        return weights, beta

    lo, hi = 0.0, beta
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        if ess(weights_at(mid)) >= ess_min:
            lo = mid
        else:
            hi = mid

    return weights_at(lo), lo
