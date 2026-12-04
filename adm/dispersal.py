"""Dispersal kernel Gamma of ABE's reference, simulated in increments."""

from typing import Callable, Optional, Protocol
from dataclasses import replace
import math
import warnings

import torch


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
    # Exact for gaussian, levy and thinned poisson; student-t is not stable, so its bulk shifts (its tail survives)
    if num_steps <= 1:
        return scale

    if reference == "levy":
        return scale / num_steps ** (1.0 / max(alpha, 1e-3))

    return scale / math.sqrt(num_steps)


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
    monitor: Optional[Callable[[int, object], None]] = None,
):
    """Simulates the dispersal kernel Gamma in increments.

    :param x0: Start latents.
    :param scale: Scale of the whole dispersal.
    :param num_steps: Number of increments; 1 is a single displacement.
    :param disperse: Takes one increment.
    :param cfg: ABEConfig of the dispersal.
    :param monitor: Called as monitor(k, state) on every state; must not use the global RNG.
    :return: Endpoint.
    """
    if len(x0) == 0 or scale <= 0 or num_steps < 1:
        return x0

    if num_steps > 1 and cfg.reference == "student":
        warnings.warn(
            f"the Student-t reference is not a stable law, so splitting dispersal into {num_steps} "
            "steps shifts the bulk of its endpoint law (the tail survives)",
            RuntimeWarning,
            stacklevel=2,
        )

    step_cfg = thinned_config(cfg, num_steps)
    s = per_step_scale(scale, num_steps, cfg.reference, cfg.reference_alpha)

    x = x0
    if monitor is not None:
        monitor(0, x)
    for k in range(num_steps):
        x = disperse(x, s, step_cfg)
        if monitor is not None:
            monitor(k + 1, x)

    return x
