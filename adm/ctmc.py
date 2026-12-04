from dataclasses import dataclass
import math
from typing import Callable, Optional
import warnings

import torch
import torch.nn as nn


Clock = Callable[[int, torch.device], torch.Tensor]

CLOCKS = ("gaussian", "levy", "student", "poisson")


def positive_stable(a: float, n: int, device: torch.device) -> torch.Tensor:
    """Samples the positive a-stable law exp(-s^a) with Kanter's representation.

    :param a: Stability index in (0, 1]; a >= 1 returns ones.
    :param n: Number of samples.
    :param device: Device of the output.
    :return: Samples of shape (n,).
    """
    if a >= 1:
        return torch.ones(n, device=device)

    u = math.pi * torch.rand(n, device=device).clamp(1e-6, 1 - 1e-6)
    e = torch.empty(n, device=device).exponential_()
    return (torch.sin(a * u) / torch.sin(u) ** (1 / a)) * (torch.sin((1 - a) * u) / e) ** ((1 - a) / a)


def make_clock(
    kind: str,
    dt: float,
    alpha: float = 1.5,
    df: float = 2.0,
    jump_rate: float = 0.2,
    jump_clock: float = 1.0,
) -> Clock:
    """Builds the per-step random clock of the CTMC reference, shared by a particle's coordinates.

    :param kind: One of CLOCKS: gaussian (dt), levy (dt^{2/alpha} A), student (dt df / chi2), poisson (dt + jumps).
    :param dt: Nominal step length.
    :param alpha: Stability index of "levy", in (0, 2].
    :param df: Degrees of freedom of "student".
    :param jump_rate: Poisson rate of jumps per unit time of "poisson".
    :param jump_clock: Clock added per jump of "poisson".
    :return: Function (n, device) -> clocks of shape (n,).
    """
    if kind == "gaussian":
        return lambda n, device: torch.full((n,), dt, device=device)

    if kind == "levy":
        if not (0 < alpha <= 2):
            raise ValueError(f"alpha must be in (0, 2], got {alpha}")
        return lambda n, device: dt ** (2 / alpha) * positive_stable(alpha / 2, n, device)

    if kind == "student":
        # Not stable: splitting a dispersal into steps changes its endpoint law
        chi2 = torch.distributions.Chi2(torch.tensor(float(df)))
        return lambda n, device: dt * df / chi2.sample((n,)).to(device)

    if kind == "poisson":
        return lambda n, device: dt + jump_clock * torch.poisson(torch.full((n,), jump_rate * dt, device=device))

    raise ValueError(f"unknown clock {kind!r}, expected one of {CLOCKS}")


@dataclass
class CategoricalState:
    """Batch of factorised categorical states, flattened over coordinates of all particles."""

    tokens: torch.Tensor  # (M,) class of each coordinate
    field: torch.Tensor   # (M,) field of each coordinate, e.g., atom type, charge or bond
    owner: torch.Tensor   # (M,) particle of each coordinate
    links: torch.Tensor   # (2, L) directed coordinate pairs the twist passes messages along
    num_particles: int

    def __len__(self) -> int:
        """:return: Number of particles."""
        return self.num_particles

    def with_tokens(self, tokens: torch.Tensor) -> "CategoricalState":
        """Copies the state with new tokens.

        :param tokens: New classes of shape (M,).
        :return: State with the same layout and the new tokens.
        """
        return CategoricalState(tokens, self.field, self.owner, self.links, self.num_particles)

    def subset(self, idx: torch.Tensor) -> tuple["CategoricalState", torch.Tensor]:
        """Selects particles, renumbered 0..len(idx)-1 in the order of idx.

        :param idx: Indices of the particles to keep.
        :return: The sub-state, and the indices of its coordinates in this state.
        """
        idx = idx.to(self.owner.device)
        new_id = torch.full((self.num_particles,), -1, dtype=torch.long, device=self.owner.device)
        new_id[idx] = torch.arange(len(idx), device=idx.device)

        coords = (new_id[self.owner] >= 0).nonzero().squeeze(1)
        coords = coords[torch.argsort(new_id[self.owner[coords]], stable=True)]
        new_coord = torch.full_like(self.owner, -1)
        new_coord[coords] = torch.arange(len(coords), device=coords.device)

        keep = (new_coord[self.links[0]] >= 0) & (new_coord[self.links[1]] >= 0)
        links = new_coord[self.links[:, keep]]
        state = CategoricalState(
            self.tokens[coords], self.field[coords], new_id[self.owner[coords]], links, len(idx)
        )
        return state, coords


@dataclass
class ClockMap:
    """Non-negative linear map from per-site clock draws xi to per-coordinate clocks."""

    # T_site = K xi (K sparse, block diagonal over particles); T_m = sum_c weight[m, c] T_site[site[m, c]]
    site_owner: torch.Tensor  # (S,) particle of each site
    rows: torch.Tensor        # (E,) entries of K
    cols: torch.Tensor        # (E,)
    vals: torch.Tensor        # (E,)
    site: torch.Tensor        # (M, 2) the two sites each coordinate averages
    weight: torch.Tensor      # (M, 2)

    @property
    def num_sites(self) -> int:
        """:return: Number of sites S."""
        return len(self.site_owner)

    def apply(self, xi: torch.Tensor) -> torch.Tensor:
        """Maps site draws to coordinate clocks.

        :param xi: Site draws of shape (S,).
        :return: Coordinate clocks of shape (M,).
        """
        t_site = torch.zeros_like(xi).index_add(0, self.rows, self.vals * xi[self.cols])
        return (self.weight * t_site[self.site]).sum(1)


def shared_clock_map(state: CategoricalState) -> ClockMap:
    """Builds a clock map with one clock per particle, shared by all its coordinates.

    :param state: State whose layout the map follows.
    :return: The clock map.
    """
    n, device = len(state), state.owner.device
    sites = torch.arange(n, device=device)
    return ClockMap(
        sites, sites, sites, torch.ones(n, device=device),
        torch.stack([state.owner, state.owner], dim=1),
        torch.full((len(state.owner), 2), 0.5, device=device),
    )


def heat_kernel(
    site_owner: torch.Tensor, edges: torch.Tensor, s: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Computes the sparse entries of exp(-s L) for the graph Laplacian L of each particle.

    :param site_owner: Particle of each site, shape (S,).
    :param edges: Undirected edges between sites of the same particle, shape (2, E).
    :param s: Heat time.
    :return: (rows, cols, vals) of the doubly stochastic, non-negative kernel.
    """
    device = site_owner.device
    num_sites = len(site_owner)
    if num_sites == 0:
        empty = torch.zeros(0, dtype=torch.long, device=device)
        return empty, empty, torch.zeros(0, device=device)

    order = torch.argsort(site_owner, stable=True)
    counts = torch.bincount(site_owner)
    starts = torch.cumsum(counts, 0) - counts
    local = torch.empty_like(site_owner)
    local[order] = torch.arange(num_sites, device=device) - starts[site_owner[order]]

    # Particles are batched by size and their kernels computed densely
    rows, cols, vals = [], [], []
    for n in counts.unique().tolist():
        if n == 0:
            continue
        particles = (counts == n).nonzero().squeeze(1)
        batch = torch.full((len(counts),), -1, dtype=torch.long, device=device)
        batch[particles] = torch.arange(len(particles), device=device)

        adj = torch.zeros(len(particles), n, n, device=device)
        if edges.shape[1] > 0:
            i, j = edges
            sel = batch[site_owner[i]] >= 0
            i, j = i[sel], j[sel]
            b = batch[site_owner[i]]
            adj[b, local[i], local[j]] = 1.0
            adj[b, local[j], local[i]] = 1.0
        adj.diagonal(dim1=1, dim2=2).zero_()
        lap = torch.diag_embed(adj.sum(2)) - adj
        kern = torch.linalg.matrix_exp(-s * lap).clamp_min(0)

        # Global site ids of each particle's sites, in local order
        members = order[(starts[particles][:, None] + torch.arange(n, device=device)[None, :])]
        rows.append(members[:, :, None].expand(-1, n, n).reshape(-1))
        cols.append(members[:, None, :].expand(-1, n, n).reshape(-1))
        vals.append(kern.reshape(-1))

    return torch.cat(rows), torch.cat(cols), torch.cat(vals)


def molecular_clock_map(
    state: CategoricalState,
    s: float,
    no_bond: int,
    atom_field: int = 0,
    bond_field: int = 2,
    charge_field: Optional[int] = 1,
) -> ClockMap:
    """Builds clocks drawn per atom and present bond and smoothed by heat kernels of the molecule.

    :param state: Molecular state; bonds must link to their two atoms, charges to their atom.
    :param s: Heat time; 0 gives every site its own clock.
    :param no_bond: Bond class meaning "no bond".
    :param atom_field: Field index of atom types.
    :param bond_field: Field index of bonds.
    :param charge_field: Field index of charges, or None.
    :return: The clock map.
    """
    # Atoms use exp(-s L0) over present bonds, bonds exp(-s L1) over the line graph, charges their
    # atom's clock, and absent pairs the mean of their two atoms' clocks
    device = state.owner.device
    m = len(state.tokens)
    atoms = (state.field == atom_field).nonzero().squeeze(1)
    bonds = (state.field == bond_field).nonzero().squeeze(1)

    # Endpoints of each bond coordinate, from its links to atoms
    is_atom = torch.zeros(m, dtype=torch.bool, device=device)
    is_atom[atoms] = True
    src, dst = state.links
    to_atom = (state.field[src] == bond_field) & is_atom[dst]
    b_src, b_atom = src[to_atom], dst[to_atom]
    b_atom = b_atom[torch.argsort(b_src, stable=True)]
    b_src = b_src.sort(stable=True).values
    if len(b_src) != 2 * len(bonds) or not torch.equal(b_src[0::2], b_src[1::2]):
        raise ValueError("every bond coordinate must be linked to exactly two atoms")
    ends = b_atom.view(-1, 2)  # (B, 2), ordered like `bonds`

    # Sites: atoms first, then present bonds
    atom_site = torch.full((m,), -1, dtype=torch.long, device=device)
    atom_site[atoms] = torch.arange(len(atoms), device=device)
    present = state.tokens[bonds] != no_bond
    present_bonds = bonds[present]
    bond_site = torch.full((m,), -1, dtype=torch.long, device=device)
    bond_site[present_bonds] = len(atoms) + torch.arange(len(present_bonds), device=device)
    site_owner = torch.cat([state.owner[atoms], state.owner[present_bonds]])

    # L0 on atoms, along present bonds
    present_ends = atom_site[ends[present]]  # (P, 2)
    r0, c0, v0 = heat_kernel(state.owner[atoms], present_ends.T, s)

    # L1 on present bonds that share an atom: sorted by atom, an atom's incidences are contiguous,
    # so comparing at every shift up to the max degree finds all pairs
    inc_bond = torch.arange(len(present_bonds), device=device).repeat_interleave(2)
    inc_atom = present_ends.reshape(-1)
    by_atom = torch.argsort(inc_atom, stable=True)
    inc_atom, inc_bond = inc_atom[by_atom], inc_bond[by_atom]
    max_degree = int(torch.bincount(inc_atom).max()) if len(inc_atom) > 0 else 0
    pairs = [torch.zeros(2, 0, dtype=torch.long, device=device)]
    for d in range(1, max_degree):
        k = (inc_atom[:-d] == inc_atom[d:]).nonzero().squeeze(1)
        pairs.append(torch.stack([inc_bond[k], inc_bond[k + d]]))
    line_edges = torch.cat(pairs, dim=1)
    r1, c1, v1 = heat_kernel(state.owner[present_bonds], line_edges, s)
    offset = len(atoms)

    # Coordinates average two sites: themselves twice, or the two atoms of an absent pair
    site = torch.zeros(m, 2, dtype=torch.long, device=device)
    site[atoms] = atom_site[atoms][:, None]
    if charge_field is not None:
        charges = (state.field == charge_field).nonzero().squeeze(1)
        to_charge_atom = (state.field[src] == charge_field) & is_atom[dst]
        charge_atom = torch.full((m,), -1, dtype=torch.long, device=device)
        charge_atom[src[to_charge_atom]] = dst[to_charge_atom]
        if (charge_atom[charges] < 0).any():
            raise ValueError("every charge coordinate must be linked to its atom")
        site[charges] = atom_site[charge_atom[charges]][:, None]
    site[present_bonds] = bond_site[present_bonds][:, None]
    site[bonds[~present]] = atom_site[ends[~present]]

    return ClockMap(
        site_owner,
        torch.cat([r0, r1 + offset]), torch.cat([c0, c1 + offset]), torch.cat([v0, v1]),
        site, torch.full((m, 2), 0.5, device=device),
    )


class CTMCReference:
    """Frozen CTMC reference: per field a jump rate and a jump law over its classes."""

    def __init__(self, rates: list[float], pis: list[torch.Tensor], device: Optional[torch.device] = None):
        """Builds the reference, padding jump laws to the largest number of classes with zeros.

        :param rates: Jump rate of each field.
        :param pis: Unnormalised jump law of each field.
        :param device: Device of the tensors.
        """
        if len(rates) != len(pis):
            raise ValueError(f"{len(rates)} rates for {len(pis)} fields")

        self.num_classes = [len(p) for p in pis]
        k_max = max(self.num_classes)
        pi = torch.zeros(len(pis), k_max)
        for f, p in enumerate(pis):
            p = torch.as_tensor(p, dtype=torch.float32)
            if (p < 0).any() or p.sum() <= 0:
                raise ValueError(f"the jump law of field {f} is not a distribution")
            pi[f, : len(p)] = p / p.sum()

        self.rates = torch.as_tensor(rates, dtype=torch.float32, device=device)
        if (self.rates < 0).any():
            raise ValueError(f"rates must be non-negative, got {rates}")

        self.pi = pi.to(device)
        self.log_pi = self.pi.log()

    @property
    def k_max(self) -> int:
        """:return: Largest number of classes over fields."""
        return self.pi.shape[1]

    @staticmethod
    def marginals(state: CategoricalState, num_classes: list[int], smoothing: float = 1.0) -> list[torch.Tensor]:
        """Computes per-field class counts, e.g., to freeze pi to the pretrained model's marginals.

        :param state: States to count classes in.
        :param num_classes: Number of classes of each field.
        :param smoothing: Pseudo-count added to every class.
        :return: Unnormalised jump law of each field.
        """
        pis = []
        for f, k in enumerate(num_classes):
            tok = state.tokens[state.field == f]
            pis.append(torch.bincount(tok.cpu(), minlength=k).float() + smoothing)

        return pis

    def log_transition(self, state: CategoricalState, dt: float | torch.Tensor) -> torch.Tensor:
        """Computes log p_dt(k | x_m) for every coordinate m and class k.

        :param state: Current states.
        :param dt: Time, shared or one per coordinate of shape (M,).
        :return: Log transition probabilities of shape (M, k_max).
        """
        if torch.is_tensor(dt):
            dt = dt.to(state.owner.device)
        stay = torch.exp(-self.rates[state.field] * dt)  # (M,)
        p = (1 - stay)[:, None] * self.pi[state.field]   # (M, K)
        p[torch.arange(len(state.tokens), device=p.device), state.tokens] += stay
        return p.log()

    def endpoint(self, state: CategoricalState, tau: float) -> torch.Tensor:
        """Computes the exact law of every coordinate after time tau.

        :param state: Starting states.
        :param tau: Elapsed time.
        :return: Probabilities of shape (M, k_max).
        """
        return self.log_transition(state, tau).exp()


def twisted_step(
    reference: CTMCReference,
    state: CategoricalState,
    dt: float | torch.Tensor,
    logits: Optional[torch.Tensor] = None,
) -> tuple[CategoricalState, torch.Tensor]:
    """Takes one step of the reference, optionally twisted by logits.

    :param reference: The CTMC reference.
    :param state: Current states.
    :param dt: Time, shared or one per coordinate of shape (M,).
    :param logits: Twist logits of shape (M, k_max), or None for the plain reference.
    :return: New states, and the per-particle log correction log p - log q.
    """
    # The clock is never twisted, so the correction conditional on it keeps the weights exact
    log_p = reference.log_transition(state, dt)
    if logits is None:
        new = torch.distributions.Categorical(logits=log_p).sample()
        return state.with_tokens(new), torch.zeros(len(state), device=log_p.device)

    log_q = log_p + logits
    new = torch.distributions.Categorical(logits=log_q).sample()
    corr = step_correction(log_p, logits, new)
    return state.with_tokens(new), per_particle(corr, state.owner, len(state))


def step_correction(log_p: torch.Tensor, logits: torch.Tensor, new: torch.Tensor) -> torch.Tensor:
    """Computes log p(x'_m) - log q(x'_m) = logsumexp_k (log p + l) - l(x'_m) per coordinate.

    :param log_p: Reference log transition of shape (M, k_max); padded classes are -inf.
    :param logits: Twist logits of shape (M, k_max).
    :param new: Sampled classes of shape (M,).
    :return: Log corrections of shape (M,).
    """
    log_norm = torch.logsumexp(log_p + logits, dim=1)
    return log_norm - logits.gather(1, new[:, None]).squeeze(1)


def per_particle(values: torch.Tensor, owner: torch.Tensor, n: int) -> torch.Tensor:
    """Sums per-coordinate values per particle.

    :param values: Values of shape (M,).
    :param owner: Particle of each coordinate, shape (M,).
    :param n: Number of particles.
    :return: Sums of shape (n,).
    """
    return torch.zeros(n, device=values.device, dtype=values.dtype).index_add(0, owner, values)


def per_particle_mean(h: torch.Tensor, owner: torch.Tensor, n: int) -> torch.Tensor:
    """Averages per-coordinate features per particle.

    :param h: Features of shape (M, H).
    :param owner: Particle of each coordinate, shape (M,).
    :param n: Number of particles.
    :return: Means of shape (n, H).
    """
    total = torch.zeros(n, h.shape[1], device=h.device, dtype=h.dtype).index_add(0, owner, h)
    count = torch.zeros(n, device=h.device, dtype=h.dtype).index_add(0, owner, torch.ones_like(owner, dtype=h.dtype))
    return total / count.clamp_min(1)[:, None]


class TwistNet(nn.Module):
    """Message-passing network that outputs twist logits per coordinate; starts as the identity twist."""

    def __init__(self, num_classes: list[int], hidden: int = 64, layers: int = 3):
        """Builds the network with a zero-initialised head, so an untrained twist is the reference.

        :param num_classes: Number of classes of each field.
        :param hidden: Hidden width.
        :param layers: Number of message-passing rounds.
        """
        super().__init__()
        self.num_fields = len(num_classes)
        self.k_max = max(num_classes)
        self.embed = nn.Embedding(self.num_fields * self.k_max, hidden)
        self.time = nn.Linear(3, hidden)
        self.layers = nn.ModuleList(
            nn.Sequential(nn.Linear(3 * hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
            for _ in range(layers)
        )
        self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(layers))
        self.head = nn.Linear(hidden, self.num_fields * self.k_max)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, state: CategoricalState, t: float, log_clock: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Computes the twist logits.

        :param state: Current states.
        :param t: Time in [0, 1] along the dispersal.
        :param log_clock: log(clock / dt) per coordinate, or None for zero.
        :return: Logits of shape (M, k_max).
        """
        m = len(state.tokens)
        device = state.tokens.device
        tt = torch.tensor([math.sin(math.pi * t), math.cos(math.pi * t)], device=device).expand(m, 2)
        if log_clock is None:
            lc = torch.zeros(m, 1, device=device)
        else:
            lc = log_clock.to(device).clamp(-10, 10)[:, None]
        h = self.embed(state.field * self.k_max + state.tokens) + self.time(torch.cat([tt, lc], dim=1))

        # Each round mixes a coordinate with the mean of its links and the mean of its particle
        src, dst = state.links
        for layer, norm in zip(self.layers, self.norms):
            msg = torch.zeros_like(h).index_add(0, dst, h[src])
            deg = torch.zeros(m, device=device).index_add(0, dst, torch.ones_like(dst, dtype=h.dtype))
            msg = msg / deg.clamp_min(1)[:, None]

            pooled = per_particle_mean(h, state.owner, len(state))[state.owner]
            h = norm(h + layer(torch.cat([h, msg, pooled], dim=1)))

        out = self.head(h).view(m, self.num_fields, self.k_max)
        return out[torch.arange(m, device=device), state.field]


@dataclass
class CTMCRecord:
    """Tokens and clocks of a simulated path at every step, on the coordinate layout of `state`."""

    state: CategoricalState
    tokens: list[torch.Tensor]  # num_steps + 1 tensors of shape (M,)
    clocks: list[torch.Tensor]  # num_steps tensors of shape (M,)
    dt: float                   # nominal step

    @property
    def num_steps(self) -> int:
        """:return: Number of recorded steps."""
        return len(self.tokens) - 1


class CTMCDisperser:
    """`dispersal.Disperser` taking one (twisted) CTMC step per call and recording the path."""

    def __init__(
        self,
        reference: CTMCReference,
        encode: Callable,
        decode: Callable,
        num_steps: int,
        tau: float,
        twist: Optional[TwistNet] = None,
        clock: Optional[Clock] = None,
        clock_kind: str = "gaussian",
        clock_map: Optional[Callable[[CategoricalState], ClockMap]] = None,
    ):
        """Sets up the disperser for one path.

        :param reference: The CTMC reference.
        :param encode: Maps latents to their CategoricalState.
        :param decode: Maps (latents, new tokens) back to latents, keeping continuous parts.
        :param num_steps: Steps the dispersal is split into.
        :param tau: Total dispersal time.
        :param twist: Twist network, or None for the plain reference.
        :param clock: Clock from make_clock of nominal step tau / num_steps, or None for a fixed one.
        :param clock_kind: Kind of the clock, only used to warn about inexact splitting.
        :param clock_map: Builds the ClockMap from the path's start state, or None for one clock per particle.
        """
        self.reference, self.encode, self.decode = reference, encode, decode
        self.num_steps, self.dt, self.twist = num_steps, tau / num_steps, twist
        self.clock = clock if clock is not None else make_clock("gaussian", self.dt)
        self.clock_map_fn = clock_map if clock_map is not None else shared_clock_map
        self.clock_map: Optional[ClockMap] = None
        self.k = 0
        self.log_ratio: Optional[torch.Tensor] = None  # twist correction, for the caller to add to log_w
        self.record: Optional[CTMCRecord] = None

        if clock_kind == "student" and num_steps > 1:
            warnings.warn(
                f"the Student-t clock is not stable, so splitting the CTMC dispersal into {num_steps} "
                "steps changes its endpoint law, as for the continuous Student-t reference",
                RuntimeWarning,
                stacklevel=2,
            )

    @torch.no_grad()
    def __call__(self, x, scale: float, cfg):
        """Takes one step of the path.

        :param x: Current latents.
        :param scale: Unused; the step length is fixed by the clock.
        :param cfg: Unused.
        :return: Latents after the step.
        """
        state = self.encode(x)
        device = state.tokens.device
        if self.record is None:
            self.record = CTMCRecord(state, [state.tokens], [], self.dt)
            self.log_ratio = torch.zeros(len(state), device=device)

        # Built once from the path's start, so it is fixed along the path and splitting stays exact
        if self.clock_map is None:
            self.clock_map = self.clock_map_fn(state)
        clock = self.clock_map.apply(self.clock(self.clock_map.num_sites, device))
        logits = None
        if self.twist is not None:
            logits = self.twist(state, self.k / self.num_steps, (clock / self.dt).log())
        new, corr = twisted_step(self.reference, state, clock, logits)

        self.k += 1
        self.log_ratio = self.log_ratio + corr
        self.record.tokens.append(new.tokens)
        self.record.clocks.append(clock)
        return self.decode(x, new.tokens)


def path_log_ratio(
    twist: TwistNet,
    reference: CTMCReference,
    record: CTMCRecord,
    idx: torch.Tensor,
) -> torch.Tensor:
    """Computes sum_k log p / q_theta along recorded paths, differentiable in the twist.

    :param twist: Twist network.
    :param reference: The CTMC reference.
    :param record: Recorded paths.
    :param idx: Particles to evaluate.
    :return: Log ratios of shape (len(idx),).
    """
    state, coords = record.state.subset(idx)
    total = torch.zeros(len(idx), device=state.tokens.device)
    for k in range(record.num_steps):
        s = state.with_tokens(record.tokens[k][coords])
        clock = record.clocks[k][coords.to(record.clocks[k].device)]
        logits = twist(s, k / record.num_steps, (clock / record.dt).log())
        log_p = reference.log_transition(s, clock)
        corr = step_correction(log_p, logits, record.tokens[k + 1][coords])
        total = total + per_particle(corr, s.owner, len(idx))

    return total


def fit_twist(
    twist: TwistNet,
    optimizer: torch.optim.Optimizer,
    reference: CTMCReference,
    record: CTMCRecord,
    base_log_w: torch.Tensor,
    steps: int,
    batch_size: int,
) -> float:
    """Fits the twist on recorded paths with the log-variance loss against the target.

    :param twist: Twist network, trained in place.
    :param optimizer: Optimizer of the twist.
    :param reference: The CTMC reference.
    :param record: Recorded paths.
    :param base_log_w: Twist-free target log weight per path (-int V + beta alpha), -inf if excluded.
    :param steps: Number of gradient steps.
    :param batch_size: Paths per step.
    :return: Mean loss, or nan if fewer than two paths are alive.
    """
    alive = base_log_w.isfinite().nonzero().squeeze(1)
    if len(alive) < 2 or steps <= 0:
        return float("nan")

    base = base_log_w.detach()
    twist.train()
    loss_sum = 0.0
    for _ in range(steps):
        idx = alive[torch.randperm(len(alive), device=alive.device)[:batch_size]]
        log_ratio = base[idx] + path_log_ratio(twist, reference, record, idx)
        loss = log_ratio.var()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(twist.parameters(), 1.0)
        optimizer.step()
        loss_sum += loss.item()

    twist.eval()
    return loss_sum / steps
