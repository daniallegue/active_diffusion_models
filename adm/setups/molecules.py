from typing import Optional, Any, Callable
from itertools import pairwise
import math

import numpy as np
import torch
import torch.nn.functional as F
import dgl
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Draw, AllChem, Crippen, QED, rdFingerprintGenerator, rdMolDescriptors
from flowmol.data_processing.utils import build_edge_idxs
from flowmol.analysis.molecule_builder import SampledMolecule, bond_type_to_idx
from diffusiongym import  BaseModel, Environment
from diffusiongym.molecules import DDGraph, QM9BaseModel, GEOMBaseModel
from diffusiongym.molecules.rewards.xtb import parallel_xtb
from diffusiongym.molecules.rewards.utils import is_valid, is_not_fragmented
from diffusiongym.utils import temporary_workdir
from vendi_score import vendi, molecule_utils
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from pathlib import Path
from argparse import ArgumentParser
import gzip
import os

import adm.sa_scorer.sascorer as sascorer
from adm.ctmc import CategoricalState, ClockMap, molecular_clock_map
from adm.setups.problem_setup import ProblemSetup
from adm.uncertainty import UncertaintyEstimator
from adm.utils import Batch


FINGERPRINT_SIZE = 2048
NUM_CHARGES = 6      # formal charges -2..3, as in `_mols_to_graph`
NUM_BOND_TYPES = 5   # the classes of flowmol's `bond_type_to_idx`, "no bond" included
COVERAGE_TANIMOTO = 0.85  # ActFlow's QM9 coverage radius
MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=FINGERPRINT_SIZE)

# Extra predicates a design must satisfy on top of being a well-formed molecule. "valid" reproduces the
# original behaviour. The rest exist because validity is near-saturated on QM9 (the pretrained model is at
# 96.9%), so it leaves no headroom for exploration to show in; the hit rates below were measured on 122
# pretrained samples. QED and ring count anticorrelate on QM9 (-0.33), so the conjunction is a genuinely
# competing pair of objectives rather than a single harder one. Do not add a QED > 0.6 target: QM9's
# ten-heavy-atom ceiling puts the observed maximum at 0.584, so it is unreachable by construction.
TARGETS: dict[str, tuple[Callable[[Chem.Mol], bool], str]] = {
    "valid": (lambda m: True, "well-formed only (96.9% of pretrained samples)"),
    "qed05": (lambda m: QED.qed(m) > 0.5, "QED > 0.5 (23.0%)"),
    "rings3": (lambda m: rdMolDescriptors.CalcNumRings(m) >= 3, "at least 3 rings (22.1%)"),
    "qed05_rings2": (lambda m: QED.qed(m) > 0.5 and rdMolDescriptors.CalcNumRings(m) >= 2,
                     "QED > 0.5 and at least 2 rings (3.3%)"),
}


class MoleculeProblemSetup(ProblemSetup[DDGraph]):
    def __init__(self, dataset: str, args: dict, device: Optional[torch.device] = None):
        RDLogger.DisableLog("rdApp.*")  # type: ignore

        self.geometry_opt: str = args["mol_geometry_opt"]
        self.target: str = args.get("mol_target", "valid")
        if self.target not in TARGETS:
            raise ValueError(f"Unknown --mol_target {self.target!r}; choose from {sorted(TARGETS)}")
        self.disperse_batch_size: int = args.get("mol_disperse_batch_size", 256)
        self.ctmc_rates = [args.get(f"mol_ctmc_rate_{f}", r) for f, r in (("atom", 0.05), ("charge", 0.02), ("bond", 0.02))]

        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if dataset == "qm9":
            self._base_model = QM9BaseModel(device=device)
        elif dataset == "geom_drugs":
            self._base_model = GEOMBaseModel(device=device)
        else:
            raise ValueError(f"Unknown dataset: {dataset}")

        self.atom_type_map = self.base_model.model.atom_type_map
        self.atom_type_to_idx = { atom_type: i for i, atom_type in enumerate(self.atom_type_map) }

    @classmethod
    def add_args(cls, parser: ArgumentParser):
        parser.add_argument("--mol_geometry_opt", type=str, choices=["none", "mmff", "uff", "gfn2"], default="mmff")
        parser.add_argument("--mol_target", type=str, choices=sorted(TARGETS), default="valid",
                            help="Predicate a design must satisfy to count as a hit, on top of being a "
                                 "well-formed molecule: " + "; ".join(f"{k} = {d}" for k, (_, d) in TARGETS.items()))
        parser.add_argument("--mol_disperse_batch_size", type=int, default=256, help="Molecules regenerated at once by ABE's dispersal")
        parser.add_argument("--mol_ctmc_rate_atom", type=float, default=0.05, help="Jumps per atom type per unit disperse_time of the CTMC reference")
        parser.add_argument("--mol_ctmc_rate_charge", type=float, default=0.02, help="Jumps per formal charge per unit disperse_time of the CTMC reference")
        parser.add_argument("--mol_ctmc_rate_bond", type=float, default=0.02, help="Jumps per atom pair's bond type per unit disperse_time of the CTMC reference")

    @property
    def base_model(self) -> BaseModel[DDGraph]:
        return self._base_model

    def _is_mol_valid(self, mol: Chem.Mol) -> bool:
        """:return: Whether `mol` counts as a hit: well-formed, and satisfying `--mol_target`.

        Every caller of the verifier routes through here, so the target applies to ABE's queries, to
        ActFlow's guided samples and to the `model_valid` eval alike, keeping the three comparable.
        """
        if self.target == "valid":
            return is_valid(mol) and is_not_fragmented(mol)

        # `is_valid` sanitises in place, and a molecule it has touched can no longer be kekulised, so QED
        # raises on it. Score an untouched copy, or the target silently reads a corrupted molecule.
        probe = Chem.Mol(mol)
        if not (is_valid(mol) and is_not_fragmented(mol)):
            return False
        try:
            # The untouched copy has no ring info, so ring-based predicates raise "RingInfo not initialized"
            # on every molecule (rings3 and qed05_rings2 read zero hits); QED builds its own. Symmetrised SSSR
            # is the count sanitisation would give.
            probe.UpdatePropertyCache(strict=False)
            Chem.GetSymmSSSR(probe)
            return TARGETS[self.target][0](probe)
        except Exception:
            # A molecule RDKit parses but cannot score (sanitisation edge cases) is not a hit
            return False

    def validity(self, samples: DDGraph, kwargs: dict) -> torch.Tensor:
        valids = torch.ones(len(samples), dtype=torch.bool)

        samples.graph.edata["ue_mask"] = samples.ue_mask
        batched_graph = samples.graph.cpu()

        for i, g in enumerate(dgl.unbatch(batched_graph)):
            # Check if it passes rdkit validity rules
            mol = SampledMolecule(g, self.base_model.model.atom_type_map).rdkit_mol
            valids[i] = self._is_mol_valid(mol)

        return valids

    @property
    def feature_layer(self) -> str:
        return "model.vector_field.node_output_head.0"

    def _postprocess_graph(self, samples: DDGraph) -> DDGraph:
        graph = samples.graph.clone()

        def _discretize(x):
            # argmax finds the class index, one_hot creates the vector
            # type_as ensures we match the original float precision and device
            return F.one_hot(x.argmax(dim=-1), num_classes=x.shape[-1]).type_as(x)

        x_key = "x_1" if "x_1" in graph.ndata.keys() else "x_t"
        a_key = "a_1" if "a_1" in graph.ndata.keys() else "a_t"
        c_key = "c_1" if "c_1" in graph.ndata.keys() else "c_t"
        e_key = "e_1" if "e_1" in graph.edata.keys() else "e_t"

        # Set categorical features to be one-hot encoded
        graph.ndata[a_key] = _discretize(graph.ndata[a_key])
        graph.ndata[c_key] = _discretize(graph.ndata[c_key])
        graph.edata[e_key] = _discretize(graph.edata[e_key])

        # Relax the geometry, otherwise the structures will become increasingly distorted
        graph.edata["ue_mask"] = samples.ue_mask
        if self.geometry_opt != "none":
            graphs = []
            for g in dgl.unbatch(graph):
                g = relax_positions(g, self.base_model.model.atom_type_map, self.geometry_opt)
                graphs.append(g)

            graph = dgl.batch(graphs)

        # Remove center of mass
        init_coms = dgl.readout_nodes(graph, feat=x_key, op="mean")
        graph.ndata[x_key] = graph.ndata[x_key] - init_coms[samples.n_idx]

        return DDGraph(graph, samples.ue_mask, samples.n_idx, samples.e_idx)

    def postprocess_latents(self, batch: Batch[DDGraph]) -> DDGraph:
        return self._postprocess_graph(batch.latents)

    @torch.no_grad()
    def disperse(
        self,
        env: Environment[DDGraph],
        latents: DDGraph,
        scale: float,
        noise: Callable[[int, int], torch.Tensor],
    ) -> DDGraph:
        """Disperses molecules by partial noising, to a reference-drawn noise-to-signal ratio, and regeneration.

        :param env: Environment of the current model.
        :param latents: Molecules to perturb; their number of atoms is kept.
        :param scale: Unused; carried by noise.
        :param noise: ABE's reference sampler, whose |draw| is each molecule's noise-to-signal ratio.
        :return: Regenerated molecules.
        """
        ratio = noise(len(latents), 1).abs().squeeze(1).to(latents.device)
        t = self._noise_time(ratio)

        bs = self.disperse_batch_size
        regenerated = [self._regenerate(env, latents[i:i + bs], t[i:i + bs]) for i in range(0, len(latents), bs)]
        return self._postprocess_graph(DDGraph.collate(regenerated))

    def _noise_time(self, ratio: torch.Tensor) -> torch.Tensor:
        """Inverts the positions' cosine schedule alpha_t = sin^2(pi / 2 t^nu) for a noise-to-signal ratio.

        :param ratio: Target beta_t / alpha_t per molecule.
        :return: Times t, clamped to [2e-2, 1 - 1e-3].
        """
        nu = self.base_model.scheduler.schedulers["x_t"].nu
        alpha = 1 / (1 + ratio)
        t = (2 / math.pi * torch.asin(alpha.sqrt())) ** (1 / nu)

        # Sampling starts at 2e-2 to avoid the singularity at 0
        return t.clamp(2e-2, 1 - 1e-3)

    def _regenerate(self, env: Environment[DDGraph], x1: DDGraph, t: torch.Tensor) -> DDGraph:
        """Noises each molecule to its own time t and integrates the dynamics of env back to t = 1.

        :param env: Environment of the current model.
        :param x1: Clean molecules.
        :param t: Noise time per molecule; a molecule only moves once the shared grid passes its t.
        :return: Regenerated molecules on x1's graph layout.
        """
        scheduler = self.base_model.scheduler
        x = scheduler.alpha(x1, t) * x1 + scheduler.beta(x1, t) * x1.randn_like()

        grid = torch.linspace(t.min().item(), 1.0, env.discretization_steps + 1).tolist()
        for t0, t1 in pairwise(grid):
            t_curr = t.clamp(min=t0)
            dt = (t1 - t_curr).clamp(min=0)
            if not (dt > 0).any():
                continue

            drift, _ = env.drift(x, t_curr)
            diffusion = env.diffusion(x, t_curr)
            x = x + per_graph(x, dt) * drift + per_graph(x, dt.sqrt()) * diffusion * x.randn_like()

        # Write the regenerated features back into the original graph, such that its other data, e.g.,
        # the upper edge mask, is kept and it can be batched with other latents
        graph = x1.graph.clone()
        for key, val in x.graph.ndata.items():
            graph.ndata[key] = val
        for key, val in x.graph.edata.items():
            graph.edata[key] = val

        return DDGraph(graph, x1.ue_mask, x1.n_idx, x1.e_idx)

    @staticmethod
    def _feature_keys(graph: dgl.DGLGraph) -> tuple[str, str, str]:
        """Finds the atom, charge and bond feature keys, clean (_1) or noised (_t).

        :param graph: Molecular graph.
        :return: (atom key, charge key, bond key).
        """
        a_key = "a_1" if "a_1" in graph.ndata.keys() else "a_t"
        c_key = "c_1" if "c_1" in graph.ndata.keys() else "c_t"
        e_key = "e_1" if "e_1" in graph.edata.keys() else "e_t"
        return a_key, c_key, e_key

    def categorical_fields(self) -> tuple[list[int], list[float]]:
        """Describes atom types, formal charges and bond types as the CTMC reference's fields.

        :return: Number of classes and jump rate of each field.
        """
        return [len(self.atom_type_map), NUM_CHARGES, NUM_BOND_TYPES], list(self.ctmc_rates)

    def encode_categorical(self, latents: DDGraph) -> CategoricalState:
        """Encodes molecules as [atom types | charges | bonds per upper atom pair], linking atom-charge and bond-atoms.

        :param latents: Molecules.
        :return: The categorical state.
        """
        g = latents.graph
        a_key, c_key, e_key = self._feature_keys(g)
        device = g.ndata[a_key].device
        ue = latents.ue_mask.bool().to(device)
        upper = ue.nonzero().squeeze(1)
        num_nodes, num_bonds = g.num_nodes(), len(upper)

        tokens = torch.cat([
            g.ndata[a_key].argmax(-1), g.ndata[c_key].argmax(-1), g.edata[e_key][upper].argmax(-1),
        ])
        field = torch.cat([
            torch.zeros(num_nodes, dtype=torch.long, device=device),
            torch.ones(num_nodes, dtype=torch.long, device=device),
            torch.full((num_bonds,), 2, dtype=torch.long, device=device),
        ])
        n_idx, e_idx = latents.n_idx.to(device), latents.e_idx.to(device)
        owner = torch.cat([n_idx, n_idx, e_idx[upper]])

        src, dst = (v.to(device) for v in g.edges())
        atom = torch.arange(num_nodes, device=device)
        bond = 2 * num_nodes + torch.arange(num_bonds, device=device)
        pairs = torch.cat([
            torch.stack([atom, num_nodes + atom], dim=1),
            torch.stack([bond, src[upper]], dim=1),
            torch.stack([bond, dst[upper]], dim=1),
        ])
        links = torch.cat([pairs, pairs.flip(1)]).T

        return CategoricalState(tokens, field, owner, links, len(latents))

    def decode_categorical(self, latents: DDGraph, tokens: torch.Tensor) -> DDGraph:
        """Writes tokens back as one-hot features, mirroring each bond onto its reverse edge.

        :param latents: Molecules.
        :param tokens: Classes on the layout of encode_categorical(latents).
        :return: Updated molecules; positions are kept.
        """
        g = latents.graph.clone()
        a_key, c_key, e_key = self._feature_keys(g)
        device = g.ndata[a_key].device
        tokens = tokens.to(device)
        ue = latents.ue_mask.bool().to(device)
        upper = ue.nonzero().squeeze(1)
        num_nodes = g.num_nodes()

        atoms, charges, bonds = tokens[:num_nodes], tokens[num_nodes:2 * num_nodes], tokens[2 * num_nodes:]
        g.ndata[a_key] = F.one_hot(atoms, g.ndata[a_key].shape[-1]).type_as(g.ndata[a_key])
        g.ndata[c_key] = F.one_hot(charges, g.ndata[c_key].shape[-1]).type_as(g.ndata[c_key])

        e = g.edata[e_key].clone()
        e[upper] = F.one_hot(bonds, e.shape[-1]).type_as(e)
        lower = reverse_edges(g, upper)
        found = lower >= 0
        e[lower[found]] = e[upper[found]]
        g.edata[e_key] = e

        return DDGraph(g, latents.ue_mask, latents.n_idx, latents.e_idx)

    def heat_clock_map(self, state: CategoricalState, heat_time: float) -> ClockMap:
        """Builds clocks heat-smoothed over the molecule, see adm.ctmc.molecular_clock_map.

        :param state: Categorical state of the molecules.
        :param heat_time: Heat time of the kernels.
        :return: The clock map.
        """
        return molecular_clock_map(state, heat_time, no_bond=bond_type_to_idx[None])

    def distance_features(self, latents: DDGraph) -> torch.Tensor:
        """Computes Morgan fingerprints; unparseable molecules get an empty one, at distance 1 from all.

        :param latents: Molecules.
        :return: Fingerprints of shape (n, FINGERPRINT_SIZE).
        """
        mols = self._graph_to_mols(self.base_model.postprocess(latents.to("cpu")))

        fps = torch.zeros(len(mols), FINGERPRINT_SIZE)
        for i, mol in enumerate(mols):
            if mol is None:
                continue

            try:
                mol.UpdatePropertyCache(strict=False)
                Chem.FastFindRings(mol)
                fps[i] = torch.from_numpy(MORGAN.GetFingerprintAsNumPy(mol).astype(np.float32))
            except Exception:
                pass

        return fps

    def distance(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Computes pairwise Tanimoto distances between fingerprints.

        :param a: Fingerprints of shape (n, f).
        :param b: Fingerprints of shape (m, f).
        :return: Distances of shape (n, m).
        """
        inter = a @ b.T
        union = a.sum(1, keepdim=True) + b.sum(1) - inter
        return torch.where(union > 0, 1 - inter / union.clamp(min=1), torch.ones_like(inter))

    def postprocess_features(self, latents: DDGraph, feats: torch.Tensor) -> torch.Tensor:
        # `feats` is a tensor of shape (num_nodes, feature_dim), which we want to take the mean over
        # for each graph in the batch. We have the indices that each node belongs to which graph in x.n_idx.
        device = latents.device
        num_nodes, feature_dim = feats.shape
        num_graphs = int(latents.n_idx.max().item()) + 1

        # Sum features per graph
        graph_sums = torch.zeros(num_graphs, feature_dim, device=device)
        graph_sums.index_add_(0, latents.n_idx, feats)
        # Count nodes per graph
        graph_counts = torch.zeros(num_graphs, device=device)
        graph_counts.index_add_(0, latents.n_idx, torch.ones(num_nodes, device=device))

        # Mean pooling
        return graph_sums / graph_counts.unsqueeze(1)

    def _graph_to_mols(self, samples: DDGraph) -> list[Chem.Mol | None]:
        samples.graph.edata["ue_mask"] = samples.ue_mask

        mols = []
        for g in dgl.unbatch(samples.graph):
            mol = SampledMolecule(g.cpu(), self.atom_type_map).rdkit_mol
            mols.append(mol)

        return mols

    def _mols_to_graph(self, mols: list[Chem.Mol]) -> dgl.DGLGraph:
        graphs = []
        for mol in mols:
            n = mol.GetNumAtoms()

            atom_positions = torch.from_numpy(mol.GetConformer().GetPositions())
            atom_types_idx = torch.zeros(n, dtype=torch.int64)
            atom_charges = torch.zeros(n, dtype=torch.int64)

            for i, atom in enumerate(mol.GetAtoms()):
                atom_types_idx[i] = self.atom_type_to_idx[atom.GetSymbol()]
                atom_charges[i] = atom.GetFormalCharge()

            src, dst = build_edge_idxs(n)
            g = dgl.graph((src, dst), num_nodes=n)

            e_idx = torch.empty(g.num_edges(), dtype=torch.int64)
            for k in range(g.num_edges()):
                a = int(src[k])
                b = int(dst[k])
                bond = mol.GetBondBetweenAtoms(a, b)
                bond_type = bond.GetBondType() if bond is not None else None
                e_idx[k] = bond_type_to_idx[bond_type]

            g.ndata["x_1"] = atom_positions
            g.ndata["a_1"] = F.one_hot(atom_types_idx, num_classes=len(self.atom_type_map)).float()
            g.ndata["c_1"] = F.one_hot(atom_charges + 2, num_classes=6).float()
            g.edata["e_1"] = F.one_hot(e_idx, num_classes=5).float()

            graphs.append(g)

        return dgl.batch(graphs)

    @torch.no_grad()
    def visualize_sample(
        self,
        env: Environment[DDGraph],
        uncertainty: UncertaintyEstimator[DDGraph],
        batch: Batch[DDGraph],
    ) -> Figure:
        mols = self._graph_to_mols(batch.samples)

        fig = plt.figure(figsize=(12, 8))
        cols = 8
        rows = (len(mols) + cols - 1) // cols
        for i, (mol, is_valid) in enumerate(zip(mols, batch.valids)):
            ax = fig.add_subplot(rows, cols, i + 1)
            if is_valid:
                ax.set_title("Valid", color="green", fontsize=8)
            else:
                ax.set_title("Invalid", color="red", fontsize=8)

            ax.axis("off")
            if mol is not None:
                try:
                    img = Draw.MolToImage(mol, size=(150, 150))
                    ax.imshow(img)
                except Exception:
                    pass

        return fig

    def eval_sampling_kwargs(self, n: int) -> dict:
        # Fix the atom sizes seen during evaluation
        probs = self.base_model.model.n_atoms_dist.probs

        expected = n * probs
        counts = expected.round().long()

        # Correct for rounding errors
        remainder = n - counts.sum()
        if remainder > 0:
            fractional = expected - counts
            extra = torch.topk(fractional, remainder).indices
            counts[extra] += 1

        indices = torch.arange(len(counts), device=counts.device)
        result = torch.repeat_interleave(indices, counts)

        # Randomly order result
        perm = torch.randperm(result.numel(), device=result.device)
        result = result[perm]

        return { "n_atoms": result }

    def save_samples(self, samples: DDGraph, kwargs: dict, dir: Path) -> bool:
        samples = self._postprocess_graph(samples)
        mols = self._graph_to_mols(samples)
        mols = [mol for mol in mols if mol is not None and self._is_mol_valid(mol)]

        sdf_path = dir / "samples.sdf.gz"
        with gzip.open(sdf_path, "wt") as f:
            w = Chem.SDWriter(f)
            for mol in mols:
                try:
                    w.write(mol)
                except Exception as e:
                    print(f"Failed to write molecule: {e}")
                    pass
            w.close()

        return True

    def load_samples(self, dir: Path) -> tuple[DDGraph, dict]:
        sdf_path = dir / "samples.sdf.gz"
        if not sdf_path.exists():
            raise FileNotFoundError(f"No samples found in {dir}")

        mols = []
        with gzip.open(sdf_path, "rb") as f:
            suppl = Chem.ForwardSDMolSupplier(f, sanitize=False, removeHs=False, strictParsing=False)
            for mol in suppl:
                if mol is not None:
                    mols.append(mol)

        graph = self._mols_to_graph(mols)
        return DDGraph(graph), {}

    def compute_metrics(self, samples: DDGraph, kwargs: dict) -> dict[str, float]:
        mols = self._graph_to_mols(samples)
        mols = [mol for mol in mols if mol is not None and self._is_mol_valid(mol)]

        K = molecule_utils.get_tanimoto_K(mols)
        vendi_score = vendi.score_K(K)

        n = len(mols)
        D = 1 - K
        avg_pairwise_dist = D.sum() / (n * (n - 1))

        return {
            "vendi": float(vendi_score),
            "avg_pairwise_dist": float(avg_pairwise_dist),
            "coverage_tanimoto": float(self.tanimoto_coverage(mols)),
        }

    @staticmethod
    def tanimoto_coverage(mols: list[Chem.Mol], threshold: float = COVERAGE_TANIMOTO) -> int:
        """Counts clusters by greedy sphere exclusion, as in ActFlow's QM9 appendix (H.3).

        A molecule opens a new cluster when its Tanimoto similarity (Morgan, radius 2, 2048 bits) to every
        earlier centre is below `threshold`.

        :param mols: Valid molecules of one evaluation batch.
        :param threshold: Similarity at or above which a molecule falls in an existing cluster.
        :return: Number of clusters.
        """
        centres: list = []
        for mol in mols:
            fp = MORGAN.GetFingerprint(mol)
            if not centres or max(DataStructs.BulkTanimotoSimilarity(fp, centres)) < threshold:
                centres.append(fp)

        return len(centres)

    def compute_sample_metrics(self, samples: DDGraph, kwargs: dict) -> list[dict[str, Any]]:
        # In case these were not loaded from file, we need to relax geometry
        samples = self._postprocess_graph(samples)
        mols = self._graph_to_mols(samples)

        valid_indices = [i for i, mol in enumerate(mols) if mol is not None and self._is_mol_valid(mol)]
        valid_mols = [mols[i] for i in valid_indices]
        res = parallel_xtb(valid_mols)

        metrics: list[dict[str, Any]] = [{ "is_valid": True } for _ in mols]
        metric_names = ["energy", "homo", "lumo", "homo_lumo_gap", "dipole_moment", "polarizability", "heat_capacity"]
        for mol, idx, xtb_res in zip(valid_mols, valid_indices, res):
            if xtb_res is None:
                continue

            for name in metric_names:
                metrics[idx][name] = getattr(xtb_res, name)
            metrics[idx]["qed"] = QED.qed(mol)
            metrics[idx]["logp"] = Crippen.MolLogP(mol)  # type: ignore
            metrics[idx]["sa_score"] = sascorer.calculateScore(mol)

        return metrics


class QM9ProblemSetup(MoleculeProblemSetup):
    def __init__(self, args: dict, device: Optional[torch.device] = None):
        super().__init__(dataset="qm9", args=args, device=device)


class GEOMDrugsProblemSetup(MoleculeProblemSetup):
    def __init__(self, args: dict, device: Optional[torch.device] = None):
        super().__init__(dataset="geom_drugs", args=args, device=device)


def reverse_edges(g: dgl.DGLGraph, edges: torch.Tensor) -> torch.Tensor:
    """Finds the reverse of each edge.

    :param g: Graph.
    :param edges: Edge ids u -> v.
    :return: Ids of the edges v -> u, -1 where missing.
    """
    src, dst = g.edges()
    n = g.num_nodes()
    keys = src.long() * n + dst.long()
    sorted_keys, perm = keys.sort()
    want = dst[edges].long() * n + src[edges].long()
    pos = torch.searchsorted(sorted_keys, want).clamp(max=len(keys) - 1)
    return torch.where(sorted_keys[pos] == want, perm[pos], torch.full_like(pos, -1))


def per_graph(x: DDGraph, values: torch.Tensor) -> DDGraph:
    """Broadcasts one value per molecule to all of its node and edge features.

    :param x: Molecules.
    :param values: One value per molecule.
    :return: Graph-shaped values.
    """
    graph = x._get_empty_graph()
    for key in x.graph.ndata:
        graph.ndata[key] = values[x.n_idx].unsqueeze(-1)
    for key in x.graph.edata:
        graph.edata[key] = values[x.e_idx].unsqueeze(-1)

    return DDGraph(graph, x.ue_mask, x.n_idx, x.e_idx)


def relax_positions(g: dgl.DGLGraph, atom_type_map: list[str], alg: str = "mmff") -> dgl.DGLGraph:
    g_relaxed = g.clone()

    if "x_1" not in g_relaxed.ndata.keys():
        g_relaxed.ndata["x_1"] = g_relaxed.ndata["x_t"]

    if "a_1" not in g_relaxed.ndata.keys():
        g_relaxed.ndata["a_1"] = g_relaxed.ndata["a_t"]

    if "c_1" not in g_relaxed.ndata.keys():
        g_relaxed.ndata["c_1"] = g_relaxed.ndata["c_t"]

    if "e_1" not in g_relaxed.edata.keys():
        g_relaxed.edata["e_1"] = g_relaxed.edata["e_t"]

    mol = SampledMolecule(g_relaxed, atom_type_map).rdkit_mol
    if mol is None or not is_valid(mol):
        return g

    if alg == "mmff":
        # Sometimes it crashes in the middle of a run, so we guard with try-except
        try:
            AllChem.MMFFOptimizeMolecule(mol)  # type: ignore
        except:
            pass
    elif alg == "uff":
        try:
            AllChem.UFFOptimizeMolecule(mol)  # type: ignore
        except:
            pass
    elif alg == "gfn2":
        mol = xtb_relax_geometry(mol)
    else:
        raise ValueError(f"Unknown geometry optimization algorithm: {alg}")

    if mol is None:
        return g

    positions = torch.from_numpy(mol.GetConformer().GetPositions())

    x_key = "x_1" if "x_1" in g.ndata.keys() else "x_t"
    g.ndata[x_key] = positions.to(g.device).type_as(g.ndata[x_key])  # type: ignore

    return g


def xtb_relax_geometry(mol: Chem.Mol) -> Chem.Mol | None:
    """Relax the geometry of a molecule using GFN2-xTB optimization.

    Parameters
    ----------
    mol : Chem.Mol
        The molecule to relax.

    Returns
    -------
    relaxed_mol : Chem.Mol | None
        The molecule with relaxed geometry. If any runtime errors, returns None.
    """
    with temporary_workdir():
        # Write molecule to XYZ file
        xyz_file = Path("input.xyz")
        output_file = Path("xtbopt.xyz")

        # Convert RDKit mol to XYZ format
        Chem.MolToXYZFile(mol, str(xyz_file))

        # Optimize geometry
        os.system(f"xtb {xyz_file} --opt --gfn 2 > /dev/null 2>&1")

        if not output_file.exists():
            return None

        # Load optimized structure back into RDKit
        opt_mol = Chem.MolFromXYZFile(str(output_file))  # type: ignore
        if opt_mol is None:
            return None

        # Copy the optimized coordinates to the original molecule
        opt_conf = opt_mol.GetConformer()
        conf = mol.GetConformer()
        for i in range(mol.GetNumAtoms()):
            conf.SetAtomPosition(i, opt_conf.GetAtomPosition(i))  # type: ignore

    return mol
