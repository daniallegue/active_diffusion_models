from .toy import ToyProblemSetup
from .corridor import CorridorProblemSetup
from .terrain import TerrainIslandsProblemSetup
from .mnist_latent import MNISTLatentProblemSetup


setups = {
    "toy": ToyProblemSetup,
    "corridor": CorridorProblemSetup,
    "terrain": TerrainIslandsProblemSetup,
    "mnist_latent": MNISTLatentProblemSetup,
}

# Molecule and image setups need DGL / RDKit / CLIP, so they are optional for local toy runs
try:
    from .molecules import QM9ProblemSetup, GEOMDrugsProblemSetup
    setups.update(qm9=QM9ProblemSetup, geom_drugs=GEOMDrugsProblemSetup)
except ImportError:
    pass

try:
    from .stable_diffusion import StableDiffusionProblemSetup
    setups["stable_diffusion"] = StableDiffusionProblemSetup
except ImportError:
    pass
