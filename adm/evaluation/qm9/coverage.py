"""Coverage of the QM9 runs: distinct Bemis-Murcko scaffolds among the valid molecules of each eval snapshot.

ECFP4 Tanimoto is near-degenerate on QM9 (molecules of <=9 heavy atoms barely share bits, so 8040 pooled samples
give 6245 clusters at a 0.6 radius and the count just restates validity). Scaffolds are coarse enough to
separate the arms and are the usual coverage notion for molecular design.

    pixi run python -m adm.evaluation.qm9.coverage --dir experiments/qm9_v8
"""

from pathlib import Path
import argparse
import gzip
import json

from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")


def valid_mols(path: Path) -> list[Chem.Mol]:
    """Sanitised molecules of one snapshot; the writer stores unsanitised blocks, so parse then sanitise."""
    out = []
    with gzip.open(path, "rb") as f:
        for mol in Chem.ForwardSDMolSupplier(f, sanitize=False, removeHs=False, strictParsing=False):
            if mol is None:
                continue
            try:
                copy = Chem.Mol(mol)
                Chem.SanitizeMol(copy)
                out.append(copy)
            except Exception:  # noqa: BLE001 - an unsanitisable block is simply not a valid molecule
                continue
    return out


def scaffolds(mols: list[Chem.Mol]) -> set[str]:
    out = set()
    for mol in mols:
        try:
            out.add(MurckoScaffold.MurckoScaffoldSmiles(mol=mol))
        except Exception:  # noqa: BLE001
            continue
    return out


def arm_series(run: Path, per_round: int) -> list[dict]:
    """Per snapshot: queries spent, valid count, distinct scaffolds, and scaffolds banked up to here."""
    rows, seen = [], set()
    for snap in sorted((run / "eval").iterdir()):
        sdf = snap / "samples.sdf.gz"
        if not sdf.exists():
            continue
        mols = valid_mols(sdf)
        here = scaffolds(mols)
        seen |= here
        rows.append({
            "iter": int(snap.name),
            "queries": per_round * (int(snap.name) + 1),
            "valid": len(mols),
            "scaffolds": len(here),
            "cumulative": len(seen),
        })
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", type=Path, default=Path("experiments/qm9_v8"))
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    data = {}
    for arm, per_round in (("abe", 16), ("actflow", 64)):
        run = args.dir / arm
        if not (run / "eval").is_dir():
            continue
        data[arm] = arm_series(run, per_round)
        last = data[arm][-1]
        print(f"{arm:8s} {len(data[arm])} snapshots, final: {last['valid']} valid, "
              f"{last['scaffolds']} scaffolds, {last['cumulative']} cumulative")

    out = args.out or args.dir / "coverage.json"
    out.write_text(json.dumps(data, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
