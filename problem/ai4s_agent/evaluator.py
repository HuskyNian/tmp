import json
import math
import random
import re
import hashlib
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, Crippen, Descriptors, Lipinski, rdMolDescriptors

try:
    from tdc import Oracle
except Exception:
    Oracle = None

try:
    from openbabel import openbabel as ob
    from vina import Vina
except Exception:
    ob = None
    Vina = None


ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_TARGET_PDB = Path(__file__).resolve().parent / "target.pdb"
DEFAULT_ZINC_PATH = ROOT_DIR / "data" / "zinc.tab"


def _cfg_get(config, key, default=None):
    if config is None:
        return default
    if isinstance(config, dict):
        cur = config
        for part in key.split("."):
            if isinstance(cur, dict) and part in cur:
                cur = cur[part]
            else:
                return default
        return cur
    if hasattr(config, "get"):
        try:
            return config.get(key, default=default)
        except TypeError:
            return config.get(key, default)
    return default


def _extract_candidate(value):
    if "<candidate>" in value and "</candidate>" in value:
        value = value.split("<candidate>", 1)[1].rsplit("</candidate>", 1)[0]
    return value.strip()


def _parse_candidate(value):
    candidate = _extract_candidate(value)
    route = ""
    try:
        data = json.loads(candidate)
        if isinstance(data, dict):
            smiles = data.get("mol_smiles") or data.get("smiles") or data.get("molecule") or ""
            return str(smiles).strip(), str(data.get("route", "")).strip()
    except Exception:
        pass

    if "\t" in candidate:
        parts = candidate.split("\t", 1)
        return parts[0].strip(), parts[1].strip()
    if "||" in candidate:
        parts = candidate.split("||", 1)
        return parts[0].strip(), parts[1].strip()
    return candidate.strip(), route


def _canonical_smiles(smiles):
    smiles, _ = _parse_candidate(smiles)
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True)


def _valid_smiles_from_text(text):
    smiles = []
    seen = set()
    for token in re.split(r"[\s,\t]+", text):
        token = token.strip().strip("\"'")
        if not token or token.lower() in {"smiles", "zinc_id", "id"}:
            continue
        can = _canonical_smiles(token)
        if can is not None and can not in seen:
            seen.add(can)
            smiles.append(can)
    return smiles


def _load_fallback_smiles():
    fallback_path = ROOT_DIR / "data" / "data_goal5.json"
    if not fallback_path.exists():
        return []
    with open(fallback_path, "r") as f:
        data = json.load(f)

    smiles = []
    seen = set()
    for values in data.values():
        if not isinstance(values, list):
            continue
        for value in values:
            can = _canonical_smiles(value)
            if can is not None and can not in seen:
                seen.add(can)
                smiles.append(can)
    return smiles


def generate_initial_population(config, seed):
    random.seed(seed)
    n_sample = 100
    zinc_path = Path(_cfg_get(config, "ai4s_agent.zinc_path", DEFAULT_ZINC_PATH))

    smiles = []
    if zinc_path.exists():
        with open(zinc_path, "r", errors="ignore") as f:
            smiles = _valid_smiles_from_text(f.read())

    if len(smiles) < n_sample:
        fallback = _load_fallback_smiles()
        known = set(smiles)
        smiles.extend([s for s in fallback if s not in known])

    if len(smiles) <= n_sample:
        print(f"Loaded {len(smiles)} valid initial molecules from ZINC/fallback data.")
        return smiles

    print(f"Randomly sampling {n_sample} molecules from {len(smiles)} valid ZINC/fallback molecules.")
    return random.sample(smiles, n_sample)


class RewardingSystem:
    def __init__(self, use_tqdm=False, chunk_size=20, config=None):
        self.config = config
        self.objs = _cfg_get(config, "goals", ["sa", "target_binding"])
        directions = _cfg_get(config, "optimization_direction", ["min", "min"])
        self.obj_directions = {obj: directions[i] for i, obj in enumerate(self.objs)}
        self.use_tqdm = use_tqdm
        self.chunk_size = chunk_size
        self.history_smiles = []
        self.main_history_smiles = []
        self.best_binding_score = None

        target_pdb = Path(_cfg_get(config, "ai4s_agent.target_pdb", DEFAULT_TARGET_PDB))
        self.protein_coords, self.protein_elements = _load_pdb_atoms(target_pdb)
        self.pocket_center = self.protein_coords.mean(axis=0) if len(self.protein_coords) else np.zeros(3)
        self.vina_exhaustiveness = int(_cfg_get(config, "ai4s_agent.vina_exhaustiveness", 4))
        self.vina_box_margin = float(_cfg_get(config, "ai4s_agent.vina_box_margin", 8.0))
        self.vina_box_center, self.vina_box_size = _make_vina_box(self.protein_coords, self.vina_box_margin)
        box_center = _cfg_get(config, "ai4s_agent.vina_box_center", None)
        box_size = _cfg_get(config, "ai4s_agent.vina_box_size", None)
        if box_center is not None:
            self.vina_box_center = [float(x) for x in box_center]
        if box_size is not None:
            self.vina_box_size = [float(x) for x in box_size]
        self._tmpdir = tempfile.TemporaryDirectory()
        self.receptor_pdbqt = self._prepare_receptor_pdbqt(target_pdb)
        self.starting_materials = None

        self.sa_oracle = Oracle(name="SA") if Oracle is not None else None

    def evaluate(self, items, mol_buffer=None, main_history=False):
        items, failed_num, repeated_num = self.sanitize(items, main_history)
        original_results = {}
        transformed_results = {}

        smiles = [item.value for item in items]
        for obj in self.objs:
            original_results[obj] = self.get_reward(obj, smiles)
            transformed_results[obj] = self.transform_objectives(obj, original_results[obj])

        if "target_binding" in original_results and len(original_results["target_binding"]) > 0:
            current_best = float(np.min(original_results["target_binding"]))
            if self.best_binding_score is None or current_best < self.best_binding_score:
                self.best_binding_score = current_best
            print(
                f"Best target_binding score in this evaluation: {current_best:.4f}; "
                f"best so far: {self.best_binding_score:.4f}"
            )

        for idx, item in enumerate(items):
            results = {"original_results": {}, "transformed_results": {}}
            for obj in self.objs:
                results["original_results"][obj] = float(original_results[obj][idx])
                results["transformed_results"][obj] = float(transformed_results[obj][idx])
            route = getattr(item, "route", "")
            competition_scores = self.score_competition_item(
                item.value,
                route=route,
                sa_value=results["original_results"].get("sa"),
                binding_affinity=results["original_results"].get("target_binding"),
            )
            results["constraint_results"] = competition_scores
            # Route quality is logged for inspection, but is not used as an
            # optimization objective at this stage.
            results["overall_score"] = competition_scores["molecule_score"]
            item.assign_results(results)

        return items, {"invalid_num": failed_num, "repeated_num": repeated_num}

    def get_reward(self, reward_name, smiles):
        if reward_name == "sa":
            return self._sa_scores(smiles)
        if reward_name == "target_binding":
            return np.array([self._vina_binding_affinity(s) for s in smiles], dtype=float)
        raise NotImplementedError(f"{reward_name} is not implemented for ai4s_agent.")

    def _sa_scores(self, smiles):
        if self.sa_oracle is not None:
            scores = []
            for i in range(0, len(smiles), self.chunk_size):
                scores.extend(self.sa_oracle(smiles[i:i + self.chunk_size]))
            return np.array(scores, dtype=float)
        return np.array([_sa_proxy(s) for s in smiles], dtype=float)

    def transform_objectives(self, obj, values):
        values = self.normalize_objectives(obj, values)
        return self.adjust_direction(obj, values)

    def normalize_objectives(self, obj, values):
        values = np.array(values, dtype=float)
        if obj == "sa":
            return np.clip((values - 1.0) / 9.0, 0.0, 1.0)
        if obj == "target_binding":
            return np.clip((values + 12.0) / 14.0, 0.0, 1.0)
        return values

    def adjust_direction(self, obj, values):
        if self.obj_directions[obj] == "max":
            return 1.0 - values
        if self.obj_directions[obj] == "min":
            return values
        raise NotImplementedError(
            f'{obj} is not defined for optimization direction. Please define it in "optimization_direction".'
        )

    def sanitize(self, tmp_offspring, main_history=False):
        offspring = []
        failed_num = 0
        repeated_num = 0
        history_smiles = self.main_history_smiles if main_history else self.history_smiles

        for child in tmp_offspring:
            smiles, route = _parse_candidate(child.value)
            can = _canonical_smiles(smiles)
            if can is None:
                failed_num += 1
                continue
            child.value = can
            child.route = route
            if child.value in history_smiles:
                repeated_num += 1
                continue
            history_smiles.append(child.value)
            offspring.append(child)
        return offspring, failed_num, repeated_num

    def _prepare_receptor_pdbqt(self, target_pdb):
        if ob is None:
            raise ImportError("OpenBabel Python package is required to prepare receptor PDBQT for Vina.")

        raw_path = Path(self._tmpdir.name) / "receptor_raw.pdbqt"
        receptor_path = Path(self._tmpdir.name) / "receptor.pdbqt"
        conversion = ob.OBConversion()
        conversion.SetInAndOutFormats("pdb", "pdbqt")
        receptor = ob.OBMol()
        if not conversion.ReadFile(receptor, str(target_pdb)):
            raise ValueError(f"Failed to read target PDB: {target_pdb}")
        receptor.AddHydrogens()
        conversion.WriteFile(receptor, str(raw_path))

        # OpenBabel writes protein PDBQT like a flexible ligand. Vina expects rigid
        # receptor PDBQT, so keep only atom records and discard ROOT/BRANCH tags.
        atom_lines = [
            line for line in raw_path.read_text().splitlines()
            if line.startswith(("ATOM", "HETATM", "TER"))
        ]
        receptor_path.write_text("\n".join(atom_lines) + "\n")
        return receptor_path

    def _prepare_ligand_pdbqt(self, smiles):
        if ob is None:
            raise ImportError("OpenBabel Python package is required to prepare ligand PDBQT for Vina.")

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"Invalid SMILES for Vina ligand preparation: {smiles}")
        mol = Chem.AddHs(mol)
        params = AllChem.ETKDGv3()
        params.randomSeed = int(hashlib.sha1(smiles.encode("utf-8")).hexdigest()[:8], 16) % (2**31 - 1)
        if AllChem.EmbedMolecule(mol, params) != 0:
            raise ValueError(f"RDKit failed to embed ligand: {smiles}")
        try:
            AllChem.UFFOptimizeMolecule(mol, maxIters=200)
        except Exception:
            pass

        ligand_base = hashlib.sha1(smiles.encode("utf-8")).hexdigest()
        ligand_mol_path = Path(self._tmpdir.name) / f"{ligand_base}.mol"
        ligand_pdbqt_path = Path(self._tmpdir.name) / f"{ligand_base}.pdbqt"
        Chem.MolToMolFile(mol, str(ligand_mol_path))

        conversion = ob.OBConversion()
        conversion.SetInAndOutFormats("mol", "pdbqt")
        ligand = ob.OBMol()
        if not conversion.ReadFile(ligand, str(ligand_mol_path)):
            raise ValueError(f"OpenBabel failed to read ligand MOL for: {smiles}")
        ligand.AddHydrogens()
        conversion.WriteFile(ligand, str(ligand_pdbqt_path))
        return ligand_pdbqt_path

    def _vina_binding_affinity(self, smiles):
        if Vina is None:
            raise ImportError("vina Python package is required for AutoDock Vina binding score.")
        if self.receptor_pdbqt is None or len(self.protein_coords) == 0:
            return 0.0

        try:
            ligand_pdbqt = self._prepare_ligand_pdbqt(smiles)
            vina = Vina(sf_name="vina", verbosity=0)
            vina.set_receptor(str(self.receptor_pdbqt))
            vina.set_ligand_from_file(str(ligand_pdbqt))
            vina.compute_vina_maps(center=self.vina_box_center, box_size=self.vina_box_size)
            vina.dock(exhaustiveness=self.vina_exhaustiveness, n_poses=1)
            return float(vina.energies(n_poses=1)[0][0])
        except Exception as exc:
            print(f"[Vina Error] {smiles}: {exc}")
            return 0.0

    def score_competition_item(self, smiles, route="", sa_value=None, binding_affinity=None):
        mol = Chem.MolFromSmiles(smiles)
        validity_score = float(_is_reasonable_molecule(mol))
        affinity = float(binding_affinity if binding_affinity is not None else 0.0)
        if validity_score == 0.0:
            molecule_score = 0.0
            binding_score = 0.0
            sa_component = 0.0
        else:
            sa_raw = float(sa_value if sa_value is not None else self._sa_scores([smiles])[0])
            affinity = float(binding_affinity if binding_affinity is not None else self._vina_binding_affinity(smiles))
            binding_score = _normalize_vina_affinity(affinity)
            sa_component = _normalize_sa_score(sa_raw)
            molecule_score = 0.8 * binding_score + 0.1 * validity_score + 0.1 * sa_component

        route_scores = self.score_route(smiles, route)
        competition_score = 0.7 * molecule_score + 0.3 * route_scores["route_score"]
        return {
            "binding_affinity": float(affinity),
            "binding_score": float(binding_score),
            "validity_score": float(validity_score),
            "sa_score": float(sa_component),
            "molecule_score": float(molecule_score),
            **route_scores,
            "competition_score": float(competition_score),
        }

    def score_route(self, target_smiles, route):
        if not route:
            return _empty_route_scores()

        target_can = _canonical_smiles(target_smiles)
        steps = [step.strip() for step in route.split(",") if step.strip()]
        if not steps or target_can is None:
            return _empty_route_scores()

        produced = []
        all_valid_flags = []
        balance_flags = []
        starting_material_scores = []
        has_convergence = False

        for step in steps:
            if ">>" not in step:
                return _empty_route_scores()
            reactant_text, product_text = step.split(">>", 1)
            reactants = [r.strip() for r in reactant_text.split(".") if r.strip()]
            product = product_text.strip()
            reactant_cans = [_canonical_smiles(r) for r in reactants]
            product_can = _canonical_smiles(product)
            all_step_mols = reactant_cans + [product_can]
            all_valid_flags.extend([mol is not None for mol in all_step_mols])
            if product_can is None or any(r is None for r in reactant_cans):
                return _empty_route_scores()

            intermediate_reactants = [r for r in reactant_cans if r in produced]
            if len(intermediate_reactants) >= 2:
                has_convergence = True
            for reactant_can in reactant_cans:
                if reactant_can not in produced:
                    starting_material_scores.append(self._starting_material_score(reactant_can))
            balance_flags.append(_step_is_atom_balanced(reactant_cans, product_can))
            produced.append(product_can)

        final_matches = produced[-1] == target_can
        route_validity_score = float(sum(all_valid_flags) / len(all_valid_flags)) if all_valid_flags else 0.0
        starting_material_availability_score = (
            float(np.mean(starting_material_scores)) if starting_material_scores else 0.0
        )
        step_penalty_score = max(0.0, 1.0 - 0.15 * (len(steps) - 1))
        convergence_score = float(has_convergence)
        balance_score = float(all(balance_flags))

        if not final_matches or balance_score == 0.0:
            route_score = 0.0
        else:
            route_score = (
                0.55 * route_validity_score
                + 0.30 * starting_material_availability_score
                + 0.05 * step_penalty_score
                + 0.05 * convergence_score
                + 0.05 * balance_score
            )

        return {
            "route_score": float(route_score),
            "route_validity_score": float(route_validity_score),
            "starting_material_availability_score": float(starting_material_availability_score),
            "step_penalty_score": float(step_penalty_score),
            "convergence_score": float(convergence_score),
            "balance_score": float(balance_score),
            "route_final_product_match": float(final_matches),
            "route_num_steps": float(len(steps)),
        }

    def _starting_material_score(self, smiles):
        if self.starting_materials is None:
            zinc_path = Path(_cfg_get(self.config, "ai4s_agent.zinc_path", DEFAULT_ZINC_PATH))
            self.starting_materials = set()
            if zinc_path.exists():
                with open(zinc_path, "r", errors="ignore") as f:
                    self.starting_materials = set(_valid_smiles_from_text(f.read()))
        if smiles in self.starting_materials:
            return 1.0
        return _normalize_sa_score(float(self._sa_scores([smiles])[0]))

    def __del__(self):
        tmpdir = getattr(self, "_tmpdir", None)
        if tmpdir is not None:
            tmpdir.cleanup()


def _load_pdb_atoms(path):
    coords = []
    elements = []
    with open(path, "r") as f:
        for line in f:
            if not line.startswith(("ATOM", "HETATM")):
                continue
            try:
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
            except ValueError:
                continue
            element = line[76:78].strip()
            if not element:
                element = re.sub(r"[^A-Za-z]", "", line[12:16].strip())[:1]
            if len(element) > 1 and not element[1].islower():
                element = element[0]
            coords.append([x, y, z])
            elements.append(element.capitalize())

    return np.array(coords, dtype=float), elements


def _make_vina_box(coords, margin):
    if len(coords) == 0:
        return [0.0, 0.0, 0.0], [20.0, 20.0, 20.0]
    center = coords.mean(axis=0)
    box_size = coords.max(axis=0) - coords.min(axis=0) + margin
    box_size = np.maximum(box_size, np.array([20.0, 20.0, 20.0]))
    return center.tolist(), box_size.tolist()


def _normalize_vina_affinity(affinity):
    # Vina reports binding affinity in kcal/mol; lower/more negative is better.
    # This maps 0 kcal/mol to 0 and -12 kcal/mol or better to 1.
    return float(np.clip(-affinity / 12.0, 0.0, 1.0))


def _normalize_sa_score(sa_value):
    # Competition rule: SAScore > 4 gets 0; below 4, lower SAScore is better.
    return float(np.clip((4.0 - sa_value) / 3.0, 0.0, 1.0))


def _is_reasonable_molecule(mol):
    if mol is None:
        return False
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        return False
    if len(Chem.GetMolFrags(mol)) != 1:
        return False
    if mol.GetNumHeavyAtoms() < 3 or mol.GetNumHeavyAtoms() > 80:
        return False
    if any(atom.GetNumRadicalElectrons() for atom in mol.GetAtoms()):
        return False
    if abs(sum(atom.GetFormalCharge() for atom in mol.GetAtoms())) > 2:
        return False
    return True


def _atom_counter(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return Counter()
    formula = rdMolDescriptors.CalcMolFormula(mol)
    counts = Counter()
    for element, count in re.findall(r"([A-Z][a-z]?)(\d*)", formula):
        if element == "H":
            continue
        counts[element] += int(count) if count else 1
    return counts


def _step_is_atom_balanced(reactants, product):
    reactant_counts = Counter()
    for reactant in reactants:
        reactant_counts.update(_atom_counter(reactant))
    product_counts = _atom_counter(product)
    return all(reactant_counts[element] >= count for element, count in product_counts.items())


def _empty_route_scores():
    return {
        "route_score": 0.0,
        "route_validity_score": 0.0,
        "starting_material_availability_score": 0.0,
        "step_penalty_score": 0.0,
        "convergence_score": 0.0,
        "balance_score": 0.0,
        "route_final_product_match": 0.0,
        "route_num_steps": 0.0,
    }


def _sa_proxy(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return 10.0
    heavy_atoms = mol.GetNumHeavyAtoms()
    ring_count = rdMolDescriptors.CalcNumRings(mol)
    chiral_centers = len(Chem.FindMolChiralCenters(mol, includeUnassigned=True))
    complexity = 0.002 * Descriptors.BertzCT(mol) + 0.08 * heavy_atoms + 0.35 * ring_count + 0.25 * chiral_centers
    return float(np.clip(1.0 + complexity, 1.0, 10.0))


def _binding_descriptor_penalty(mol):
    heavy_atoms = mol.GetNumHeavyAtoms()
    logp = Crippen.MolLogP(mol)
    rotors = Lipinski.NumRotatableBonds(mol)
    hba = Lipinski.NumHAcceptors(mol)
    hbd = Lipinski.NumHDonors(mol)
    drug_like_bonus = min(heavy_atoms, 35) / 35 + min(hba + hbd, 10) / 10
    penalty = max(0.0, abs(logp - 2.5) - 2.5) + 0.08 * rotors
    return float(np.clip(-2.0 * drug_like_bonus + penalty, -6.0, 2.0))
