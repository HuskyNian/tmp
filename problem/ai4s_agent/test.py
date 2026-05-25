import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from algorithm.base import Item
from problem.ai4s_agent.evaluator import RewardingSystem


DEFAULT_SMILES = "CC(=O)Nc1ccc(O)cc1"


def build_test_config():
    return {
        "goals": ["sa", "target_binding"],
        "optimization_direction": ["min", "min"],
        "ai4s_agent": {
            "target_pdb": str(ROOT_DIR / "problem" / "ai4s_agent" / "target.pdb"),
            "zinc_path": str(ROOT_DIR / "data" / "zinc.tab"),
            "vina_exhaustiveness": 1,
            "vina_box_margin": 8.0,
        },
        "optimization": {
            "pop_size": 100,
            "eval_budget": 5000,
        },
    }


def score_smiles(smiles, route=""):
    config = build_test_config()
    reward_system = RewardingSystem(config=config)
    item = Item(smiles, config["goals"])
    item.route = route
    evaluated_items, log_dict = reward_system.evaluate([item], main_history=True)
    if not evaluated_items:
        raise ValueError(f"Invalid or repeated SMILES: {smiles}")

    evaluated = evaluated_items[0]
    return {
        "canonical_smiles": evaluated.value,
        "original_results": evaluated.property,
        "transformed_results": dict(zip(config["goals"], evaluated.scores)),
        "constraint_results": evaluated.constraints,
        "overall_score": evaluated.total,
        "log": log_dict,
    }


if __name__ == "__main__":
    smiles = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_SMILES
    route = sys.argv[2] if len(sys.argv) > 2 else ""
    result = score_smiles(smiles, route=route)
    details = result["original_results"]
    competition = result["transformed_results"]
    constraints = result.get("constraint_results", {})

    print(f"SMILES: {smiles}")
    print(f"Canonical SMILES: {result['canonical_smiles']}")
    print(f"SAScore raw: {details['sa']:.4f}")
    print(f"Vina affinity raw: {details['target_binding']:.4f} kcal/mol")
    print(f"Optimization transformed scores: {competition}")
    print(f"Competition details: {result['constraint_results']}")
    print(f"Overall score: {result['overall_score']:.4f}")
    print(f"Log: {result['log']}")