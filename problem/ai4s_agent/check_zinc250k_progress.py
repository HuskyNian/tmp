import argparse
import csv
import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[2]
THIS_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from problem.ai4s_agent.screen_zinc250k import DATASET_PATH, load_smiles


DEFAULT_SCORES_DIR = THIS_DIR / "zinc250k_shard_scores"


def count_csv_rows(path):
    if not path.exists():
        return 0
    try:
        with open(path, "r", encoding="utf-8", errors="ignore", newline="") as f:
            reader = csv.reader(f)
            rows = sum(1 for _ in reader)
        return max(0, rows - 1)
    except Exception as exc:
        print(f"Warning: failed to read {path}: {exc}", file=sys.stderr)
        return 0


def build_targets(dataset, num_shards):
    smiles = load_smiles(dataset)
    return [len(smiles[i::num_shards]) for i in range(num_shards)]


def print_progress(args):
    targets = build_targets(args.dataset, args.num_shards)
    total_target = sum(targets)
    total_done = 0

    print(f"dataset: {args.dataset}")
    print(f"scores_dir: {args.scores_dir}")
    print(f"num_shards: {args.num_shards}")
    print("")
    print("shard,done,target,percent,file")

    for shard_idx, target in enumerate(targets):
        shard_padded = f"{shard_idx:02d}"
        path = args.scores_dir / f"zinc250k_scores_shard{shard_padded}_of{args.num_shards}.csv"
        done = count_csv_rows(path)
        total_done += done
        percent = 100.0 * done / target if target else 100.0
        print(f"{shard_idx},{done},{target},{percent:.2f},{path}")

    total_percent = 100.0 * total_done / total_target if total_target else 100.0
    remaining = max(0, total_target - total_done)
    print("")
    print(f"TOTAL done={total_done} target={total_target} remaining={remaining} percent={total_percent:.2f}%")


def parse_args():
    parser = argparse.ArgumentParser(description="Print ZINC250K shard scoring progress.")
    parser.add_argument("--dataset", type=Path, default=DATASET_PATH)
    parser.add_argument("--scores-dir", type=Path, default=DEFAULT_SCORES_DIR)
    parser.add_argument("--num-shards", type=int, default=40)
    return parser.parse_args()


if __name__ == "__main__":
    print_progress(parse_args())
