import argparse
import csv
import heapq
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from urllib.request import urlretrieve

try:
    from tqdm import tqdm
except Exception:
    tqdm = None


ROOT_DIR = Path(__file__).resolve().parents[2]
THIS_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from problem.ai4s_agent.evaluator import RewardingSystem, _canonical_smiles


ZINC250K_URLS = [
    "https://raw.githubusercontent.com/mkusner/grammarVAE/master/data/250k_rndm_zinc_drugs_clean_3.csv",
    "https://raw.githubusercontent.com/aspuru-guzik-group/chemical_vae/master/models/zinc_properties/250k_rndm_zinc_drugs_clean_3.csv",
]

DATASET_PATH = THIS_DIR / "zinc250k.csv"
SCORES_PATH = THIS_DIR / "zinc250k_scores.csv"
TOP_BINDING_PATH = THIS_DIR / "zinc250k_top200_binding.csv"
TOP_MOLECULE_PATH = THIS_DIR / "zinc250k_top200_molecule_score.csv"

FIELDNAMES = [
    "smiles",
    "sa_raw",
    "vina_affinity",
    "binding_score",
    "validity_score",
    "sa_score",
    "molecule_score",
]

_WORKER_SCORER = None


def build_config(exhaustiveness, box_margin, box_center=None, box_size=None):
    cfg = {
        "goals": ["sa", "target_binding"],
        "optimization_direction": ["min", "min"],
        "ai4s_agent": {
            "target_pdb": str(THIS_DIR / "target.pdb"),
            "zinc_path": str(ROOT_DIR / "data" / "zinc.tab"),
            "vina_exhaustiveness": exhaustiveness,
            "vina_box_margin": box_margin,
        },
        "optimization": {"pop_size": 100, "eval_budget": 5000},
    }
    if box_center is not None:
        cfg["ai4s_agent"]["vina_box_center"] = box_center
    if box_size is not None:
        cfg["ai4s_agent"]["vina_box_size"] = box_size
    return cfg


def download_zinc250k(dataset_path=DATASET_PATH):
    if dataset_path.exists() and dataset_path.stat().st_size > 0:
        print(f"Dataset already exists: {dataset_path}")
        return dataset_path

    last_error = None
    for url in ZINC250K_URLS:
        try:
            print(f"Downloading ZINC250K from {url}")
            urlretrieve(url, dataset_path)
            print(f"Saved dataset to {dataset_path}")
            return dataset_path
        except Exception as exc:
            last_error = exc
            print(f"Download failed from {url}: {exc}")
    raise RuntimeError(f"Failed to download ZINC250K. Last error: {last_error}")


def load_smiles(dataset_path):
    smiles = []
    seen = set()
    with open(dataset_path, "r", encoding="utf-8", errors="ignore", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames:
            smiles_col = _find_smiles_column(reader.fieldnames)
            if smiles_col is not None:
                for row in reader:
                    can = _canonical_smiles(row.get(smiles_col, ""))
                    if can is not None and can not in seen:
                        seen.add(can)
                        smiles.append(can)
                return smiles

    with open(dataset_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            token = line.strip().split(",")[0]
            can = _canonical_smiles(token)
            if can is not None and can not in seen:
                seen.add(can)
                smiles.append(can)
    return smiles


def _find_smiles_column(fieldnames):
    lowered = {name.lower().strip(): name for name in fieldnames}
    for candidate in ("smiles", "smile", "canonical_smiles"):
        if candidate in lowered:
            return lowered[candidate]
    return fieldnames[0] if fieldnames else None


def init_worker(config):
    global _WORKER_SCORER
    _WORKER_SCORER = RewardingSystem(config=config)


def score_one(smiles):
    global _WORKER_SCORER
    if _WORKER_SCORER is None:
        raise RuntimeError("Worker scorer is not initialized.")

    can = _canonical_smiles(smiles)
    if can is None:
        return None

    sa_raw = float(_WORKER_SCORER._sa_scores([can])[0])
    vina_affinity = float(_WORKER_SCORER._vina_binding_affinity(can))
    details = _WORKER_SCORER.score_competition_item(
        can,
        route="",
        sa_value=sa_raw,
        binding_affinity=vina_affinity,
    )
    return {
        "smiles": can,
        "sa_raw": sa_raw,
        "vina_affinity": vina_affinity,
        "binding_score": details["binding_score"],
        "validity_score": details["validity_score"],
        "sa_score": details["sa_score"],
        "molecule_score": details["molecule_score"],
    }


class TopK:
    def __init__(self, key, k):
        self.key = key
        self.k = k
        self.heap = []
        self.count = 0

    def push(self, record):
        score = float(record[self.key])
        entry = (score, self.count, record)
        self.count += 1
        if len(self.heap) < self.k:
            heapq.heappush(self.heap, entry)
        elif score > self.heap[0][0]:
            heapq.heapreplace(self.heap, entry)

    def rows(self):
        return [
            record for _, _, record in sorted(self.heap, key=lambda x: x[0], reverse=True)
        ]


def read_existing_scores(scores_path, top_binding, top_molecule):
    done = set()
    if not scores_path.exists():
        return done
    with open(scores_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            done.add(row["smiles"])
            record = _coerce_record(row)
            top_binding.push(record)
            top_molecule.push(record)
    print(f"Resuming from {scores_path}, loaded {len(done)} scored molecules.")
    return done


def _coerce_record(row):
    record = {"smiles": row["smiles"]}
    for name in FIELDNAMES[1:]:
        record[name] = float(row[name])
    return record


def write_top(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["rank"] + FIELDNAMES)
        writer.writeheader()
        for rank, row in enumerate(rows, start=1):
            writer.writerow({"rank": rank, **row})


def append_score(scores_path, writer, record):
    if record is None:
        return
    writer.writerow(record)


def progress_iter(iterable, total, desc):
    if tqdm is None:
        return iterable
    return tqdm(iterable, total=total, desc=desc, dynamic_ncols=True)


def screen(args):
    dataset_path = download_zinc250k(args.dataset)
    if args.download_only:
        return

    all_smiles = load_smiles(dataset_path)
    if args.limit is not None:
        all_smiles = all_smiles[:args.limit]
    total_before_shard = len(all_smiles)
    if args.num_shards is not None:
        if args.shard_index is None:
            raise ValueError("--shard-index is required when --num-shards is set.")
        if args.shard_index < 0 or args.shard_index >= args.num_shards:
            raise ValueError("--shard-index must be in [0, num_shards).")
        all_smiles = all_smiles[args.shard_index::args.num_shards]
        print(
            f"Using shard {args.shard_index}/{args.num_shards}: "
            f"{len(all_smiles)} of {total_before_shard} molecules."
        )
    print(f"Loaded {len(all_smiles)} unique valid molecules to score.")

    config = build_config(
        exhaustiveness=args.exhaustiveness,
        box_margin=args.box_margin,
        box_center=args.box_center,
        box_size=args.box_size,
    )
    top_binding = TopK("binding_score", args.top_k)
    top_molecule = TopK("molecule_score", args.top_k)
    done = read_existing_scores(args.scores, top_binding, top_molecule) if args.resume else set()
    pending = [smiles for smiles in all_smiles if smiles not in done]
    print(f"Pending molecules: {len(pending)}")

    scores_exists = args.scores.exists() and args.resume
    with open(args.scores, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if not scores_exists:
            writer.writeheader()

        start = time.time()
        scored = len(done)
        if args.workers == 1:
            init_worker(config)
            iterator = progress_iter(pending, total=len(pending), desc="Scoring molecules")
            for smiles in iterator:
                record = score_one(smiles)
                if record is not None:
                    append_score(args.scores, writer, record)
                    if args.write_top:
                        top_binding.push(record)
                        top_molecule.push(record)
                    scored += 1
                if scored % args.flush_every == 0:
                    flush_outputs(f, top_binding, top_molecule, args)
                    print_progress(scored, len(all_smiles), start)
        else:
            with ProcessPoolExecutor(
                max_workers=args.workers,
                initializer=init_worker,
                initargs=(config,),
            ) as executor:
                futures = [executor.submit(score_one, smiles) for smiles in pending]
                iterator = progress_iter(as_completed(futures), total=len(futures), desc="Scoring molecules")
                for future in iterator:
                    record = future.result()
                    if record is not None:
                        append_score(args.scores, writer, record)
                        if args.write_top:
                            top_binding.push(record)
                            top_molecule.push(record)
                        scored += 1
                    if scored % args.flush_every == 0:
                        flush_outputs(f, top_binding, top_molecule, args)
                        print_progress(scored, len(all_smiles), start)

        flush_outputs(f, top_binding, top_molecule, args)
        print_progress(scored, len(all_smiles), start)


def flush_outputs(score_file, top_binding, top_molecule, args):
    score_file.flush()
    if not args.write_top:
        return
    write_top(args.top_binding, top_binding.rows())
    write_top(args.top_molecule, top_molecule.rows())


def print_progress(scored, total, start):
    elapsed = max(time.time() - start, 1e-6)
    rate = scored / elapsed
    print(f"Scored {scored}/{total} molecules | {rate:.3f} mol/s")


def parse_vector(value):
    if value is None:
        return None
    parts = [part.strip() for part in value.split(",")]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("Expected three comma-separated values, e.g. 18.28,2.32,21.43")
    return [float(part) for part in parts]


def parse_args():
    parser = argparse.ArgumentParser(description="Screen ZINC250K with AI4S Vina molecule score.")
    parser.add_argument("--dataset", type=Path, default=DATASET_PATH)
    parser.add_argument("--scores", type=Path, default=SCORES_PATH)
    parser.add_argument("--top-binding", type=Path, default=TOP_BINDING_PATH)
    parser.add_argument("--top-molecule", type=Path, default=TOP_MOLECULE_PATH)
    parser.add_argument("--top-k", type=int, default=200)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int, default=None, help="Score only the first N molecules for testing.")
    parser.add_argument("--num-shards", type=int, default=None, help="Split the dataset into this many shards.")
    parser.add_argument("--shard-index", type=int, default=None, help="Evaluate only this 0-based shard index.")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--write-top", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--flush-every", type=int, default=20)
    parser.add_argument("--exhaustiveness", type=int, default=1)
    parser.add_argument("--box-margin", type=float, default=8.0)
    parser.add_argument("--box-center", type=parse_vector, default=None)
    parser.add_argument("--box-size", type=parse_vector, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    screen(parse_args())
