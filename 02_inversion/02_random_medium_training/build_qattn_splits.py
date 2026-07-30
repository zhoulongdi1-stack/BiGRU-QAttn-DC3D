import argparse
import json
import random
from collections import Counter
from pathlib import Path


EXPERIMENTS = {
    "all_20000": ["sphere", "layered", "block", "plate", "bar", "checkerboard"],
    "sphere_only": ["sphere"],
    "sphere_plate_bar_layered": ["sphere", "plate", "bar", "layered"],
}


def default_dataset_root() -> Path:
    workspace = Path(__file__).resolve().parents[2]
    return workspace / "data" / "random20000"


def load_manifest(dataset_root: Path) -> list[dict]:
    manifest_path = dataset_root / "manifest.jsonl"
    rows = []
    with manifest_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            model_id = row.get("model_id")
            family = row.get("model_family")
            rel_path = row.get("path")
            if not model_id or not family or not rel_path:
                raise ValueError(f"Bad manifest row {line_no}: missing model_id/model_family/path")
            model_dir = dataset_root / rel_path
            if not model_dir.exists():
                raise FileNotFoundError(f"Manifest path missing for {model_id}: {model_dir}")
            rows.append(
                {
                    "model_id": str(model_id),
                    "model_family": str(family),
                    "path": str(rel_path).replace("\\", "/"),
                }
            )
    ids = [r["model_id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise RuntimeError("model_id is not globally unique; split-by-name would be unsafe")
    return rows


def split_rows(rows: list[dict], families: list[str], seed: int, train_frac: float, val_frac: float):
    selected = [r for r in rows if r["model_family"] in set(families)]
    rng = random.Random(seed)
    rng.shuffle(selected)
    n_total = len(selected)
    n_train = int(n_total * train_frac)
    n_val = int(n_total * val_frac)
    train = selected[:n_train]
    val = selected[n_train : n_train + n_val]
    test = selected[n_train + n_val :]
    return selected, train, val, test


def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Build QAttn training splits for the 20000 multitype dataset.")
    parser.add_argument("--dataset-root", default=str(default_dataset_root()))
    parser.add_argument("--output-dir", default=str(Path(__file__).resolve().parents[1] / "splits"))
    parser.add_argument("--seed", type=int, default=20260606)
    parser.add_argument("--train-frac", type=float, default=0.85)
    parser.add_argument("--val-frac", type=float, default=0.10)
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root).resolve()
    output_dir = Path(args.output_dir).resolve()
    rows = load_manifest(dataset_root)
    global_counts = Counter(r["model_family"] for r in rows)

    summary = {
        "dataset_root": str(dataset_root),
        "seed": int(args.seed),
        "train_frac": float(args.train_frac),
        "val_frac": float(args.val_frac),
        "global_counts_by_family": dict(sorted(global_counts.items())),
        "experiments": {},
    }

    for offset, (name, families) in enumerate(EXPERIMENTS.items(), start=1):
        selected, train, val, test = split_rows(
            rows,
            families=families,
            seed=int(args.seed) + offset * 1009,
            train_frac=float(args.train_frac),
            val_frac=float(args.val_frac),
        )
        split = {
            "seed": int(args.seed) + offset * 1009,
            "train_frac": float(args.train_frac),
            "val_frac": float(args.val_frac),
            "data_root": str(dataset_root),
            "families": list(families),
            "n_total": int(len(selected)),
            "counts_by_family": dict(sorted(Counter(r["model_family"] for r in selected).items())),
            "train": [r["model_id"] for r in train],
            "val": [r["model_id"] for r in val],
            "test": [r["model_id"] for r in test],
        }
        write_json(output_dir / f"{name}_split.json", split)
        write_jsonl(output_dir / f"{name}_index.jsonl", selected)
        summary["experiments"][name] = {
            "families": list(families),
            "n_total": int(len(selected)),
            "n_train": int(len(train)),
            "n_val": int(len(val)),
            "n_test": int(len(test)),
            "counts_by_family": split["counts_by_family"],
            "split_json": f"{name}_split.json",
            "index_jsonl": f"{name}_index.jsonl",
        }

    write_json(output_dir / "split_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
