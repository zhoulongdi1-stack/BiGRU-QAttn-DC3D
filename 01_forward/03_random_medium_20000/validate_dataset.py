from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np


VALID_FAMILIES = ("sphere", "layered", "block", "plate", "bar", "checkerboard")
REQUIRED_FILES = (
    "dpred_con.npy",
    "resistivity_active.npy",
    "conductivity_active.npy",
    "log_resistivity_active.npy",
    "meta.json",
)


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(path)
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from exc
    return rows


def resolve_model_dir(dataset_root: Path, entry: dict) -> Path:
    raw_path = Path(entry["path"])
    if raw_path.is_absolute():
        return raw_path
    candidate = dataset_root / raw_path
    if candidate.exists():
        return candidate
    parts = raw_path.parts
    if "models_by_family" in parts:
        idx = parts.index("models_by_family")
        candidate = dataset_root.joinpath(*parts[idx:])
        if candidate.exists():
            return candidate
    return candidate


def check_center_xy(meta: dict, xy_limit: float, tolerance: float = 1.0e-6) -> None:
    family = meta.get("model_family")
    if family == "layered":
        return
    for anomaly in meta.get("anomalies", []):
        center_xyz = anomaly.get("center_xyz")
        if center_xyz is None:
            raise RuntimeError(f"{meta.get('model_id')}: anomaly missing center_xyz")
        center_x, center_y = (float(center_xyz[0]), float(center_xyz[1]))
        if abs(center_x) > xy_limit + tolerance or abs(center_y) > xy_limit + tolerance:
            raise RuntimeError(
                f"{meta.get('model_id')}: {family} anomaly center ({center_x}, {center_y}) "
                f"is outside +/-{xy_limit} m"
            )


def validate_arrays(model_dir: Path, entry: dict) -> None:
    dpred = np.load(model_dir / entry.get("dpred_con", "dpred_con.npy"))
    if not np.all(np.isfinite(dpred)):
        raise RuntimeError(f"{entry['model_id']}: non-finite dpred_con.npy")
    if float(np.max(np.abs(dpred.astype(np.float64)))) <= 0.0:
        raise RuntimeError(f"{entry['model_id']}: dpred_con.npy is all zero")


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate a multitype DC forward dataset.")
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--expected-total", type=int, default=None)
    parser.add_argument("--expected-family-counts", default=None)
    parser.add_argument("--check-arrays", action="store_true")
    parser.add_argument("--xy-center-limit", type=float, default=1100.0)
    args = parser.parse_args()

    dataset_root = args.dataset_root.resolve()
    global_manifest_path = dataset_root / "manifest.jsonl"
    entries = read_jsonl(global_manifest_path)

    if args.expected_total is not None and len(entries) != args.expected_total:
        raise RuntimeError(f"expected {args.expected_total} entries, got {len(entries)}")

    expected_counts = None
    if args.expected_family_counts:
        expected_counts = {}
        for item in args.expected_family_counts.split(","):
            family, value = item.split("=", 1)
            expected_counts[family.strip()] = int(value)

    counts = Counter()
    seen_model_ids: set[str] = set()
    seen_paths: set[str] = set()
    for entry in entries:
        model_id = entry.get("model_id")
        family = entry.get("model_family")
        if family not in VALID_FAMILIES:
            raise RuntimeError(f"{model_id}: invalid model_family {family}")
        if model_id in seen_model_ids:
            raise RuntimeError(f"duplicate model_id in global manifest: {model_id}")
        seen_model_ids.add(model_id)

        entry_path = entry.get("path")
        if entry_path in seen_paths:
            raise RuntimeError(f"duplicate path in global manifest: {entry_path}")
        seen_paths.add(entry_path)

        model_dir = resolve_model_dir(dataset_root, entry)
        if not model_dir.exists():
            raise FileNotFoundError(f"{model_id}: missing model dir {model_dir}")
        for file_name in REQUIRED_FILES:
            if not (model_dir / file_name).exists():
                raise FileNotFoundError(f"{model_id}: missing {file_name} in {model_dir}")

        meta = json.loads((model_dir / "meta.json").read_text(encoding="utf-8"))
        if meta.get("model_id") != model_id:
            raise RuntimeError(f"{model_id}: meta model_id mismatch")
        if meta.get("model_family") != family:
            raise RuntimeError(f"{model_id}: meta model_family mismatch")
        check_center_xy(meta, args.xy_center_limit)
        if args.check_arrays:
            validate_arrays(model_dir, entry)
        counts[family] += 1

    manifests_root = dataset_root / "manifests_by_family"
    family_manifest_counts = {}
    for family in VALID_FAMILIES:
        family_manifest = manifests_root / f"{family}.jsonl"
        family_entries = read_jsonl(family_manifest)
        for entry in family_entries:
            if entry.get("model_family") != family:
                raise RuntimeError(f"{family_manifest}: contains {entry.get('model_family')}")
        family_manifest_counts[family] = len(family_entries)
        if family_manifest_counts[family] != counts[family]:
            raise RuntimeError(
                f"{family}: global count {counts[family]} != family manifest count {family_manifest_counts[family]}"
            )

    if expected_counts is not None:
        for family, expected_count in expected_counts.items():
            if counts[family] != expected_count:
                raise RuntimeError(f"{family}: expected {expected_count}, got {counts[family]}")

    print(json.dumps({
        "dataset_root": str(dataset_root),
        "total": len(entries),
        "counts": dict(sorted(counts.items())),
        "family_manifest_counts": dict(sorted(family_manifest_counts.items())),
        "check_arrays": bool(args.check_arrays),
        "status": "ok",
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
