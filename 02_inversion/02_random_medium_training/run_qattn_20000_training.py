import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


EXPERIMENTS = (
    "all_20000",
    "sphere_only",
    "sphere_plate_bar_layered",
)


def project_root() -> Path:
    return Path(__file__).resolve().parent


def default_dataset_root() -> Path:
    repository = Path(__file__).resolve().parent.parent
    return repository / "data" / "generated" / "random_medium_20000"


def ensure_splits(dataset_root: Path):
    split_summary = project_root() / "splits" / "split_summary.json"
    if split_summary.exists():
        summary = json.loads(split_summary.read_text(encoding="utf-8"))
        if Path(summary.get("dataset_root", "")).resolve() == dataset_root.resolve():
            return
        raise RuntimeError(f"Existing splits belong to another dataset: {split_summary}")
    cmd = [
        sys.executable,
        str(project_root() / "build_qattn_splits.py"),
        "--dataset-root",
        str(dataset_root),
    ]
    subprocess.run(cmd, cwd=str(project_root()), check=True)


def run_one_experiment(name: str, args):
    root = project_root()
    workspace = root.parent
    os.chdir(workspace)
    dataset_root = Path(args.dataset_root).resolve()
    split_path = root / "splits" / f"{name}_split.json"
    if not split_path.exists():
        raise FileNotFoundError(f"Missing split file: {split_path}")

    run_name = f"{args.run_prefix}{name}"
    work_dir = workspace / "outputs" / "random_medium_qattn" / "runs" / run_name
    log_dir = workspace / "outputs" / "random_medium_qattn" / "logs"
    work_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    split_target = work_dir / "split.json"
    if not split_target.exists():
        shutil.copy2(split_path, split_target)
    out_log = log_dir / f"{run_name}.log"
    err_log = log_dir / f"{run_name}.err.log"

    cmd = [
        sys.executable,
        str(root / "run_paper_arch_comparison_5000_opt.py"),
        "--project-dir",
        str(root),
        "--source-notebook",
        str(root / "3d_dc_5000_random_medium_roi_benchmark_my_model_gruformer_v4.ipynb"),
        "--fwd-root",
        str(dataset_root),
        "--work-dir",
        str(work_dir),
        "--split-source",
        str(split_path),
        "--mode",
        "custom",
        "--models",
        args.model,
        "--epochs",
        str(args.epochs),
        "--patience",
        str(args.patience),
        "--min-delta",
        str(args.min_delta),
        "--batch-size",
        str(args.batch_size),
        "--n-cell-samples",
        str(args.n_cell_samples),
        "--cell-chunk-infer",
        str(args.cell_chunk_infer),
        "--fit-feature-n-models",
        str(args.fit_feature_n_models),
        "--num-workers",
        str(args.num_workers),
        "--lr",
        str(args.lr),
        "--weight-decay",
        str(args.weight_decay),
        "--grad-clip",
        str(args.grad_clip),
        "--eval-limit",
        str(args.eval_limit),
    ]
    if args.no_save_predictions:
        cmd.append("--no-save-predictions")
    if args.force_retrain:
        cmd.append("--force-retrain")
    if args.force_reeval:
        cmd.append("--force-reeval")
    if args.train_limit is not None:
        cmd.extend(["--train-limit", str(args.train_limit)])
    if args.val_limit is not None:
        cmd.extend(["--val-limit", str(args.val_limit)])
    if args.test_limit is not None:
        cmd.extend(["--test-limit", str(args.test_limit)])

    env = os.environ.copy()
    env["QUIET_TQDM"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    status = {
        "experiment": name,
        "dataset_root": str(dataset_root),
        "split_path": str(split_path),
        "work_dir": str(work_dir),
        "model": args.model,
        "cmd": cmd,
    }
    (log_dir / f"{run_name}_launch.json").write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[START] {name}")
    print("  work_dir:", work_dir)
    print("  split:", split_path)
    with out_log.open("a", encoding="utf-8") as stdout, err_log.open("a", encoding="utf-8") as stderr:
        stdout.write("\n\n===== START " + name + " =====\n")
        stdout.flush()
        stderr.write("\n\n===== START " + name + " =====\n")
        stderr.flush()
        subprocess.run(cmd, cwd=str(workspace), env=env, stdout=stdout, stderr=stderr, check=True)
    print(f"[DONE] {name}")


def main():
    parser = argparse.ArgumentParser(description="Run three QAttn training experiments on the 20000 multitype dataset.")
    parser.add_argument("--dataset-root", default=str(default_dataset_root()))
    parser.add_argument("--experiments", default=",".join(EXPERIMENTS))
    parser.add_argument("--run-prefix", default="")
    parser.add_argument("--model", default="ours_bigru_qattn_smooth035")
    parser.add_argument("--epochs", type=int, default=160)
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--min-delta", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--n-cell-samples", type=int, default=8192)
    parser.add_argument("--cell-chunk-infer", type=int, default=65536)
    parser.add_argument("--fit-feature-n-models", type=int, default=1000)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--eval-limit", type=int, default=1000)
    parser.add_argument("--train-limit", type=int, default=None)
    parser.add_argument("--val-limit", type=int, default=None)
    parser.add_argument("--test-limit", type=int, default=None)
    parser.add_argument("--no-save-predictions", action="store_true")
    parser.add_argument("--force-retrain", action="store_true")
    parser.add_argument("--force-reeval", action="store_true")
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root).resolve()
    ensure_splits(dataset_root)
    requested = [x.strip() for x in args.experiments.split(",") if x.strip()]
    unknown = [x for x in requested if x not in EXPERIMENTS]
    if unknown:
        raise KeyError(f"Unknown experiments: {unknown}. Valid: {EXPERIMENTS}")
    for name in requested:
        run_one_experiment(name, args)


if __name__ == "__main__":
    main()
