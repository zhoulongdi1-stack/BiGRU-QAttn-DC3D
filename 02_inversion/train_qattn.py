"""BiGRU-QAttn 简化训练入口。

只负责选择“常背景 3000”或“随机介质 20000”实验，并把论文中实际使用的
参数传给原始训练实现。模型结构、损失函数和数据读取仍在两个训练模块内的
原始代码中。
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


INVERSION_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = INVERSION_DIR.parent
CONSTANT_DIR = INVERSION_DIR / "01_constant_background_training"
RANDOM_DIR = INVERSION_DIR / "02_random_medium_training"
NOTEBOOK_NAME = (
    "3d_dc_5000_random_medium_roi_benchmark_my_model_gruformer_v4.ipynb"
)


def require_file(path: Path, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"{label}不存在：{path}")


def require_directory(path: Path, label: str) -> None:
    if not path.is_dir():
        raise FileNotFoundError(f"{label}不存在：{path}")


def build_command(args: argparse.Namespace) -> list[str]:
    dataset_root = args.dataset_root.expanduser().resolve()
    output_dir = (
        args.output.expanduser().resolve()
        if args.output
        else PROJECT_ROOT / "outputs" / args.case
    )

    if args.case == "constant":
        code_dir = CONSTANT_DIR
        split = INVERSION_DIR / "splits" / "constant3000_split.json"
        models = "ours_bigru_qattn,ours_bigru_qattn_smooth035"
        epochs, patience, min_delta = 200, 35, "0"
        fit_models, eval_limit = 500, 150
    else:
        code_dir = RANDOM_DIR
        split = INVERSION_DIR / "splits" / "random20000_split.json"
        models = "ours_bigru_qattn_smooth035"
        epochs, patience, min_delta = 160, 25, "2e-4"
        fit_models, eval_limit = 1000, 1000

    runner = code_dir / "run_paper_arch_comparison_5000_opt.py"
    notebook = code_dir / NOTEBOOK_NAME
    require_file(runner, "训练主程序")
    require_file(notebook, "网络来源 Notebook")
    require_file(split, "固定数据划分")
    if not args.dry_run:
        require_directory(dataset_root, "正演数据集目录")

    if args.smoke:
        epochs, patience = 2, 2
        fit_models, eval_limit = 12, 6

    command = [
        sys.executable,
        str(runner),
        "--project-dir",
        str(code_dir),
        "--source-notebook",
        str(notebook),
        "--fwd-root",
        str(dataset_root),
        "--work-dir",
        str(output_dir),
        "--split-source",
        str(split),
        "--mode",
        "custom",
        "--models",
        models,
        "--epochs",
        str(epochs),
        "--patience",
        str(patience),
        "--min-delta",
        min_delta,
        "--batch-size",
        "2",
        "--n-cell-samples",
        "512" if args.smoke else "8192",
        "--cell-chunk-infer",
        "65536",
        "--fit-feature-n-models",
        str(fit_models),
        "--num-workers",
        "0",
        "--lr",
        "2e-4",
        "--weight-decay",
        "1e-4",
        "--grad-clip",
        "1.0",
        "--eval-limit",
        str(eval_limit),
    ]

    if args.smoke:
        command.extend(
            [
                "--train-limit",
                "12",
                "--val-limit",
                "6",
                "--test-limit",
                "6",
            ]
        )
    if args.force:
        command.extend(["--force-retrain", "--force-reeval"])
    return command


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case",
        choices=("constant", "random"),
        required=True,
        help="constant=3000 常背景；random=20000 随机介质",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        required=True,
        help="对应正演数据集的根目录",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="训练输出目录；默认写入本精简项目的 outputs/",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="只跑少量样本和 2 个 epoch，用于检查环境",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="强制重新训练和重新评估",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只打印完整命令，不启动训练",
    )
    args = parser.parse_args()

    command = build_command(args)
    print("即将执行：")
    print(" ".join(f'"{part}"' if " " in part else part for part in command))
    if not args.dry_run:
        subprocess.run(command, cwd=PROJECT_ROOT, check=True)


if __name__ == "__main__":
    main()
