from __future__ import annotations

import json
import os
import sys
import time
import traceback
from pathlib import Path


CODE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CODE_DIR.parent
NOTEBOOK_PATH = Path(os.environ.get("DC3D_NOTEBOOK", CODE_DIR / "forward_20000_multitype.ipynb"))
LOG_DIR = Path(os.environ.get("DC3D_LOG_DIR", PROJECT_ROOT / "logs"))


class Tee:
    def __init__(self, *streams):
        self.streams = [stream for stream in streams if stream is not None]

    def write(self, text: str) -> int:
        for stream in self.streams:
            stream.write(text)
            stream.flush()
        return len(text)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return int(raw)


def _load_notebook_source(path: Path) -> str:
    notebook = json.loads(path.read_text(encoding="utf-8"))
    source = notebook["cells"][0]["source"]
    if isinstance(source, list):
        return "".join(source)
    return str(source)


def _replace_required(source: str, old: str, new: str) -> str:
    if old not in source:
        raise RuntimeError(f"Notebook source did not contain required patch marker: {old!r}")
    return source.replace(old, new, 1)


def build_sharded_source(source: str) -> str:
    source = _replace_required(
        source,
        'OUT_ROOT_FULL = Path("../outputs/fwd_dcr_3d_outputs_20000_multitype_random_medium")',
        'OUT_ROOT_FULL = Path(os.environ.get("DC3D_OUT_ROOT", "../outputs/fwd_dcr_3d_outputs_20000_multitype_random_medium"))',
    )

    source = _replace_required(
        source,
        "RESUME_EXISTING = True\n",
        """RESUME_EXISTING = True

# Slurm/cluster shard controls. Defaults keep local single-process behavior.
SHARD_START = int(os.environ.get("DC3D_SHARD_START", "1"))
SHARD_END = int(os.environ.get("DC3D_SHARD_END", str(N_MODELS)))
SHARD_LABEL = os.environ.get("DC3D_SHARD_LABEL", f"{SHARD_START:05d}_{SHARD_END:05d}")
if SHARD_START < 1 or SHARD_END > N_MODELS or SHARD_START > SHARD_END:
    raise RuntimeError(
        f"Invalid shard range {SHARD_START}-{SHARD_END} for N_MODELS={N_MODELS}"
    )

""",
    )

    source = _replace_required(
        source,
        'manifest_path = OUT_ROOT / "manifest.jsonl"',
        'manifest_path = OUT_ROOT / "shard_manifests" / f"manifest_{SHARD_LABEL}.jsonl"\nmanifest_path.parent.mkdir(exist_ok=True, parents=True)',
    )

    source = _replace_required(
        source,
        'FAMILY_MANIFEST_ROOT = OUT_ROOT / "manifests_by_family"',
        'FAMILY_MANIFEST_ROOT = OUT_ROOT / "shard_manifests_by_family" / f"shard_{SHARD_LABEL}"',
    )

    source = _replace_required(
        source,
        "    for i in range(1, N_MODELS + 1):",
        "    for i in range(SHARD_START, SHARD_END + 1):",
    )

    return source


def main() -> None:
    shard_start = _env_int("DC3D_SHARD_START", 1)
    shard_end = _env_int("DC3D_SHARD_END", 20000)
    shard_label = os.environ.get("DC3D_SHARD_LABEL", f"{shard_start:05d}_{shard_end:05d}")
    log_path = LOG_DIR / f"run_shard_{shard_label}.log"
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    os.chdir(CODE_DIR)

    with log_path.open("a", encoding="utf-8", buffering=1) as log_handle:
        original_stdout = sys.stdout
        original_stderr = sys.stderr
        sys.stdout = Tee(original_stdout, log_handle)
        sys.stderr = Tee(original_stderr, log_handle)
        try:
            print("=" * 72)
            print(f"[RUN] start shard {shard_label} at {time.strftime('%Y-%m-%d %H:%M:%S')}")
            print(f"[RUN] project root: {PROJECT_ROOT}")
            print(f"[RUN] notebook: {NOTEBOOK_PATH}")
            print(f"[RUN] range: {shard_start}-{shard_end}")
            print(f"[RUN] out root: {os.environ.get('DC3D_OUT_ROOT', '<not set>')}")

            source = build_sharded_source(_load_notebook_source(NOTEBOOK_PATH))
            code = compile(source, str(NOTEBOOK_PATH), "exec")
            namespace = {"__name__": "__main__"}
            exec(code, namespace)

            print(f"[RUN] finished shard {shard_label} at {time.strftime('%Y-%m-%d %H:%M:%S')}")
        except Exception:
            print(f"[RUN][ERROR] shard {shard_label} failed at {time.strftime('%Y-%m-%d %H:%M:%S')}")
            traceback.print_exc()
            raise
        finally:
            sys.stdout = original_stdout
            sys.stderr = original_stderr


if __name__ == "__main__":
    main()
