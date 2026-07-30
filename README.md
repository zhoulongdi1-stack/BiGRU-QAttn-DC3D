# Terrain-Aware 3-D DC Resistivity Inversion with BiGRU-QAttn

Compact forward-modelling and inversion code for the manuscript:

> **Terrain-Aware Three-Dimensional DC Resistivity Inversion With BiGRU-QAttn Under Complex Subsurface Conditions**
>
> Longdi Zhou, Haoran Wang, Xiaodong Yang, and Xiaoping Wu

This repository contains the two core, reproducible parts of the study:

1. terrain-aware 3-D DC resistivity forward modelling with SimPEG; and
2. BiGRU-QAttn training for recovering a 3-D conductivity model from 696
   surface voltage observations.

The package is intentionally compact. It does not include the large generated
datasets, trained checkpoints, prediction volumes, ablation studies, noise
experiments, field-transfer workflow, or plotting outputs.

## Repository layout

```text
01_forward/
  01_analytic_validation/       numerical-versus-analytic validation
  02_constant_background_3000/  3,000 constant-background sphere models
  03_random_medium_20000/       20,000 random-medium, six-family models
02_inversion/
  01_constant_background_training/
  02_random_medium_training/
  splits/                       fixed paper train/validation/test splits
  train_qattn.py                unified training entry point
requirements.txt
```

## Installation

Python 3.10 or 3.11 is recommended. A CUDA-enabled PyTorch environment is
recommended for full training. The forward solvers require SimPEG and a sparse
linear solver.

```bash
python -m venv .venv
python -m pip install -r requirements.txt
```

Activate the environment before running the commands below. On Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

## 1. Forward modelling

### 1.1 Analytic validation

This script constructs the 3-D finite-volume survey, computes the homogeneous
half-space analytic response, and compares the numerical and analytic results.

```bash
python 01_forward/01_analytic_validation/dc3d_analytic_validation.py
```

### 1.2 Constant-background dataset (3,000 models)

The background resistivity is 100 ohm m. Each model contains one to three
conductive or resistive spheres. A complete model stores 696 voltage
observations and the labels on 68,004 active subsurface cells.

PowerShell:

```powershell
$env:DC3D_OUTPUT_ROOT="$PWD\data\constant3000"
$env:DC3D_N_MODELS="3000"
python 01_forward\02_constant_background_3000\generate_constant3000.py
```

Bash:

```bash
DC3D_OUTPUT_ROOT="$PWD/data/constant3000" \
DC3D_N_MODELS=3000 \
python 01_forward/02_constant_background_3000/generate_constant3000.py
```

Use `DC3D_N_MODELS=2` for an initial environment check.

### 1.3 Random-medium dataset (20,000 models)

The authoritative generator is
`01_forward/03_random_medium_20000/forward_20000_multitype.ipynb`. It combines
a spatially correlated random background with six anomaly families: sphere,
layered, block, plate, bar, and checkerboard.

The generator can be run in shards:

```powershell
$env:DC3D_SHARD_START="1"
$env:DC3D_SHARD_END="2"
$env:DC3D_OUT_ROOT="$PWD\data\random20000"
python 01_forward\03_random_medium_20000\run_shard_20000.py
```

After generation, run:

```bash
python 01_forward/03_random_medium_20000/validate_dataset.py \
  --dataset-root data/random20000
```

## 2. BiGRU-QAttn inversion

The unified entry point selects the exact constant-background or random-medium
training module and passes the paper configuration to the original
implementation. The model uses a two-layer bidirectional GRU, global
attentive/mean/max context, coordinate queries, query attention, and FiLM
decoding to predict log conductivity.

Inspect a complete command without starting training:

```bash
python 02_inversion/train_qattn.py \
  --case constant \
  --dataset-root data/constant3000 \
  --dry-run
```

Run a small smoke test:

```bash
python 02_inversion/train_qattn.py \
  --case constant \
  --dataset-root data/constant3000 \
  --smoke
```

Run the full constant-background experiment:

```bash
python 02_inversion/train_qattn.py \
  --case constant \
  --dataset-root data/constant3000
```

Run the full random-medium experiment:

```bash
python 02_inversion/train_qattn.py \
  --case random \
  --dataset-root data/random20000
```

The fixed paper splits are stored in `02_inversion/splits`. Dataset root fields
are repository-relative placeholders; `--dataset-root` is the authoritative
runtime location.

## Reproducibility notes

- Full data generation and training require substantial CPU/GPU time and disk
  space.
- Generated datasets and training outputs are ignored by Git.
- Notebook outputs have been cleared before public release; source cells are
  retained.
- The two training folders are kept separate because they correspond to the
  recorded constant-background and random-medium experiments.

## Citation

If this repository supports your work, please cite the manuscript above. A
machine-readable software citation is provided in `CITATION.cff`.

## License

The audited source folders did not contain a software license. This repository
therefore does not invent one. See `LICENSE_PENDING.md`.
