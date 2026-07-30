from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np


Array3D = np.ndarray


@dataclass(frozen=True)
class RandomMediumConfig:
    shape: tuple[int, int, int] = (64, 64, 64)
    spacing: tuple[float, float, float] = (1.0, 1.0, 1.0)
    corr_lengths: tuple[float, float, float] = (1.0, 1.0, 1.0)
    roughness: float = 0.5
    mean: float = 0.0
    std: float = 1.0
    seed: int = 0


@dataclass(frozen=True)
class LocalPerturbationConfig:
    count: int = 30
    major_radius_range: tuple[float, float] = (5.0, 18.0)
    minor_radius_range: tuple[float, float] = (3.0, 12.0)
    thickness_range: tuple[int, int] = (2, 8)
    amplitude_range: tuple[float, float] = (0.6, 1.4)
    superellipse_power: float = 2.0
    axis: int = 1


def hybrid_autocorrelation(
    shape: tuple[int, int, int],
    spacing: tuple[float, float, float],
    corr_lengths: tuple[float, float, float],
    roughness: float,
) -> Array3D:
    """Paper Eq. (3.2): hybrid ellipsoidal autocorrelation."""
    if roughness < 0.0 or roughness > 1.0:
        raise ValueError("roughness must be in [0, 1].")

    nx, ny, nz = shape
    dx, dy, dz = spacing
    a, b, c = corr_lengths

    x = (np.arange(nx) - nx // 2) * dx
    y = (np.arange(ny) - ny // 2) * dy
    z = (np.arange(nz) - nz // 2) * dz
    xx, yy, zz = np.meshgrid(x, y, z, indexing="ij")

    rho = (xx / a) ** 2 + (yy / b) ** 2 + (zz / c) ** 2
    exponent = 1.0 / (1.0 + roughness)
    return np.exp(-(rho**exponent))


def power_spectrum_from_autocorrelation(autocorr: Array3D) -> Array3D:
    shifted = np.fft.ifftshift(autocorr)
    spectrum = np.fft.fftn(shifted)
    return np.clip(np.real(spectrum), 0.0, None)


def _mirror_indices(size: int) -> np.ndarray:
    return (-np.arange(size)) % size


def hermitianize_spectrum(spectrum: Array3D) -> Array3D:
    """Force F(-k) = conj(F(k)) so the inverse FFT is real."""
    ix = _mirror_indices(spectrum.shape[0])
    iy = _mirror_indices(spectrum.shape[1])
    iz = _mirror_indices(spectrum.shape[2])
    mirrored = spectrum[np.ix_(ix, iy, iz)]
    sym = 0.5 * (spectrum + np.conj(mirrored))
    return sym


def spectral_random_field(config: RandomMediumConfig) -> Array3D:
    """
    Reproduce the paper's spectral synthesis workflow:
    autocorrelation -> Fourier spectrum -> random phase -> inverse Fourier transform.
    """
    rng = np.random.default_rng(config.seed)
    autocorr = hybrid_autocorrelation(
        shape=config.shape,
        spacing=config.spacing,
        corr_lengths=config.corr_lengths,
        roughness=config.roughness,
    )
    power_spectrum = power_spectrum_from_autocorrelation(autocorr)
    random_phase = rng.uniform(0.0, 2.0 * np.pi, size=config.shape)
    spectrum = np.sqrt(power_spectrum) * np.exp(1j * random_phase)
    spectrum = hermitianize_spectrum(spectrum)
    spectrum[(0, 0, 0)] = 0.0

    field = np.fft.ifftn(spectrum).real
    field -= field.mean()
    field_std = field.std()
    if field_std == 0.0:
        raise RuntimeError("Generated field has zero variance.")
    field = field / field_std
    return config.mean + config.std * field


def _rotated_superellipse_level(
    grid_a: np.ndarray,
    grid_b: np.ndarray,
    center_a: float,
    center_b: float,
    radius_a: float,
    radius_b: float,
    angle: float,
    power: float,
) -> np.ndarray:
    ca = np.cos(angle)
    sa = np.sin(angle)
    rot_a = ((grid_a - center_a) * ca + (grid_b - center_b) * sa) / radius_a
    rot_b = (-(grid_a - center_a) * sa + (grid_b - center_b) * ca) / radius_b
    return np.abs(rot_a) ** power + np.abs(rot_b) ** power


def add_local_perturbations(
    field: Array3D,
    config: LocalPerturbationConfig,
    seed: int,
) -> Array3D:
    """
    Implement the paper's local perturbation idea from Eq. (3.6):
    use randomly located rotated ellipses and extrude them into a 3D volume.
    """
    rng = np.random.default_rng(seed)
    result = field.copy()
    nx, ny, nz = result.shape

    if config.axis != 1:
        raise NotImplementedError("This implementation extrudes perturbations along y.")

    x = np.arange(nx)
    z = np.arange(nz)
    xx, zz = np.meshgrid(x, z, indexing="ij")

    for _ in range(config.count):
        cx = rng.uniform(0, nx - 1)
        cz = rng.uniform(0, nz - 1)
        cy = rng.integers(0, ny)
        ra = rng.uniform(*config.major_radius_range)
        rb = rng.uniform(*config.minor_radius_range)
        thickness = int(rng.integers(config.thickness_range[0], config.thickness_range[1] + 1))
        amplitude = rng.uniform(*config.amplitude_range)
        angle = rng.uniform(0.0, np.pi)

        level_2d = _rotated_superellipse_level(
            grid_a=xx,
            grid_b=zz,
            center_a=cx,
            center_b=cz,
            radius_a=ra,
            radius_b=rb,
            angle=angle,
            power=config.superellipse_power,
        )
        mask_2d = level_2d <= 1.0
        envelope_2d = np.exp(-2.5 * level_2d) * mask_2d

        y0 = max(0, cy - thickness // 2)
        y1 = min(ny, cy + thickness // 2 + 1)
        local_noise = 1.0 + 0.15 * rng.standard_normal((nx, y1 - y0, nz))
        result[:, y0:y1, :] += amplitude * envelope_2d[:, None, :] * local_noise

    return result


def generate_random_equivalent_medium(
    medium_config: RandomMediumConfig,
    perturbation_config: LocalPerturbationConfig | None = None,
    perturbation_seed_offset: int = 10_000,
) -> Array3D:
    field = spectral_random_field(medium_config)
    if perturbation_config is None:
        return field
    return add_local_perturbations(
        field=field,
        config=perturbation_config,
        seed=medium_config.seed + perturbation_seed_offset,
    )


def normalize_for_display(volume: Array3D) -> Array3D:
    vmin = float(volume.min())
    vmax = float(volume.max())
    if np.isclose(vmax, vmin):
        return np.zeros_like(volume)
    return (volume - vmin) / (vmax - vmin)


def save_volume_slices(volume: Array3D, output_path: Path, title: str) -> None:
    display = normalize_for_display(volume)
    mid_x = display.shape[0] // 2
    mid_y = display.shape[1] // 2
    mid_z = display.shape[2] // 2

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(display[mid_x, :, :], cmap="turbo", origin="lower", aspect="auto")
    axes[0].set_title("x-mid slice")
    axes[1].imshow(display[:, mid_y, :], cmap="turbo", origin="lower", aspect="auto")
    axes[1].set_title("y-mid slice")
    axes[2].imshow(display[:, :, mid_z], cmap="turbo", origin="lower", aspect="auto")
    axes[2].set_title("z-mid slice")
    for axis in axes:
        axis.set_xticks([])
        axis.set_yticks([])
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_paper_style_panels(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    roughness_values = [0.0, 0.5, 1.0]
    fig31_paths: list[Path] = []
    for roughness in roughness_values:
        cfg = RandomMediumConfig(
            shape=(64, 64, 64),
            spacing=(0.1, 0.1, 0.1),
            corr_lengths=(1.0, 1.0, 1.0),
            roughness=roughness,
            seed=int(100 + roughness * 10),
        )
        volume = generate_random_equivalent_medium(cfg)
        path = output_dir / f"fig3_1_r_{roughness:.1f}.npy"
        np.save(path, volume)
        fig_path = output_dir / f"fig3_1_r_{roughness:.1f}.png"
        save_volume_slices(volume, fig_path, f"Fig 3.1 roughness={roughness:.1f}, a=b=c=1")
        fig31_paths.append(fig_path)

    corr_length_sets = [(0.1, 1.0, 1.0), (1.0, 0.1, 1.0), (1.0, 1.0, 0.1)]
    for index, corr_lengths in enumerate(corr_length_sets, start=1):
        cfg = RandomMediumConfig(
            shape=(64, 64, 64),
            spacing=(0.1, 0.1, 0.1),
            corr_lengths=corr_lengths,
            roughness=0.5,
            seed=200 + index,
        )
        volume = generate_random_equivalent_medium(cfg)
        np.save(output_dir / f"fig3_2_case_{index}.npy", volume)
        save_volume_slices(
            volume,
            output_dir / f"fig3_2_case_{index}.png",
            f"Fig 3.2 corr_lengths={corr_lengths}, roughness=0.5",
        )

    local_cases = [
        LocalPerturbationConfig(count=20, major_radius_range=(4.0, 8.0), minor_radius_range=(2.0, 5.0)),
        LocalPerturbationConfig(count=24, major_radius_range=(7.0, 12.0), minor_radius_range=(4.0, 8.0)),
        LocalPerturbationConfig(count=28, major_radius_range=(10.0, 18.0), minor_radius_range=(6.0, 12.0)),
    ]
    for index, perturb_cfg in enumerate(local_cases, start=1):
        cfg = RandomMediumConfig(
            shape=(200, 24, 200),
            spacing=(0.05, 0.05, 0.05),
            corr_lengths=(0.5, 0.5, 0.5),
            roughness=0.5,
            std=0.35,
            seed=300 + index,
        )
        volume = generate_random_equivalent_medium(cfg, perturb_cfg)
        np.save(output_dir / f"fig3_3_case_{index}.npy", volume)

        mid_y = volume.shape[1] // 2
        fig, ax = plt.subplots(figsize=(4.5, 4.2))
        ax.imshow(normalize_for_display(volume[:, mid_y, :]), cmap="turbo", origin="lower")
        ax.set_title(f"Fig 3.3 case {index}")
        ax.set_xticks([])
        ax.set_yticks([])
        fig.tight_layout()
        fig.savefig(output_dir / f"fig3_3_case_{index}.png", dpi=180, bbox_inches="tight")
        plt.close(fig)


def parse_shape(values: Iterable[str]) -> tuple[int, int, int]:
    numbers = tuple(int(value) for value in values)
    if len(numbers) != 3:
        raise ValueError("shape requires exactly 3 integers.")
    return numbers


def parse_floats(values: Iterable[str]) -> tuple[float, float, float]:
    numbers = tuple(float(value) for value in values)
    if len(numbers) != 3:
        raise ValueError("expected exactly 3 float values.")
    return numbers


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate a 3D random equivalent medium volume from Li Jing's dissertation."
    )
    parser.add_argument("--output-dir", default="output", help="Directory to store .npy and .png outputs.")
    parser.add_argument(
        "--demo",
        choices=["paper", "single"],
        default="paper",
        help="Run the paper-style examples or generate a single custom volume.",
    )
    parser.add_argument("--shape", nargs=3, default=(64, 64, 64), help="Grid shape Nx Ny Nz.")
    parser.add_argument("--spacing", nargs=3, default=(1.0, 1.0, 1.0), help="Grid spacing dx dy dz.")
    parser.add_argument(
        "--corr-lengths",
        nargs=3,
        default=(1.0, 1.0, 1.0),
        help="Autocorrelation lengths a b c.",
    )
    parser.add_argument("--roughness", type=float, default=0.5, help="Roughness factor r in [0, 1].")
    parser.add_argument("--mean", type=float, default=0.0, help="Target mean.")
    parser.add_argument("--std", type=float, default=1.0, help="Target standard deviation.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument(
        "--with-local-perturbation",
        action="store_true",
        help="Add local rotated ellipse perturbations.",
    )
    parser.add_argument("--perturb-count", type=int, default=24, help="Number of local perturbations.")
    parser.add_argument(
        "--perturb-major-range",
        nargs=2,
        type=float,
        default=(7.0, 12.0),
        help="Range of major radius values.",
    )
    parser.add_argument(
        "--perturb-minor-range",
        nargs=2,
        type=float,
        default=(4.0, 8.0),
        help="Range of minor radius values.",
    )
    parser.add_argument(
        "--perturb-thickness-range",
        nargs=2,
        type=int,
        default=(2, 8),
        help="Extrusion thickness range along y.",
    )
    parser.add_argument(
        "--perturb-amplitude-range",
        nargs=2,
        type=float,
        default=(0.6, 1.4),
        help="Perturbation amplitude range.",
    )
    parser.add_argument(
        "--perturb-power",
        type=float,
        default=2.0,
        help="Superellipse power. 2.0 gives the paper-style ellipse.",
    )
    return parser


def run_single(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    medium_config = RandomMediumConfig(
        shape=parse_shape(args.shape),
        spacing=parse_floats(args.spacing),
        corr_lengths=parse_floats(args.corr_lengths),
        roughness=float(args.roughness),
        mean=float(args.mean),
        std=float(args.std),
        seed=int(args.seed),
    )

    perturbation_config = None
    if args.with_local_perturbation:
        perturbation_config = LocalPerturbationConfig(
            count=int(args.perturb_count),
            major_radius_range=tuple(float(v) for v in args.perturb_major_range),
            minor_radius_range=tuple(float(v) for v in args.perturb_minor_range),
            thickness_range=tuple(int(v) for v in args.perturb_thickness_range),
            amplitude_range=tuple(float(v) for v in args.perturb_amplitude_range),
            superellipse_power=float(args.perturb_power),
        )

    volume = generate_random_equivalent_medium(medium_config, perturbation_config)
    np.save(output_dir / "random_equivalent_medium.npy", volume)
    save_volume_slices(
        volume,
        output_dir / "random_equivalent_medium.png",
        "3D random equivalent medium",
    )


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.demo == "paper":
        save_paper_style_panels(Path(args.output_dir))
        return
    run_single(args)


if __name__ == "__main__":
    main()
