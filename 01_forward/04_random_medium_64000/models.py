"""Random-medium conductivity models on active octree cells (SI units)."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from simpeg.utils import model_builder

XY_MODEL_LIMIT = (-1100.0, 1100.0)
LAYER_XY_LIMIT = (-1300.0, 1300.0)
SMALL_SPHERE_RADIUS_RANGE_M = (50.0, 150.0)
SMALL_SPHERE_CENTER_DEPTH_RANGE_M = (60.0, 350.0)
SHALLOW_MAX_DEPTH_M = 700.0
MODEL_BUILD_MAX_RETRIES = 40
FAMILIES = (
    "sphere",
    "layered",
    "block",
    "plate",
    "bar",
    "checkerboard",
    "fault",
    "independent_wavy_layers",
)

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


def hybrid_autocorrelation(
    shape: tuple[int, int, int],
    spacing: tuple[float, float, float],
    corr_lengths: tuple[float, float, float],
    roughness: float,
) -> Array3D:
    """Hybrid ellipsoidal autocorrelation."""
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
    """Synthesize a unit-variance field with random Fourier phases."""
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


def nearest_sample_regular_volume(volume, x_axis, y_axis, z_axis, points_xyz):

    x0, y0, z0 = float(x_axis[0]), float(y_axis[0]), float(z_axis[0])
    dx = float(x_axis[1] - x_axis[0]) if len(x_axis) > 1 else 1.0
    dy = float(y_axis[1] - y_axis[0]) if len(y_axis) > 1 else 1.0
    dz = float(z_axis[1] - z_axis[0]) if len(z_axis) > 1 else 1.0

    ix = np.rint((points_xyz[:, 0] - x0) / dx).astype(int)
    iy = np.rint((points_xyz[:, 1] - y0) / dy).astype(int)
    iz = np.rint((points_xyz[:, 2] - z0) / dz).astype(int)

    ix = np.clip(ix, 0, volume.shape[0] - 1)
    iy = np.clip(iy, 0, volume.shape[1] - 1)
    iz = np.clip(iz, 0, volume.shape[2] - 1)

    return volume[ix, iy, iz]


def build_random_equivalent_background(rng, cc_active, background_conductivity, topo_z_func):
    """Use 100-300 ohm m inside the random volume and 100 ohm m outside."""
    EQ_X_RANGE = (-1400.0, 1400.0)
    EQ_Y_RANGE = (-1400.0, 1400.0)
    EQ_DEPTH_RANGE = (0.0, 1100.0)
    EQ_VOLUME_SHAPE = (96, 64, 96)

    nx, ny, nz = EQ_VOLUME_SHAPE
    x_axis = np.linspace(EQ_X_RANGE[0], EQ_X_RANGE[1], nx)
    y_axis = np.linspace(EQ_Y_RANGE[0], EQ_Y_RANGE[1], ny)
    d_axis = np.linspace(EQ_DEPTH_RANGE[0], EQ_DEPTH_RANGE[1], nz)

    dx = (EQ_X_RANGE[1] - EQ_X_RANGE[0]) / (nx - 1)
    dy = (EQ_Y_RANGE[1] - EQ_Y_RANGE[0]) / (ny - 1)
    dd = (EQ_DEPTH_RANGE[1] - EQ_DEPTH_RANGE[0]) / (nz - 1)

    corr_x = float(rng.uniform(260.0, 420.0))
    corr_y = float(rng.uniform(260.0, 420.0))
    corr_d = float(rng.uniform(180.0, 300.0))
    roughness = float(rng.uniform(0.18, 0.32))
    log_sigma_scale = float(rng.uniform(0.25, 0.40))

    medium_cfg = RandomMediumConfig(
        shape=EQ_VOLUME_SHAPE,
        spacing=(dx, dy, dd),
        corr_lengths=(corr_x, corr_y, corr_d),
        roughness=roughness,
        mean=0.0,
        std=1.0,
        seed=int(rng.integers(0, 1_000_000_000)),
    )

    eq_field = spectral_random_field(medium_cfg)

    conductivity_bg = background_conductivity * np.ones(cc_active.shape[0], dtype=float)

    x = cc_active[:, 0]
    y = cc_active[:, 1]
    z = cc_active[:, 2]
    depth = topo_z_func(x, y) - z

    in_roi = (
        (x >= EQ_X_RANGE[0])
        & (x <= EQ_X_RANGE[1])
        & (y >= EQ_Y_RANGE[0])
        & (y <= EQ_Y_RANGE[1])
        & (depth >= EQ_DEPTH_RANGE[0])
        & (depth <= EQ_DEPTH_RANGE[1])
    )

    if np.any(in_roi):
        pts = np.c_[x[in_roi], y[in_roi], depth[in_roi]]
        sampled = nearest_sample_regular_volume(eq_field, x_axis, y_axis, d_axis, pts)

        sampled = sampled - np.mean(sampled)
        sampled_std = np.std(sampled)
        if sampled_std > 0:
            sampled = sampled / sampled_std
        else:
            sampled = np.zeros_like(sampled)

        log_sigma_bg = np.log(1.0 / np.sqrt(100.0 * 300.0))

        sigma_roi = np.exp(log_sigma_bg + log_sigma_scale * sampled)

        sigma_min = 1.0 / 300.0
        sigma_max = 1.0 / 100.0
        sigma_roi = np.clip(sigma_roi, sigma_min, sigma_max)

        conductivity_bg[in_roi] = sigma_roi

    return conductivity_bg


def log_uniform(rng, vmin, vmax):
    return float(10.0 ** rng.uniform(np.log10(vmin), np.log10(vmax)))


def sample_conductivity(rng, requested_type=None):
    if requested_type is None:
        requested_type = "conductive" if rng.random() < 0.5 else "resistive"

    if requested_type == "conductive":
        rho = log_uniform(rng, 1.0, 10.0)
    elif requested_type == "resistive":
        rho = log_uniform(rng, 1.0e3, 5.0e3)
    else:
        raise ValueError(f"unknown anomaly type: {requested_type}")

    return 1.0 / rho


def sample_center_xy(rng, margin=80.0):
    """Sample local anomaly centers throughout the random-medium region."""
    x = float(rng.uniform(XY_MODEL_LIMIT[0] + margin, XY_MODEL_LIMIT[1] - margin))
    y = float(rng.uniform(XY_MODEL_LIMIT[0] + margin, XY_MODEL_LIMIT[1] - margin))
    return x, y


def get_active_depth_m(cc_active, topo_z_func):
    return topo_z_func(cc_active[:, 0], cc_active[:, 1]) - cc_active[:, 2]


def depth_box_mask(cc_active, topo_z_func, x_min, x_max, y_min, y_max, top_depth, bottom_depth):
    depth = get_active_depth_m(cc_active, topo_z_func)
    return (
        (cc_active[:, 0] >= x_min)
        & (cc_active[:, 0] <= x_max)
        & (cc_active[:, 1] >= y_min)
        & (cc_active[:, 1] <= y_max)
        & (depth >= top_depth)
        & (depth <= bottom_depth)
    )


def clip_center_for_extent(center_x, center_y, size_x, size_y):
    x = float(
        np.clip(center_x, XY_MODEL_LIMIT[0] + 0.5 * size_x, XY_MODEL_LIMIT[1] - 0.5 * size_x)
    )
    y = float(
        np.clip(center_y, XY_MODEL_LIMIT[0] + 0.5 * size_y, XY_MODEL_LIMIT[1] - 0.5 * size_y)
    )
    return x, y


def build_sphere_family(rng, conductivity_background, cc_active, topo_z_func):
    conductivity_model = conductivity_background.copy()
    n_spheres = int(rng.choice([1, 2, 3], p=[0.45, 0.35, 0.20]))

    if n_spheres == 1:
        anomaly_types = ["conductive" if rng.random() < 0.5 else "resistive"]
    else:
        anomaly_types = ["conductive", "resistive"]
        while len(anomaly_types) < n_spheres:
            anomaly_types.append("conductive" if rng.random() < 0.5 else "resistive")
        rng.shuffle(anomaly_types)

    centers = []
    radii = []
    for anomaly_type in anomaly_types:
        placed = False
        for _try in range(300):
            radius = float(rng.uniform(*SMALL_SPHERE_RADIUS_RANGE_M))
            center_x, center_y = sample_center_xy(
                rng,
                margin=radius + 20.0,
            )
            center_x = float(
                np.clip(center_x, XY_MODEL_LIMIT[0] + radius, XY_MODEL_LIMIT[1] - radius)
            )
            center_y = float(
                np.clip(center_y, XY_MODEL_LIMIT[0] + radius, XY_MODEL_LIMIT[1] - radius)
            )

            min_center_depth = max(SMALL_SPHERE_CENTER_DEPTH_RANGE_M[0], radius + 10.0)
            center_depth = float(
                rng.uniform(min_center_depth, SMALL_SPHERE_CENTER_DEPTH_RANGE_M[1])
            )
            center_z = float(topo_z_func(center_x, center_y) - center_depth)

            if centers:
                center_array = np.array([center_x, center_y, center_z], dtype=float)
                distances = np.linalg.norm(np.asarray(centers) - center_array, axis=1)
                if np.any(distances < 1.05 * (np.asarray(radii) + radius)):
                    continue

            sigma = sample_conductivity(rng, requested_type=anomaly_type)
            inside = model_builder.get_indices_sphere(
                np.r_[center_x, center_y, center_z], radius, cc_active
            )
            n_hit = int(np.sum(inside))
            if n_hit < 6:
                continue

            conductivity_model[inside] = sigma
            centers.append([center_x, center_y, center_z])
            radii.append(radius)
            placed = True
            break

        if not placed:
            raise RuntimeError("could not place a valid small sphere anomaly")

    return conductivity_model


def build_layered_family(rng, conductivity_background, cc_active, topo_z_func):
    conductivity_model = conductivity_background.copy()
    depth = get_active_depth_m(cc_active, topo_z_func)
    x = cc_active[:, 0]
    y = cc_active[:, 1]

    n_layers = int(rng.choice([2, 3], p=[0.55, 0.45]))
    if n_layers == 2:
        boundaries = [float(rng.uniform(120.0, 340.0))]
    else:
        first = float(rng.uniform(80.0, 210.0))
        second = float(rng.uniform(max(first + 120.0, 260.0), 560.0))
        boundaries = [first, second]

    layer_edges = [0.0] + boundaries + [850.0]

    for _ in range(100):
        multipliers = np.exp(rng.uniform(np.log(0.20), np.log(5.0), size=n_layers))
        log_ratio = np.abs(np.diff(np.log(multipliers)))
        if np.all(log_ratio >= np.log(1.55)):
            break
    else:
        multipliers = np.array([0.25, 2.5] if n_layers == 2 else [0.30, 2.5, 0.55], dtype=float)

    roi = (
        (x >= LAYER_XY_LIMIT[0])
        & (x <= LAYER_XY_LIMIT[1])
        & (y >= LAYER_XY_LIMIT[0])
        & (y <= LAYER_XY_LIMIT[1])
        & (depth >= 0.0)
        & (depth <= layer_edges[-1])
    )

    for layer_index in range(n_layers):
        top_depth = float(layer_edges[layer_index])
        bottom_depth = float(layer_edges[layer_index + 1])
        if layer_index == n_layers - 1:
            layer_mask = roi & (depth >= top_depth) & (depth <= bottom_depth)
        else:
            layer_mask = roi & (depth >= top_depth) & (depth < bottom_depth)

        n_hit = int(np.sum(layer_mask))
        if n_hit < 50:
            raise RuntimeError("layered model generated an empty or tiny layer")

        multiplier = float(multipliers[layer_index])
        sigma_layer = np.clip(
            conductivity_background[layer_mask] * multiplier, 1.0e-7, 1.0 / 0.3
        )
        conductivity_model[layer_mask] = sigma_layer
    return conductivity_model


def build_box_like_family(rng, conductivity_background, cc_active, topo_z_func, family):
    conductivity_model = conductivity_background.copy()

    if family == "block":
        size_x = float(rng.uniform(180.0, 460.0))
        size_y = float(rng.uniform(180.0, 460.0))
        thickness = float(rng.uniform(90.0, 260.0))
        min_hits = 18
    elif family == "plate":
        size_x = float(rng.uniform(460.0, 950.0))
        size_y = float(rng.uniform(320.0, 850.0))
        thickness = float(rng.uniform(35.0, 80.0))
        min_hits = 30
    elif family == "bar":
        if rng.random() < 0.5:
            size_x = float(rng.uniform(650.0, 1500.0))
            size_y = float(rng.uniform(65.0, 150.0))
        else:
            size_x = float(rng.uniform(65.0, 150.0))
            size_y = float(rng.uniform(650.0, 1500.0))
        thickness = float(rng.uniform(60.0, 150.0))
        min_hits = 18
    else:
        raise ValueError(f"unsupported box-like family: {family}")

    center_x, center_y = sample_center_xy(rng, margin=80.0)
    center_x, center_y = clip_center_for_extent(center_x, center_y, size_x, size_y)
    top_depth = float(rng.uniform(45.0, min(330.0, SHALLOW_MAX_DEPTH_M - thickness)))
    bottom_depth = float(top_depth + thickness)

    x_min = float(center_x - 0.5 * size_x)
    x_max = float(center_x + 0.5 * size_x)
    y_min = float(center_y - 0.5 * size_y)
    y_max = float(center_y + 0.5 * size_y)

    inside = depth_box_mask(
        cc_active,
        topo_z_func,
        x_min=x_min,
        x_max=x_max,
        y_min=y_min,
        y_max=y_max,
        top_depth=top_depth,
        bottom_depth=bottom_depth,
    )
    n_hit = int(np.sum(inside))
    if n_hit < min_hits:
        raise RuntimeError(f"{family} generated too few active cells")

    sigma = sample_conductivity(rng)
    conductivity_model[inside] = sigma
    return conductivity_model


def build_checkerboard_family(rng, conductivity_background, cc_active, topo_z_func):
    conductivity_model = conductivity_background.copy()

    n_x_tiles = int(rng.integers(4, 7))
    n_y_tiles = int(rng.integers(4, 7))
    tile_size = float(rng.uniform(150.0, 240.0))
    size_x = float(n_x_tiles * tile_size)
    size_y = float(n_y_tiles * tile_size)
    thickness = float(rng.uniform(120.0, 280.0))

    center_x, center_y = sample_center_xy(rng, margin=100.0)
    center_x, center_y = clip_center_for_extent(center_x, center_y, size_x, size_y)

    top_depth = float(rng.uniform(50.0, 210.0))
    bottom_depth = float(min(top_depth + thickness, SHALLOW_MAX_DEPTH_M))

    x_min = float(center_x - 0.5 * size_x)
    x_max = float(center_x + 0.5 * size_x)
    y_min = float(center_y - 0.5 * size_y)
    y_max = float(center_y + 0.5 * size_y)

    conductive_sigma = sample_conductivity(rng, "conductive")
    resistive_sigma = sample_conductivity(rng, "resistive")
    parity_shift = int(rng.integers(0, 2))

    tile_count = 0
    combined_mask = np.zeros(cc_active.shape[0], dtype=bool)

    for ix in range(n_x_tiles):
        for iy in range(n_y_tiles):
            tile_x_min = x_min + ix * tile_size
            tile_x_max = min(tile_x_min + tile_size, x_max)
            tile_y_min = y_min + iy * tile_size
            tile_y_max = min(tile_y_min + tile_size, y_max)
            tile_mask = depth_box_mask(
                cc_active,
                topo_z_func,
                x_min=tile_x_min,
                x_max=tile_x_max,
                y_min=tile_y_min,
                y_max=tile_y_max,
                top_depth=top_depth,
                bottom_depth=bottom_depth,
            )
            n_hit = int(np.sum(tile_mask))
            if n_hit == 0:
                continue

            is_conductive = ((ix + iy + parity_shift) % 2) == 0
            sigma = conductive_sigma if is_conductive else resistive_sigma
            conductivity_model[tile_mask] = sigma
            combined_mask |= tile_mask
            tile_count += 1
    n_hit_total = int(np.sum(combined_mask))
    if tile_count < 6 or n_hit_total < 60:
        raise RuntimeError("checkerboard model generated too few valid tiles")
    return conductivity_model


def build_extended_family(rng, background, cc, topo, family):
    if family not in ("fault", "independent_wavy_layers"):
        raise ValueError(family)
    x, y, z = cc.T
    depth = topo(x, y) - z
    # Broad stratigraphy covers the same ROI as the original layered family.
    roi = (abs(x) <= 1300) & (abs(y) <= 1300) & (depth >= 0) & (depth <= 850)
    cx, cy = rng.uniform(-650, 650, size=2)
    angle = float(rng.uniform(0, np.pi))
    u = (x - cx) * np.cos(angle) + (y - cy) * np.sin(angle)
    v = -(x - cx) * np.sin(angle) + (y - cy) * np.cos(angle)
    reference_z = float(topo(cx, cy))
    upper_depth = float(rng.uniform(200, 320))
    spacing = float(rng.uniform(150, 230))
    if family == "fault":
        dip = float(rng.uniform(60, 85))
        throw = float(rng.uniform(40, 120))
        plane = u + (z - (reference_z - upper_depth)) / np.tan(np.deg2rad(dip))
        offset = np.where(plane >= 0, 0.5 * throw, -0.5 * throw)
        first = reference_z - upper_depth + offset
        second = first - spacing
    else:
        amplitude = float(rng.uniform(30, 65))
        wavelength = float(rng.uniform(1000, 1800))
        phase = float(rng.uniform(0, 2 * np.pi))
        undulation = (
            amplitude
            * np.sin(2 * np.pi * u / wavelength + phase)
            * np.cos(2 * np.pi * v / (1.4 * wavelength))
        )
        first = reference_z - upper_depth + undulation
        second = first - spacing
    for _ in range(100):
        multipliers = np.exp(rng.uniform(np.log(0.2), np.log(5), size=3))
        if np.all(abs(np.diff(np.log(multipliers))) >= np.log(1.55)):
            break
    else:
        multipliers = np.array([0.30, 2.5, 0.55])
    labels = np.full(len(cc), -1, dtype=np.int8)
    labels[roi & (z > first)] = 0
    labels[roi & (z <= first) & (z > second)] = 1
    labels[roi & (z <= second)] = 2
    model = background.copy()

    for i, multiplier in enumerate(multipliers):
        mask = labels == i
        if int(mask.sum()) < 50:
            raise RuntimeError("Tiny/empty stratigraphic unit")
        model[mask] = np.clip(background[mask] * multiplier, 1e-7, 1 / 0.3)
    return model


def build_model(rng, cc, topo, family):
    """Draw the background and structure together, retrying rejected placements."""
    for attempt in range(MODEL_BUILD_MAX_RETRIES):
        try:
            bg = build_random_equivalent_background(rng, cc, 0.01, topo)
            if family == "sphere":
                sigma = build_sphere_family(rng, bg, cc, topo)
            elif family == "layered":
                sigma = build_layered_family(rng, bg, cc, topo)
            elif family in ("block", "plate", "bar"):
                sigma = build_box_like_family(rng, bg, cc, topo, family)
            elif family == "checkerboard":
                sigma = build_checkerboard_family(rng, bg, cc, topo)
            else:
                sigma = build_extended_family(rng, bg, cc, topo, family)
            return sigma, bg
        except RuntimeError:
            if attempt + 1 == MODEL_BUILD_MAX_RETRIES:
                raise
