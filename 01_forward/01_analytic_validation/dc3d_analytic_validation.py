"""
Analytic validation for the 3-D DC resistivity finite-volume forward solver.

This script uses the same SimPEG/discretize forward machinery as the dataset
generator in "罢工后3000正演代码.ipynb", but replaces the random 3-D targets
with models that have analytic or semi-analytic surface responses:

1. Homogeneous half-space:
   V/I = rho / (2*pi) * (1/AM - 1/BM - 1/AN + 1/BN)

2. Two-layer half-space:
   V/I = rho1 / (2*pi) * [G(AM) - G(BM) - G(AN) + G(BN)]
   G(r) = 1/r + 2 * sum_{n>=1} k^n / sqrt(r^2 + (2*n*h)^2),
   k = (rho2 - rho1) / (rho2 + rho1)

Outputs are written to ./analytic_validation_outputs.
"""

from __future__ import annotations

import csv
import json
import math
import time
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from discretize import TreeMesh
from discretize.utils import active_from_xyz
from matplotlib.colors import LogNorm
from simpeg import maps
from simpeg.electromagnetics.static import resistivity as dc
from simpeg.electromagnetics.static.utils.static_utils import generate_dcip_sources_line


OUT_DIR = Path("analytic_validation_outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)

RHO_HOMOGENEOUS_OHM_M = 100.0
RHO_LAYER1_OHM_M = 100.0
RHO_LAYER2_OHM_M = 20.0
LAYER_THICKNESS_M = 300.0
AIR_CONDUCTIVITY_S_M = 1e-8

STATION_SEPARATION_M = 100.0
NUM_RX_PER_SRC = 4
LINE_START_X_M = -600.0
LINE_END_X_M = 600.0

DOMAIN_WIDTH_X_M = 6400.0
DOMAIN_WIDTH_Y_M = 3200.0
DOMAIN_WIDTH_Z_M = 3200.0

DH_LIST_M = [50.0, 25.0, 12.5]
IMAGE_SERIES_TERMS = 600

TOLERANCES = {
    "homogeneous": {"median_rel": 0.005, "p95_rel": 0.010, "max_rel": 0.020},
    "two_layer": {"median_rel": 0.010, "p95_rel": 0.050, "max_rel": 0.060},
}


@dataclass
class ErrorMetrics:
    case: str
    dh_min_m: float
    n_cells: int
    n_active: int
    n_data: int
    n_sources: int
    solve_seconds: float
    voltage_rmse: float
    voltage_rel_median: float
    voltage_rel_mean: float
    voltage_rel_p95: float
    voltage_rel_max: float
    app_rho_rel_median: float
    app_rho_rel_mean: float
    app_rho_rel_p95: float
    app_rho_rel_max: float
    corr_voltage: float
    pass_tolerance: bool


def set_plot_style() -> None:
    mpl.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "figure.titlesize": 13,
            "savefig.dpi": 240,
        }
    )


def make_flat_topography() -> np.ndarray:
    x_topo, y_topo = np.meshgrid(
        np.linspace(-2000.0, 2000.0, 41),
        np.linspace(-1000.0, 1000.0, 21),
    )
    return np.c_[x_topo.ravel(), y_topo.ravel(), np.zeros(x_topo.size)]


def make_survey(topo_xyz: np.ndarray) -> dc.survey.Survey:
    source_list = generate_dcip_sources_line(
        "dipole-dipole",
        "volt",
        "3D",
        np.r_[LINE_START_X_M, LINE_END_X_M, 0.0, 0.0],
        topo_xyz,
        NUM_RX_PER_SRC,
        STATION_SEPARATION_M,
    )
    return dc.survey.Survey(source_list)


def power_of_two_cell_count(width_m: float, dh_min_m: float) -> int:
    return 2 ** int(np.round(np.log(width_m / dh_min_m) / np.log(2.0)))


def build_tree_mesh(
    dh_min_m: float,
    topo_xyz: np.ndarray,
    electrode_locations_xyz: np.ndarray,
) -> tuple[TreeMesh, np.ndarray]:
    nbcx = power_of_two_cell_count(DOMAIN_WIDTH_X_M, dh_min_m)
    nbcy = power_of_two_cell_count(DOMAIN_WIDTH_Y_M, dh_min_m)
    nbcz = power_of_two_cell_count(DOMAIN_WIDTH_Z_M, dh_min_m)

    mesh = TreeMesh(
        [[(dh_min_m, nbcx)], [(dh_min_m, nbcy)], [(dh_min_m, nbcz)]],
        x0="CCN",
        diagonal_balance=True,
    )
    mesh.origin = mesh.origin + np.r_[0.0, 0.0, 2.0 * dh_min_m]

    mesh.refine_surface(
        topo_xyz,
        level=-2,
        padding_cells_by_level=[0, 3, 3],
        finalize=False,
    )
    mesh.refine_points(
        electrode_locations_xyz,
        level=-1,
        padding_cells_by_level=[6, 6, 4],
        finalize=False,
    )
    mesh.finalize()

    active_cells = active_from_xyz(mesh, topo_xyz).astype(bool)
    return mesh, active_cells


def drape_survey_on_mesh(
    survey: dc.survey.Survey, mesh: TreeMesh, active_cells: np.ndarray
) -> None:
    try:
        survey.drape_electrodes_on_topography(
            mesh,
            active_cells,
            topo_cell_cutoff="top",
            shift_horizontal=False,
        )
    except TypeError:
        survey.drape_electrodes_on_topography(
            mesh,
            active_cells,
            option="top",
            shift_horizontal=False,
        )


def collect_abmn(survey: dc.survey.Survey) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    a_all, b_all, m_all, n_all = [], [], [], []
    for source in survey.source_list:
        a = np.atleast_2d(np.asarray(source.location_a, dtype=float))
        b = np.atleast_2d(np.asarray(source.location_b, dtype=float))
        for receiver in source.receiver_list:
            m = np.atleast_2d(np.asarray(receiver.locations_m, dtype=float))
            n = np.atleast_2d(np.asarray(receiver.locations_n, dtype=float))
            n_rx = m.shape[0]
            a_all.append(np.repeat(a, n_rx, axis=0))
            b_all.append(np.repeat(b, n_rx, axis=0))
            m_all.append(m)
            n_all.append(n)
    return np.vstack(a_all), np.vstack(b_all), np.vstack(m_all), np.vstack(n_all)


def euclidean_distance(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    return np.linalg.norm(p - q, axis=1)


def horizontal_distance(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    return np.linalg.norm(p[:, :2] - q[:, :2], axis=1)


def homogeneous_geometry_factor(
    a: np.ndarray, b: np.ndarray, m: np.ndarray, n: np.ndarray
) -> np.ndarray:
    bracket = (
        1.0 / euclidean_distance(m, a)
        - 1.0 / euclidean_distance(m, b)
        - 1.0 / euclidean_distance(n, a)
        + 1.0 / euclidean_distance(n, b)
    )
    return bracket / (2.0 * np.pi)


def homogeneous_voltage(
    a: np.ndarray,
    b: np.ndarray,
    m: np.ndarray,
    n: np.ndarray,
    rho_ohm_m: float,
) -> np.ndarray:
    return rho_ohm_m * homogeneous_geometry_factor(a, b, m, n)


def two_layer_g_function(
    r_m: np.ndarray,
    thickness_m: float,
    reflection_coefficient: float,
    n_terms: int = IMAGE_SERIES_TERMS,
) -> np.ndarray:
    r = np.asarray(r_m, dtype=float)
    out = 1.0 / np.maximum(r, 1e-30)
    n = np.arange(1, n_terms + 1, dtype=float)[:, None]
    out += np.sum(
        2.0
        * (reflection_coefficient**n)
        / np.sqrt(r[None, :] ** 2 + (2.0 * n * thickness_m) ** 2),
        axis=0,
    )
    return out


def two_layer_voltage(
    a: np.ndarray,
    b: np.ndarray,
    m: np.ndarray,
    n: np.ndarray,
    rho1_ohm_m: float,
    rho2_ohm_m: float,
    thickness_m: float,
    n_terms: int = IMAGE_SERIES_TERMS,
) -> np.ndarray:
    k = (rho2_ohm_m - rho1_ohm_m) / (rho2_ohm_m + rho1_ohm_m)
    return (rho1_ohm_m / (2.0 * np.pi)) * (
        two_layer_g_function(horizontal_distance(m, a), thickness_m, k, n_terms)
        - two_layer_g_function(horizontal_distance(m, b), thickness_m, k, n_terms)
        - two_layer_g_function(horizontal_distance(n, a), thickness_m, k, n_terms)
        + two_layer_g_function(horizontal_distance(n, b), thickness_m, k, n_terms)
    )


def apparent_resistivity(voltage: np.ndarray, geom_factor: np.ndarray) -> np.ndarray:
    return voltage / geom_factor


def relative_error(numerical: np.ndarray, analytic: np.ndarray) -> np.ndarray:
    return np.abs(numerical - analytic) / np.maximum(np.abs(analytic), 1e-30)


def summarize_errors(
    case_name: str,
    dh_min_m: float,
    mesh: TreeMesh,
    active_cells: np.ndarray,
    survey: dc.survey.Survey,
    numerical_voltage: np.ndarray,
    analytic_voltage: np.ndarray,
    numerical_app_rho: np.ndarray,
    analytic_app_rho: np.ndarray,
    solve_seconds: float,
) -> ErrorMetrics:
    voltage_rel = relative_error(numerical_voltage, analytic_voltage)
    app_rho_rel = relative_error(numerical_app_rho, analytic_app_rho)
    tol = TOLERANCES[case_name]
    pass_tolerance = (
        float(np.median(app_rho_rel)) <= tol["median_rel"]
        and float(np.percentile(app_rho_rel, 95)) <= tol["p95_rel"]
        and float(np.max(app_rho_rel)) <= tol["max_rel"]
    )

    return ErrorMetrics(
        case=case_name,
        dh_min_m=float(dh_min_m),
        n_cells=int(mesh.nC),
        n_active=int(active_cells.sum()),
        n_data=int(survey.nD),
        n_sources=int(len(survey.source_list)),
        solve_seconds=float(solve_seconds),
        voltage_rmse=float(np.sqrt(np.mean((numerical_voltage - analytic_voltage) ** 2))),
        voltage_rel_median=float(np.median(voltage_rel)),
        voltage_rel_mean=float(np.mean(voltage_rel)),
        voltage_rel_p95=float(np.percentile(voltage_rel, 95)),
        voltage_rel_max=float(np.max(voltage_rel)),
        app_rho_rel_median=float(np.median(app_rho_rel)),
        app_rho_rel_mean=float(np.mean(app_rho_rel)),
        app_rho_rel_p95=float(np.percentile(app_rho_rel, 95)),
        app_rho_rel_max=float(np.max(app_rho_rel)),
        corr_voltage=float(np.corrcoef(numerical_voltage, analytic_voltage)[0, 1]),
        pass_tolerance=bool(pass_tolerance),
    )


def run_for_resolution(dh_min_m: float) -> dict:
    topo_xyz = make_flat_topography()
    survey = make_survey(topo_xyz)
    electrode_locations = survey.unique_electrode_locations
    mesh, active_cells = build_tree_mesh(dh_min_m, topo_xyz, electrode_locations)
    drape_survey_on_mesh(survey, mesh, active_cells)
    a, b, m, n = collect_abmn(survey)

    geom = homogeneous_geometry_factor(a, b, m, n)
    analytic_homogeneous = homogeneous_voltage(
        a, b, m, n, rho_ohm_m=RHO_HOMOGENEOUS_OHM_M
    )
    analytic_two_layer = two_layer_voltage(
        a,
        b,
        m,
        n,
        rho1_ohm_m=RHO_LAYER1_OHM_M,
        rho2_ohm_m=RHO_LAYER2_OHM_M,
        thickness_m=LAYER_THICKNESS_M,
    )

    cc_active = mesh.cell_centers[active_cells, :]
    sigma_homogeneous = np.full(active_cells.sum(), 1.0 / RHO_HOMOGENEOUS_OHM_M)
    rho_layered = np.where(
        cc_active[:, 2] >= -LAYER_THICKNESS_M,
        RHO_LAYER1_OHM_M,
        RHO_LAYER2_OHM_M,
    )
    sigma_layered = 1.0 / rho_layered

    simulation = dc.simulation.Simulation3DNodal(
        mesh,
        survey=survey,
        sigmaMap=maps.InjectActiveCells(mesh, active_cells, AIR_CONDUCTIVITY_S_M),
    )

    t0 = time.time()
    numerical_homogeneous = simulation.dpred(sigma_homogeneous)
    homogeneous_seconds = time.time() - t0

    t0 = time.time()
    numerical_two_layer = simulation.dpred(sigma_layered)
    two_layer_seconds = time.time() - t0

    app_homogeneous_num = apparent_resistivity(numerical_homogeneous, geom)
    app_homogeneous_ana = apparent_resistivity(analytic_homogeneous, geom)
    app_two_layer_num = apparent_resistivity(numerical_two_layer, geom)
    app_two_layer_ana = apparent_resistivity(analytic_two_layer, geom)

    return {
        "dh_min_m": dh_min_m,
        "mesh": mesh,
        "active_cells": active_cells,
        "survey": survey,
        "abmn": (a, b, m, n),
        "geom": geom,
        "homogeneous": {
            "numerical_voltage": numerical_homogeneous,
            "analytic_voltage": analytic_homogeneous,
            "numerical_app_rho": app_homogeneous_num,
            "analytic_app_rho": app_homogeneous_ana,
            "seconds": homogeneous_seconds,
            "metrics": summarize_errors(
                "homogeneous",
                dh_min_m,
                mesh,
                active_cells,
                survey,
                numerical_homogeneous,
                analytic_homogeneous,
                app_homogeneous_num,
                app_homogeneous_ana,
                homogeneous_seconds,
            ),
        },
        "two_layer": {
            "numerical_voltage": numerical_two_layer,
            "analytic_voltage": analytic_two_layer,
            "numerical_app_rho": app_two_layer_num,
            "analytic_app_rho": app_two_layer_ana,
            "seconds": two_layer_seconds,
            "metrics": summarize_errors(
                "two_layer",
                dh_min_m,
                mesh,
                active_cells,
                survey,
                numerical_two_layer,
                analytic_two_layer,
                app_two_layer_num,
                app_two_layer_ana,
                two_layer_seconds,
            ),
        },
    }


def pseudo_coordinates(
    a: np.ndarray, b: np.ndarray, m: np.ndarray, n: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    pseudo_x = 0.25 * (a[:, 0] + b[:, 0] + m[:, 0] + n[:, 0])
    n_level = np.maximum(
        1.0, np.round(np.abs(m[:, 0] - b[:, 0]) / STATION_SEPARATION_M)
    )
    pseudo_z = -0.5 * n_level * STATION_SEPARATION_M
    return pseudo_x, pseudo_z


def plot_convergence(metrics: list[ErrorMetrics]) -> Path:
    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    for case_name, marker in [("homogeneous", "o"), ("two_layer", "s")]:
        rows = [m for m in metrics if m.case == case_name]
        rows = sorted(rows, key=lambda x: x.dh_min_m)
        dh = np.array([m.dh_min_m for m in rows])
        med = 100.0 * np.array([m.app_rho_rel_median for m in rows])
        p95 = 100.0 * np.array([m.app_rho_rel_p95 for m in rows])
        ax.loglog(dh, med, marker=marker, lw=1.7, label=f"{case_name} median")
        ax.loglog(dh, p95, marker=marker, lw=1.7, ls="--", label=f"{case_name} p95")

    ax.invert_xaxis()
    ax.grid(True, which="both", alpha=0.3)
    ax.set_xlabel("minimum cell size near electrodes dh_min (m)")
    ax.set_ylabel("relative error in apparent resistivity (%)")
    ax.set_title("Finite-volume convergence against analytic responses")
    ax.legend(ncol=2)
    fig.tight_layout()
    path = OUT_DIR / "figure_01_convergence.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_voltage_scatter(result: dict, case_name: str, title: str, filename: str) -> Path:
    case = result[case_name]
    ana = case["analytic_voltage"]
    num = case["numerical_voltage"]
    rel = 100.0 * relative_error(num, ana)

    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.8))
    ax = axes[0]
    vmax = max(np.max(np.abs(ana)), np.max(np.abs(num)))
    ax.plot([-vmax, vmax], [-vmax, vmax], "k-", lw=1.0, label="1:1")
    sc = ax.scatter(ana, num, c=rel, cmap="viridis", s=38, edgecolor="k", lw=0.25)
    ax.set_xlabel("analytic voltage (V/A)")
    ax.set_ylabel("finite-volume voltage (V/A)")
    ax.set_title(title)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label("relative error (%)")

    ax = axes[1]
    ax.plot(np.arange(rel.size), rel, "o-", ms=3.5, lw=1.1)
    ax.grid(True, alpha=0.25)
    ax.set_xlabel("datum index")
    ax.set_ylabel("relative error (%)")
    ax.set_title(
        f"median={np.median(rel):.3f}%, p95={np.percentile(rel,95):.3f}%"
    )
    fig.tight_layout()
    path = OUT_DIR / filename
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_pseudosection(result: dict, case_name: str, title: str, filename: str) -> Path:
    a, b, m, n = result["abmn"]
    pseudo_x, pseudo_z = pseudo_coordinates(a, b, m, n)
    case = result[case_name]
    rho_num = case["numerical_app_rho"]
    rho_ana = case["analytic_app_rho"]
    rel = 100.0 * relative_error(rho_num, rho_ana)

    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.6), sharex=True, sharey=True)
    vmin = float(np.percentile(np.r_[rho_num, rho_ana], 2))
    vmax = float(np.percentile(np.r_[rho_num, rho_ana], 98))
    norm = LogNorm(vmin=max(vmin, 1e-6), vmax=max(vmax, vmin * 1.1))

    panels = [
        (rho_ana, "analytic apparent rho", "ohm m", norm, "turbo"),
        (rho_num, "finite-volume apparent rho", "ohm m", norm, "turbo"),
        (rel, "relative error", "%", None, "magma"),
    ]
    for ax, (values, panel_title, label, local_norm, cmap) in zip(axes, panels):
        sc = ax.scatter(
            pseudo_x,
            pseudo_z,
            c=values,
            s=75,
            cmap=cmap,
            norm=local_norm,
            edgecolor="k",
            lw=0.25,
        )
        ax.set_title(panel_title)
        ax.grid(True, alpha=0.22)
        ax.set_xlabel("x (m)")
        cbar = fig.colorbar(sc, ax=ax)
        cbar.set_label(label)
    axes[0].set_ylabel("pseudo-depth (m)")
    fig.suptitle(title)
    fig.tight_layout()
    path = OUT_DIR / filename
    fig.savefig(path)
    plt.close(fig)
    return path


def run_two_layer_grid_search(final_result: dict) -> dict:
    a, b, m, n = final_result["abmn"]
    geom = final_result["geom"]
    observed = final_result["two_layer"]["numerical_app_rho"]

    h_grid = np.arange(180.0, 421.0, 5.0)
    if RHO_LAYER2_OHM_M < RHO_LAYER1_OHM_M:
        rho2_grid = np.arange(8.0, 81.0, 1.0)
    else:
        rho2_grid = np.arange(300.0, 801.0, 10.0)
    objective = np.empty((h_grid.size, rho2_grid.size), dtype=float)

    log_obs = np.log10(np.clip(observed, 1e-12, None))
    for i, h in enumerate(h_grid):
        for j, rho2 in enumerate(rho2_grid):
            pred_voltage = two_layer_voltage(
                a,
                b,
                m,
                n,
                rho1_ohm_m=RHO_LAYER1_OHM_M,
                rho2_ohm_m=float(rho2),
                thickness_m=float(h),
                n_terms=400,
            )
            pred_app_rho = apparent_resistivity(pred_voltage, geom)
            objective[i, j] = np.sqrt(
                np.mean((np.log10(np.clip(pred_app_rho, 1e-12, None)) - log_obs) ** 2)
            )

    best_i, best_j = np.unravel_index(np.argmin(objective), objective.shape)
    best_h = float(h_grid[best_i])
    best_rho2 = float(rho2_grid[best_j])
    best_obj = float(objective[best_i, best_j])

    fig, ax = plt.subplots(figsize=(6.3, 4.8))
    levels = np.linspace(float(np.min(objective)), float(np.percentile(objective, 90)), 18)
    cf = ax.contourf(rho2_grid, h_grid, objective, levels=levels, cmap="viridis")
    ax.contour(rho2_grid, h_grid, objective, levels=levels[::3], colors="k", lw=0.45, alpha=0.5)
    ax.plot(RHO_LAYER2_OHM_M, LAYER_THICKNESS_M, "r*", ms=12, label="true model")
    ax.plot(best_rho2, best_h, "wo", mec="k", ms=7, label="best analytic fit to FV data")
    ax.set_xlabel("lower-layer resistivity rho2 (ohm m)")
    ax.set_ylabel("upper-layer thickness h (m)")
    ax.set_title("Two-layer inverse check: analytic grid-search fit")
    ax.legend(loc="best")
    cbar = fig.colorbar(cf, ax=ax)
    cbar.set_label("RMS log10 apparent-rho misfit")
    fig.tight_layout()
    path = OUT_DIR / "figure_05_two_layer_gridsearch_inversion.png"
    fig.savefig(path)
    plt.close(fig)

    np.savez(
        OUT_DIR / "two_layer_gridsearch_inversion.npz",
        h_grid=h_grid,
        rho2_grid=rho2_grid,
        objective=objective,
        best_h=best_h,
        best_rho2=best_rho2,
        best_objective=best_obj,
    )

    return {
        "best_h_m": best_h,
        "best_rho2_ohm_m": best_rho2,
        "best_objective_rms_log10": best_obj,
        "true_h_m": LAYER_THICKNESS_M,
        "true_rho2_ohm_m": RHO_LAYER2_OHM_M,
        "figure": str(path),
    }


def save_metrics(metrics: list[ErrorMetrics], inversion_result: dict, figures: list[Path]) -> None:
    rows = [asdict(m) for m in metrics]
    json_payload = {
        "description": "3-D DC finite-volume validation against analytic half-space and two-layer responses.",
        "model_parameters": {
            "rho_homogeneous_ohm_m": RHO_HOMOGENEOUS_OHM_M,
            "rho_layer1_ohm_m": RHO_LAYER1_OHM_M,
            "rho_layer2_ohm_m": RHO_LAYER2_OHM_M,
            "layer_thickness_m": LAYER_THICKNESS_M,
            "station_separation_m": STATION_SEPARATION_M,
            "num_rx_per_src": NUM_RX_PER_SRC,
            "line_start_x_m": LINE_START_X_M,
            "line_end_x_m": LINE_END_X_M,
            "domain_widths_m": [
                DOMAIN_WIDTH_X_M,
                DOMAIN_WIDTH_Y_M,
                DOMAIN_WIDTH_Z_M,
            ],
            "image_series_terms": IMAGE_SERIES_TERMS,
        },
        "tolerances": TOLERANCES,
        "metrics": rows,
        "inversion_check": inversion_result,
        "figures": [str(p) for p in figures],
    }
    (OUT_DIR / "validation_metrics.json").write_text(
        json.dumps(json_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    csv_path = OUT_DIR / "validation_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def print_summary(metrics: list[ErrorMetrics], inversion_result: dict) -> None:
    print("\n=== Analytic validation summary ===")
    for metric in metrics:
        status = "PASS" if metric.pass_tolerance else "FAIL"
        print(
            f"{status:4s} | {metric.case:11s} | dh={metric.dh_min_m:5.1f} m | "
            f"nC={metric.n_cells:6d} | nD={metric.n_data:3d} | "
            f"median={100*metric.app_rho_rel_median:6.3f}% | "
            f"p95={100*metric.app_rho_rel_p95:6.3f}% | "
            f"max={100*metric.app_rho_rel_max:6.3f}% | "
            f"corr={metric.corr_voltage:.8f}"
        )
    print("\n=== Two-layer inverse check ===")
    print(
        "best h = {best_h_m:.1f} m, best rho2 = {best_rho2_ohm_m:.1f} ohm m "
        "(true h = {true_h_m:.1f} m, true rho2 = {true_rho2_ohm_m:.1f} ohm m)".format(
            **inversion_result
        )
    )
    print(f"\nOutputs written to: {OUT_DIR.resolve()}")


def main() -> None:
    set_plot_style()
    warnings.filterwarnings("ignore", category=UserWarning)

    all_results = []
    all_metrics: list[ErrorMetrics] = []

    for dh in DH_LIST_M:
        print(f"\n[RUN] dh_min = {dh} m")
        result = run_for_resolution(dh)
        all_results.append(result)
        all_metrics.append(result["homogeneous"]["metrics"])
        all_metrics.append(result["two_layer"]["metrics"])

    final_result = all_results[-1]
    figures = [
        plot_convergence(all_metrics),
        plot_voltage_scatter(
            final_result,
            "homogeneous",
            "Homogeneous half-space voltage comparison",
            "figure_02_homogeneous_voltage_scatter.png",
        ),
        plot_pseudosection(
            final_result,
            "homogeneous",
            "Homogeneous half-space: apparent resistivity should be 100 ohm m",
            "figure_03_homogeneous_pseudosection.png",
        ),
        plot_pseudosection(
            final_result,
            "two_layer",
            "Two-layer half-space: semi-analytic vs finite-volume",
            "figure_04_two_layer_pseudosection.png",
        ),
    ]
    inversion_result = run_two_layer_grid_search(final_result)
    figures.append(Path(inversion_result["figure"]))

    save_metrics(all_metrics, inversion_result, figures)
    print_summary(all_metrics, inversion_result)


if __name__ == "__main__":
    main()
