# %%
# ======================================================
# 3D DC Resistivity Forward (TreeMesh) - Correct & Stable
# - Coarse-ish mesh but accurate (electrode near-field handled)
# - Drape without horizontal snapping to avoid degenerate AB/MN
# - Local refinement only, far-field coarse
# ======================================================

# SimPEG functionality
from simpeg import maps, data
from simpeg.utils import model_builder
from simpeg.utils.io_utils.io_utils_electromagnetics import write_dcip_xyz
from simpeg.electromagnetics.static import resistivity as dc
from simpeg.electromagnetics.static.utils.static_utils import (
    generate_dcip_sources_line,
    pseudo_locations,
    plot_pseudosection,
    apparent_resistivity_from_voltage,
    convert_survey_3d_to_2d_lines,
)

try:
    import plotly
    from simpeg.electromagnetics.static.utils.static_utils import plot_3d_pseudosection
    from IPython.core.display import display, HTML
    has_plotly = True
except ImportError:
    has_plotly = False
    pass

# discretize functionality
from discretize import TreeMesh
from discretize.utils import mkvc, active_from_xyz

# Common Python functionality
import os
import json
import time
import numpy as np
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

mpl.rcParams.update({"font.size": 14})

# 调试开关（True 会画 topography / survey 点位等重图）
PLOT_DEBUG = False


# %%
# ======================================================
# [CONFIG] output + dataset size
# ======================================================
N_MODELS = int(os.environ.get("DC3D_N_MODELS", "3000"))
OUT_ROOT = Path(os.environ.get("DC3D_OUTPUT_ROOT", "./outputs/constant_background_3000"))
OVERWRITE = os.environ.get("DC3D_OVERWRITE", "0").strip().lower() in {"1", "true", "yes"}

OUT_ROOT.mkdir(exist_ok=True, parents=True)

if (not OVERWRITE) and any(OUT_ROOT.glob("model_*")):
    raise RuntimeError(
        f"[SAFETY] {OUT_ROOT} already contains model_* folders. "
        f"To avoid mixing old/new surveys, set OVERWRITE=True or change OUT_ROOT."
    )

print("OUT_ROOT:", OUT_ROOT.resolve())


# %%
# ======================================================
# Generate topography
# ======================================================
x_topo, y_topo = np.meshgrid(
    np.linspace(-2100, 2100, 141),
    np.linspace(-2100, 2100, 141)
)

z_topo = 410.0 + 140.0 * (1 / np.pi) * (
    np.arctan((x_topo - 500 * np.sin(np.pi * y_topo / 2800) - 400.0) / 200.0)
    - np.arctan((x_topo - 500 * np.sin(np.pi * y_topo / 2800) + 400.0) / 200.0)
)

# Turn into a (N,3) topo cloud
x_topo, y_topo, z_topo = mkvc(x_topo), mkvc(y_topo), mkvc(z_topo)
topo_xyz = np.c_[mkvc(x_topo), mkvc(y_topo), mkvc(z_topo)]


def topo_z(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    return 410.0 + 140.0 * (1 / np.pi) * (
        np.arctan((x - 500 * np.sin(np.pi * y / 2800) - 400.0) / 200.0)
        - np.arctan((x - 500 * np.sin(np.pi * y / 2800) + 400.0) / 200.0)
    )


# topo 固定：存一次
np.savetxt(OUT_ROOT / "topo_xyz.txt", topo_xyz, fmt="%.4e")
print("[SAVE] topo_xyz.txt:", topo_xyz.shape)

if PLOT_DEBUG:
    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_axes([0.1, 0.1, 0.8, 0.8], projection="3d")
    ax.scatter3D(topo_xyz[:, 0], topo_xyz[:, 1], topo_xyz[:, 2], s=0.25)
    ax.set_xlabel("X (m)", labelpad=10)
    ax.set_ylabel("Y (m)", labelpad=10)
    ax.set_zlabel("Z (m)", labelpad=10)
    ax.set_title("Topography", fontsize=16)
    ax.view_init(elev=45.0, azim=-125)
    plt.show()


# %%
# ======================================================
# Build survey (3D, dipole-dipole)
# ======================================================
survey_type = "dipole-dipole"
data_type = "volt"
dimension_type = "3D"

end_locations_list = [
    np.r_[-1000.0, 1000.0, 0.0, 0.0],
    np.r_[-600.0, -600.0, -1000.0, 1000.0],
    np.r_[-300.0, -300.0, -1000.0, 1000.0],
    np.r_[0.0, 0.0, -1000.0, 1000.0],
    np.r_[300.0, 300.0, -1000.0, 1000.0],
    np.r_[600.0, 600.0, -1000.0, 1000.0],
]  # [x0, x1, y0, y1]

station_separation = 100.0
num_rx_per_src = 8

source_list = []
source_line_tags = []  # 每个 source 对应的 lineID (1..n_lines)

for ii in range(len(end_locations_list)):
    srcs = generate_dcip_sources_line(
        survey_type,
        data_type,
        dimension_type,
        end_locations_list[ii],
        topo_xyz,
        num_rx_per_src,
        station_separation,
    )
    source_list += srcs
    source_line_tags += [ii + 1] * len(srcs)

survey = dc.survey.Survey(source_list)
unique_locations = survey.unique_electrode_locations  # drape 前（用于 refine）

print("survey.nD =", int(survey.nD))
print("n_sources =", len(survey.source_list))
print("n_electrodes0 =", unique_locations.shape[0])


# %%
# ======================================================
# Mesh (Correct + still relatively light)
# ======================================================
dh_min = 25.0  # ✅保持不改
dom_width_x = 6400.0
dom_width_y = 6400.0
dom_width_z = 3600.0  # ✅稍深一点更稳（边界影响更小）

nbcx = 2 ** int(np.round(np.log(dom_width_x / dh_min) / np.log(2.0)))
nbcy = 2 ** int(np.round(np.log(dom_width_y / dh_min) / np.log(2.0)))
nbcz = 2 ** int(np.round(np.log(dom_width_z / dh_min) / np.log(2.0)))

hx = [(dh_min, nbcx)]
hy = [(dh_min, nbcy)]
hz = [(dh_min, nbcz)]

mesh = TreeMesh([hx, hy, hz], x0="CCN", diagonal_balance=True)
mesh.origin = mesh.origin + np.r_[0.0, 0.0, float(z_topo.max()) + 2.0 * dh_min]

k = np.sqrt(np.sum(topo_xyz[:, 0:2] ** 2, axis=1)) < 1600
mesh.refine_surface(
    topo_xyz[k, :],
    level=-2,
    padding_cells_by_level=[0, 3, 3],
    finalize=False,
)

mesh.refine_points(
    unique_locations,
    level=-1,
    padding_cells_by_level=[6, 6, 4],
    finalize=False,
)

mesh.finalize()

active_cells = active_from_xyz(mesh, topo_xyz)
n_active = int(np.sum(active_cells))

print("mesh.nC =", int(mesh.nC))
print("n_active =", n_active)
print("dh_min (m) =", dh_min)


# %%
# ======================================================
# Drape + sanitize (critical)
# ======================================================
def sanitize_survey_remove_degenerate_dipoles(survey, source_line_tags, tol=1e-3):
    new_sources = []
    new_tags = []
    drop_src = 0
    drop_pairs = 0

    for src, tag in zip(survey.source_list, source_line_tags):
        A = np.asarray(src.location_a, dtype=float).reshape(-1)
        B = np.asarray(src.location_b, dtype=float).reshape(-1)

        if np.linalg.norm(A - B) <= tol:
            drop_src += 1
            continue

        rx_new_list = []
        for rx in src.receiver_list:
            M = np.atleast_2d(np.asarray(rx.locations_m, dtype=float))
            N = np.atleast_2d(np.asarray(rx.locations_n, dtype=float))
            dMN = np.linalg.norm(M - N, axis=1)
            keep = dMN > tol
            drop_pairs += int(np.sum(~keep))

            if np.any(keep):
                rx_new = dc.receivers.Dipole(M[keep], N[keep], data_type=rx.data_type)
                rx_new_list.append(rx_new)

        if len(rx_new_list) == 0:
            continue

        src_new = dc.sources.Dipole(rx_new_list, A, B)
        new_sources.append(src_new)
        new_tags.append(tag)

    new_survey = dc.survey.Survey(new_sources)
    stats = {
        "drop_src_AB_small": drop_src,
        "drop_rx_pairs_MN_small": drop_pairs,
    }
    return new_survey, new_tags, stats


def collect_ABMN(survey):
    A_all, B_all, M_all, N_all = [], [], [], []

    for src in survey.source_list:
        A = np.atleast_2d(src.location_a)
        B = np.atleast_2d(src.location_b)

        for rx in src.receiver_list:
            M = np.atleast_2d(rx.locations_m)
            N = np.atleast_2d(rx.locations_n)
            n = M.shape[0]
            A_all.append(np.repeat(A, n, axis=0))
            B_all.append(np.repeat(B, n, axis=0))
            M_all.append(M)
            N_all.append(N)

    return np.vstack(A_all), np.vstack(B_all), np.vstack(M_all), np.vstack(N_all)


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

survey, source_line_tags, stats = sanitize_survey_remove_degenerate_dipoles(
    survey, source_line_tags, tol=1e-3
)

print(
    "[SANITIZE]",
    stats,
    "=> new nD =",
    int(survey.nD),
    "new n_sources =",
    len(survey.source_list),
)

A, B, M, N = collect_ABMN(survey)
AB = np.linalg.norm(A - B, axis=1)
MN = np.linalg.norm(M - N, axis=1)
thr = 1e-3

print("AB < thr count:", int(np.sum(AB < thr)), "/", AB.size, " | AB min:", float(AB.min()))
print("MN < thr count:", int(np.sum(MN < thr)), "/", MN.size, " | MN min:", float(MN.min()))


# %%
# ======================================================
# Maps + Simulations (build AFTER drape+sanitize!)
# ======================================================
air_conductivity = 1e-8
background_conductivity = 1e-2

conductivity_map = maps.InjectActiveCells(mesh, active_cells, air_conductivity)

air_resistivity = 1.0 / air_conductivity
log_rho_to_rho = maps.ExpMap(nP=n_active)
log_resistivity_map = maps.InjectActiveCells(mesh, active_cells, air_resistivity) * log_rho_to_rho

plotting_map = maps.InjectActiveCells(mesh, active_cells, np.nan)

simulation_con = dc.simulation.Simulation3DNodal(
    mesh,
    survey=survey,
    sigmaMap=conductivity_map,
)

simulation_res = dc.simulation.Simulation3DNodal(
    mesh,
    survey=survey,
    rhoMap=log_resistivity_map,
)

print("[SIM] ready. survey.nD =", int(survey.nD))


# %%
# ======================================================
# Save geometry (electrodes + active centers + mask)
# ======================================================
elec_xyz = survey.unique_electrode_locations
np.savetxt(OUT_ROOT / "electrodes_xyz.txt", elec_xyz, fmt="%.6e")
print("[SAVE] electrodes_xyz.txt:", elec_xyz.shape)

cc_active = mesh.cell_centers[active_cells, :]
np.save(OUT_ROOT / "cc_active_xyz.npy", cc_active.astype(np.float32))
print("[SAVE] cc_active_xyz.npy:", cc_active.shape)

np.save(OUT_ROOT / "active_cells.npy", active_cells.astype(np.uint8))
print("[SAVE] active_cells.npy:", active_cells.shape, "n_active =", int(active_cells.sum()))


# %%
# ======================================================
# Build lineID / 2D lines for plotting & alignment
# ======================================================
def build_lineID_from_source_tags(survey, source_line_tags):
    line_ids = []
    for src, tag in zip(survey.source_list, source_line_tags):
        n_src = 0
        for rx in src.receiver_list:
            M = np.atleast_2d(rx.locations_m)
            n_src += M.shape[0]
        line_ids.extend([tag] * n_src)
    return np.asarray(line_ids, dtype=int)


lineID = build_lineID_from_source_tags(survey, source_line_tags)
assert lineID.size == survey.nD, (lineID.size, survey.nD)

survey_2d_list, index_list = convert_survey_3d_to_2d_lines(
    survey,
    lineID,
    data_type="volt",
    output_indexing=True,
)

np.save(OUT_ROOT / "lineID.npy", lineID.astype(int))
np.save(OUT_ROOT / "source_line_tags.npy", np.array(source_line_tags, dtype=int))

(OUT_ROOT / "index_list.json").write_text(
    json.dumps([[int(x) for x in ind] for ind in index_list]),
    encoding="utf-8",
)

survey_meta = {
    "survey_type": survey_type,
    "data_type": data_type,
    "dimension_type": dimension_type,
    "station_separation": float(station_separation),
    "num_rx_per_src": int(num_rx_per_src),
    "end_locations_list": [arr.tolist() for arr in end_locations_list],
    "nD": int(survey.nD),
    "n_sources": int(len(survey.source_list)),
    "dh_min": float(dh_min),
    "mesh_nC": int(mesh.nC),
    "n_active": int(n_active),
}

(OUT_ROOT / "survey_meta.json").write_text(
    json.dumps(survey_meta, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

print("[SAVE] lineID.npy, index_list.json, survey_meta.json")


# %%
# ======================================================
# Random model builder (异常体随机成 1-3 个球) —— 仅必要修改：极大对比
# ======================================================
def build_random_conductivity_model(
    rng,
    cc_active,
    background_conductivity,
    topo_z_func,
    xy_min=-1000.0,
    xy_max=1000.0,
    r_min=100.0,
    r_max=300.0,
    max_depth=700.0,
    rho_min=10.0,
    rho_max=1000.0,
    max_tries=200,
):
    """
    Returns:
        conductivity_model (n_active,)
        resistivity_model (n_active,)
        log_resistivity_model (n_active,)  # ln(rho)
        spheres_meta (list)                # 长度=1~3

    MOD (only necessary):
    - low rho: [0.3, 3] ohm-m (log-uniform)
    - high rho: [1e5, 1e7] ohm-m (log-uniform)
    """
    n_active = cc_active.shape[0]
    conductivity_model = background_conductivity * np.ones(n_active, dtype=float)

    Y_SLICE = 0.0
    MIN_HIT = 5
    n_spheres = int(rng.integers(1, 4))  # {1,2,3}

    types = []
    if n_spheres == 1:
        types = ["low"] if rng.random() < 0.5 else ["high"]
    else:
        types = ["low", "high"]
        while len(types) < n_spheres:
            types.append("low" if rng.random() < 0.5 else "high")
        rng.shuffle(types)

    # --- 仅必要：定义极大对比的 rho 范围（log-uniform 更利于学习） ---
    RHO_LOW_MIN, RHO_LOW_MAX = 0.3, 3.0
    RHO_HIGH_MIN, RHO_HIGH_MAX = 1e5, 1e7

    spheres = []
    centers = []
    radii = []

    for t in types:
        placed = False

        for _try in range(max_tries):
            r = float(rng.uniform(r_min, r_max))
            x = float(rng.uniform(xy_min + r, xy_max - r))
            y = float(Y_SLICE)
            z_surf = float(topo_z_func(x, y))

            d_min = r + 10.0
            if d_min >= max_depth:
                continue

            depth = float(rng.uniform(d_min, max_depth))
            z = z_surf - depth

            if centers:
                c = np.array([x, y, z], dtype=float)
                dist = np.linalg.norm(np.asarray(centers) - c, axis=1)
                if np.any(dist < 0.7 * (np.asarray(radii) + r)):
                    continue

            # --------- 仅必要修改：rho 的采样（极大对比，log-uniform） ----------
            if t == "low":
                log_rho = float(rng.uniform(np.log10(RHO_LOW_MIN), np.log10(RHO_LOW_MAX)))
                rho = 10.0 ** log_rho
            else:
                log_rho = float(rng.uniform(np.log10(RHO_HIGH_MIN), np.log10(RHO_HIGH_MAX)))
                rho = 10.0 ** log_rho

            sigma = 1.0 / float(rho)
            # ---------------------------------------------------------------

            ind = model_builder.get_indices_sphere(np.r_[x, y, z], r, cc_active)
            n_hit = int(np.sum(ind))

            if n_hit < MIN_HIT:
                continue

            conductivity_model[ind] = float(sigma)
            centers.append([x, y, z])
            radii.append(r)

            spheres.append({
                "center_xyz": [float(x), float(y), float(z)],
                "radius_m": float(r),
                "rho_ohm_m": float(rho),
                "sigma_S_m": float(sigma),
                "depth_below_surface_m": float(topo_z_func(x, y) - z),
                "n_hit_cells": n_hit,
                "contrast_log10_sigma_over_bg": float(np.log10(float(sigma) / background_conductivity)),
            })

            placed = True
            break

        if not placed:
            r = float(r_min)
            x = float(rng.uniform(xy_min + r, xy_max - r))
            y = float(Y_SLICE)
            z = float(topo_z_func(x, y) - 0.5 * max_depth)

            if t == "low":
                log_rho = float(rng.uniform(np.log10(RHO_LOW_MIN), np.log10(RHO_LOW_MAX)))
                rho = 10.0 ** log_rho
            else:
                log_rho = float(rng.uniform(np.log10(RHO_HIGH_MIN), np.log10(RHO_HIGH_MAX)))
                rho = 10.0 ** log_rho

            sigma = 1.0 / float(rho)
            ind = model_builder.get_indices_sphere(np.r_[x, y, z], r, cc_active)
            n_hit = int(np.sum(ind))

            if n_hit > 0:
                conductivity_model[ind] = float(sigma)
                spheres.append({
                    "center_xyz": [float(x), float(y), float(z)],
                    "radius_m": float(r),
                    "rho_ohm_m": float(rho),
                    "sigma_S_m": float(sigma),
                    "depth_below_surface_m": float(topo_z_func(x, y) - z),
                    "n_hit_cells": n_hit,
                    "forced_fallback": True,
                    "contrast_log10_sigma_over_bg": float(np.log10(float(sigma) / background_conductivity)),
                })

    resistivity_model = 1.0 / conductivity_model
    log_resistivity_model = np.log(resistivity_model)

    return conductivity_model, resistivity_model, log_resistivity_model, spheres


# %%
# ======================================================
# Generate dataset
# ======================================================
rng = np.random.default_rng(seed=20260122)
CHECK_EVERY = 200
manifest_path = OUT_ROOT / "manifest.jsonl"

t0 = time.time()

with open(manifest_path, "w", encoding="utf-8") as mf:
    for i in range(1, N_MODELS + 1):
        model_dir = OUT_ROOT / f"model_{i:04d}"
        model_dir.mkdir(exist_ok=True, parents=True)

        conductivity_model, resistivity_model, log_resistivity_model, spheres_meta = build_random_conductivity_model(
            rng=rng,
            cc_active=cc_active,
            background_conductivity=background_conductivity,
            topo_z_func=topo_z,
            xy_min=-1000.0,
            xy_max=1000.0,
            r_min=60.0,
            r_max=420.0,
            max_depth=700.0,
            rho_min=10.0,
            rho_max=1000.0,
        )

        dpred_con = simulation_con.dpred(conductivity_model)

        if i in (1, 2, 3, 10):
            absdp = np.abs(dpred_con.astype(np.float64))
            zfrac = float(np.mean(absdp < 1e-15))
            p = np.percentile(absdp, [0, 0.1, 1, 5, 50, 95, 99])
            print(f"[QC model_{i:04d}] zero_frac(<1e-15)={zfrac:.4f} absdp percentiles={p}")

        if CHECK_EVERY and (i == 1 or i % CHECK_EVERY == 0):
            dpred_res = simulation_res.dpred(log_resistivity_model)
            max_abs_err = float(np.max(np.abs(dpred_con - dpred_res)))
        else:
            max_abs_err = None

        np.save(model_dir / "dpred_con.npy", dpred_con.astype(np.float32))
        np.save(model_dir / "resistivity_active.npy", resistivity_model.astype(np.float32))
        np.save(model_dir / "conductivity_active.npy", conductivity_model.astype(np.float32))
        np.save(model_dir / "log_resistivity_active.npy", log_resistivity_model.astype(np.float32))

        meta = {
            "model_id": f"model_{i:04d}",
            "n_active": int(n_active),
            "nD": int(survey.nD),
            "dh_min": float(dh_min),
            "survey_type": survey_type,
            "data_type": data_type,
            "dimension_type": dimension_type,
            "station_separation": float(station_separation),
            "num_rx_per_src": int(num_rx_per_src),
            "end_locations_list": [arr.tolist() for arr in end_locations_list],
            "shallow_constraint_max_depth_m": 700.0,
            "sphere_radius_range_m": [60.0, 420.0],
            # ✅仅必要：把 meta 里的范围描述同步为“极大对比”
            "sphere_rho_range_ohm_m": [0.3, 1.0e7],
            "spheres": spheres_meta,
            "max_abs_error_sigma_vs_logrho": max_abs_err,
        }

        (model_dir / "meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        mf.write(
            json.dumps(
                {
                    "model_id": meta["model_id"],
                    "path": str(model_dir.as_posix()),
                    "dpred_con": "dpred_con.npy",
                    "resistivity_active": "resistivity_active.npy",
                    "conductivity_active": "conductivity_active.npy",
                    "log_resistivity_active": "log_resistivity_active.npy",
                    "meta": "meta.json",
                },
                ensure_ascii=False,
            ) + "\n"
        )

        if i % 50 == 0:
            print(f"[{i:4d}/{N_MODELS}] saved -> {model_dir.name}")

dt = time.time() - t0

print(f"\nDONE. Dataset saved in: {OUT_ROOT.resolve()}")
print(f"Total time (s): {dt:.2f}")
print(f"manifest: {manifest_path.resolve()}")