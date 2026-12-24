"""Run one model or an inclusive range of the 64,000 DC forward problems."""

import argparse
import hashlib
import csv
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from discretize import TreeMesh
from discretize.utils import active_from_xyz
from simpeg import maps
from simpeg.electromagnetics.static import resistivity as dc
from simpeg.electromagnetics.static.utils import generate_dcip_sources_line

from models import FAMILIES, build_model

ENDPOINTS = [
    [-1000, 1000, 0, 0],
    [-600, -600, -1000, 1000],
    [-300, -300, -1000, 1000],
    [0, 0, -1000, 1000],
    [300, 300, -1000, 1000],
    [600, 600, -1000, 1000],
]


def case(index):
    """Return topography, structure, model ID and seed for a one-based index."""
    if not 1 <= index <= 64000:
        raise ValueError("Expected a model index between 1 and 64000")
    group, replicate = divmod(index - 1, 1000)
    terrain, kind = divmod(group, len(FAMILIES))
    tid, family = f"T{terrain+1:02d}", FAMILIES[kind]
    suffix = f"{tid}_{family}_{replicate+1:04d}"
    # The final J2 catalog kept the original J catalog's random streams.
    key = f"joint64k_fixed8_v1/J_{suffix}"
    seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little")
    return tid, family, f"J2_{suffix}", seed


def window(u, half_width, smoothing):
    return (
        np.arctan((u + half_width) / smoothing) - np.arctan((u - half_width) / smoothing)
    ) / np.pi


def elevation(terrain_id, x, y):
    x, y = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
    if terrain_id == "T01":
        # Preserve the expression and numerical operation order of the paper.
        return 410.0 + 140.0 / np.pi * (
            np.arctan((x - 500 * np.sin(np.pi * y / 2800) - 400) / 200)
            - np.arctan((x - 500 * np.sin(np.pi * y / 2800) + 400) / 200)
        )
    if terrain_id == "T02":
        return 410 - 140 * window(x + 180, 650, 300)
    if terrain_id == "T03":
        return 310 + 140 * window((x + y) / np.sqrt(2) - 120, 450, 250)
    if terrain_id == "T04":
        return 310 + 170 * window(x - 180, 650, 300) * window(y + 120, 650, 300)
    if terrain_id == "T05":
        return 410 - 160 * window(x + 150, 800, 300) * window(y - 150, 700, 300)
    if terrain_id == "T06":
        return np.full_like(np.broadcast_arrays(x, y)[0], 350.0, dtype=float)
    if terrain_id == "T07":
        return 350 + 50 / np.pi * (np.arctan((x + 450) / 220) + np.arctan((x - 450) / 220))
    if terrain_id == "T08":
        return (
            350
            + 65 * window(x - 600 - 180 * np.sin(np.pi * y / 2500), 420, 260)
            - 60 * window(x + 550 + 160 * np.sin(np.pi * y / 2400), 500, 280)
            + 25 * window(y - 300, 600, 350)
        )
    raise ValueError(f"Unknown terrain {terrain_id}")


def cloud(terrain_id):
    x, y = np.meshgrid(np.linspace(-2100, 2100, 141), np.linspace(-2100, 2100, 141))
    return np.column_stack(
        (x.ravel(order="F"), y.ravel(order="F"), elevation(terrain_id, x, y).ravel(order="F"))
    )


def survey_on_mesh(tid, sources):
    """Use the original electrode positions at mesh faces.

    Nominal stations can be equidistant from several cell centers. Reading
    the actual coordinates keeps the choice independent of library versions.
    """
    with Path(__file__).with_name("electrodes.csv").open(newline="") as stream:
        locations = {
            (int(r["nominal_x_m"]), int(r["nominal_y_m"])): [
                float(r[key]) for key in ("x_m", "y_m", "z_m")
            ]
            for r in csv.DictReader(stream)
            if r["topography"] == tid
        }

    def station(xyz):
        x, y, _ = np.asarray(xyz).reshape(3)
        return np.asarray(locations[x, y])

    draped = []
    for src in sources:
        receivers = [
            dc.receivers.Dipole(
                np.vstack([station(m) for m in rx.locations_m]),
                np.vstack([station(n) for n in rx.locations_n]),
                data_type="volt",
            )
            for rx in src.receiver_list
        ]
        draped.append(
            dc.sources.Dipole(
                receivers, station(src.location_a), station(src.location_b), current=1.0
            )
        )
    return dc.Survey(draped)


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


def build_lineID_from_source_tags(survey, source_line_tags):
    line_ids = []
    for src, tag in zip(survey.source_list, source_line_tags):
        n_src = 0
        for rx in src.receiver_list:
            M = np.atleast_2d(rx.locations_m)
            n_src += M.shape[0]
        line_ids.extend([tag] * n_src)
    return np.asarray(line_ids, dtype=int)


def geometry(tid):
    """Build one 25 m octree and six dipole-dipole lines for this topography."""
    topo = cloud(tid)
    sources, tags = [], []
    for i, end in enumerate(ENDPOINTS, 1):
        group = generate_dcip_sources_line(
            "dipole-dipole", "volt", "3D", np.array(end, dtype=float), topo, 8, 100.0
        )
        sources.extend(group)
        tags.extend([i] * len(group))
    survey = dc.survey.Survey(sources)
    nominal_electrodes = survey.unique_electrode_locations.copy()
    # Round cell counts to powers of two (256 x 256 x 128).
    dh = 25.0
    n = [2 ** int(np.round(np.log2(w / dh))) for w in (6400.0, 6400.0, 3600.0)]
    mesh = TreeMesh([[(dh, k)] for k in n], x0="CCN", diagonal_balance=True)
    mesh.origin = mesh.origin + np.array([0, 0, float(topo[:, 2].max()) + 2 * dh])
    mesh.refine_surface(
        topo[np.linalg.norm(topo[:, :2], axis=1) < 1600],
        level=-2,
        padding_cells_by_level=[0, 3, 3],
        finalize=False,
    )
    mesh.refine_points(
        nominal_electrodes, level=-1, padding_cells_by_level=[6, 6, 4], finalize=False
    )
    mesh.finalize()
    active = active_from_xyz(mesh, topo)
    survey = survey_on_mesh(tid, sources)
    if survey.nD != 696:
        raise RuntimeError(f"Expected 696 observations, got {survey.nD}")
    abmn = np.column_stack(collect_ABMN(survey))
    if not np.all(np.isfinite(abmn)):
        raise RuntimeError("Invalid electrode coordinates")
    line_ids = build_lineID_from_source_tags(survey, tags)
    return dict(
        mesh=mesh,
        active=active,
        cc=mesh.cell_centers[active],
        topo=topo,
        topo_fn=lambda x, y: elevation(tid, x, y),
        survey=survey,
        abmn=abmn,
        line_ids=line_ids,
    )


def write_npz(path, **arrays):
    """Publish only complete files if a run is interrupted."""
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        with temp.open("wb") as stream:
            np.savez(stream, **arrays)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def run(start, end, output):
    current = None
    for index in range(start, end + 1):
        tid, family, name, seed = case(index)
        folder = output / tid
        path = folder / (name + ".npz")
        if tid != current:
            folder.mkdir(parents=True, exist_ok=True)
            g = geometry(tid)
            mesh, active = g["mesh"], g["active"]
            sim = dc.simulation.Simulation3DNodal(
                mesh, survey=g["survey"], sigmaMap=maps.InjectActiveCells(mesh, active, 1e-8)
            )
            geo = dict(
                cc_active_xyz=g["cc"],
                cell_volumes_active=mesh.cell_volumes[active],
                ABMN_solver_xyz=g["abmn"],
                lineID=g["line_ids"],
                topo_xyz=g["topo"],
            )
            shared = folder / "geometry.npz"
            if shared.exists():
                with np.load(shared) as saved:
                    if any(not np.array_equal(saved[k], v) for k, v in geo.items()):
                        raise ValueError(
                            f"Different mesh or survey in {shared}. Choose a new output folder."
                        )
            else:
                write_npz(shared, **geo)
            current = tid
        if path.exists():
            continue
        rng = np.random.default_rng(seed)
        sigma, bg = build_model(rng, g["cc"], g["topo_fn"], family)
        if not np.all(np.isfinite(sigma) & (sigma > 0)):
            raise ValueError(f"Invalid conductivity for {name}")
        try:
            voltage = sim.dpred(sigma)
        finally:
            if getattr(sim, "Ainv", None) is not None:
                sim.Ainv.clean()
                sim.Ainv = None
        if voltage.shape != (696,) or not np.all(np.isfinite(voltage)):
            raise ValueError(f"Invalid response for {name}")
        write_npz(
            path,
            seed=np.uint64(seed),
            conductivity_active=sigma.astype(np.float32),
            background_conductivity_active=bg.astype(np.float32),
            dpred_con=voltage.astype(np.float32),
        )
        print(f"[{index}/{end}] {path}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, default=1, help="First model (default 1)")
    parser.add_argument(
        "--end", type=int, help="Last model, inclusive (default: same as --start)"
    )
    parser.add_argument("--output", type=Path, default=Path("data/random64000"))
    args = parser.parse_args()
    end = args.start if args.end is None else args.end
    if not 1 <= args.start <= end <= 64000:
        parser.error("Expected 1 <= start <= end <= 64000")
    run(args.start, end, args.output)
