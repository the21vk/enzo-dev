#!/usr/bin/env python3
"""
Convert a Pencil Code snapshot to Enzo (MHD-CT) initial conditions.

Enzo counterpart of pc2pp.py.  Instead of differencing A here and writing face
fields, this writes the vector potential on the cell edges where the CT scheme
keeps its electric field.  Enzo (ProblemType = 60, HydroMethod = 6) reads it
and builds the face-centred field with its own discrete curl (grid::MHD_Curl),
so the initial field satisfies Enzo's discrete div(B) = 0 to machine precision
on every grid and processor tile.

Usage:
  python pc2enzo.py --pc-dir /path/to/pencil/data --ivar 0 --out-dir ICs
  # optional: --hydro            also write Density / x,y,z-velocity
  #           --centering average  interpolate A to true edge positions
  #                                (matches Pencil's B much better, see below)

Then run Enzo from --out-dir with the parameters in pc2enzo_params.enzo merged
into your parameter file.

Edge placement (Enzo's centering, numpy order (z, y, x)):
  Ax[k, j, i] at (x_i,     y_{j-1/2}, z_{k-1/2}),  shape (Nz+1, Ny+1, Nx  )
  Ay[k, j, i] at (x_{i-1/2}, y_j,     z_{k-1/2}),  shape (Nz+1, Ny,   Nx+1)
  Az[k, j, i] at (x_{i-1/2}, y_{j-1/2}, z_k    ),  shape (Nz,   Ny+1, Nx+1)
The upper "+1" layer is the periodic copy of the first one.

--centering shift (default) puts Pencil's cell-centred value A[k,j,i] on the
edge with the same index, without interpolation.  That is what pc2pp.py does
for Athena++, so both codes start from the same discrete B (up to a constant:
pc2pp.py writes Delta A without dividing by dx).  But the two terms of each
curl component then sit half a cell apart in different directions (e.g. dAz/dy
at y+1/2 and dAy/dz at z+1/2 in Bx), so B is not Pencil's B at any one point.
For structures a few cells wide this is a large error (22% rms for 32^3 flux
rings).
--centering average interpolates A to the true edge positions instead, so
Enzo cell (i,j,k) is Pencil cell (i,j,k) and B agrees with Pencil's B to the
accuracy of Enzo's 2nd-order curl (7% rms for the same flux rings).
Either way, B = curl(A) is exactly divergence-free in the discrete sense.
"""

import argparse
import os
import sys

import numpy as np
import h5py


# --------------------------------------------------------------------------
# Core conversion (independent of the pencil module, so it can be tested)
# --------------------------------------------------------------------------

def edge_vector_potential(Ax, Ay, Az, centering="shift"):
    """Cell-centred periodic A, arrays shaped (nz, ny, nx) -> Enzo edge arrays.

    Returns (ex, ey, ez) with the periodic upper layer appended, shaped as in
    the module docstring.  For rank-2 data pass nz == 1; the z layers are then
    not padded (Enzo has a single z edge in 2D).
    """
    nz = Ax.shape[0]
    three_d = nz > 1

    if centering == "average":
        # Value at the lower edge of cell (i,j,k) = mean over the cells that
        # share it in the two transverse directions (previous cell = roll +1).
        def avg(a, axes):
            out = a.copy()
            for ax in axes:
                out = 0.5 * (out + np.roll(out, 1, axis=ax))
            return out
        Ax = avg(Ax, [1, 0] if three_d else [1])   # y, z
        Ay = avg(Ay, [2, 0] if three_d else [2])   # x, z
        Az = avg(Az, [2, 1])                       # x, y
    elif centering != "shift":
        raise ValueError("centering must be 'shift' or 'average'")

    zpad = (0, 1) if three_d else (0, 0)
    ex = np.pad(Ax, (zpad, (0, 1), (0, 0)), mode="wrap")
    ey = np.pad(Ay, (zpad, (0, 0), (0, 1)), mode="wrap")
    ez = np.pad(Az, ((0, 0), (0, 1), (0, 1)), mode="wrap")
    return ex, ey, ez


def curl_like_enzo(ex, ey, ez, dx, dy, dz, three_d=True):
    """Face-centred B exactly as grid::MHD_Curl(Method=0) computes it, on the
    active faces (arrays (z, y, x); in 2D a z axis of length 1).  Used here
    only for diagnostics."""
    idz = 1.0 / dz
    # Bx[k,j,i] (Nz, Ny, Nx+1) = dEz/dy - dEy/dz
    bx = (ez[:, 1:, :] - ez[:, :-1, :]) / dy
    if three_d:
        bx = bx - (ey[1:, :, :] - ey[:-1, :, :]) * idz
    # By (Nz, Ny+1, Nx) = dEx/dz - dEz/dx
    by = -(ez[:, :, 1:] - ez[:, :, :-1]) / dx
    if three_d:
        by = by + (ex[1:, :, :] - ex[:-1, :, :]) * idz
    # Bz (Nz+1, Ny, Nx) = dEy/dx - dEx/dy
    bz = (ey[:, :, 1:] - ey[:, :, :-1]) / dx - (ex[:, 1:, :] - ex[:, :-1, :]) / dy
    return bx, by, bz


def divergence(bx, by, bz, dx, dy, dz, three_d=True):
    d = (bx[:, :, 1:] - bx[:, :, :-1]) / dx + (by[:, 1:, :] - by[:, :-1, :]) / dy
    if three_d:
        d = d + (bz[1:] - bz[:-1]) / dz
    return d


def write_enzo_field(path, data, dataset_name):
    """Write one field in the layout Enzo's ReadFile() expects (the same as
    Enzo's `inits`): dataset named like the parameter-file string, shape
    (1, [nz,] ny, nx), attributes giving rank and dims in (x, y, z) order."""
    rank = data.ndim
    dims_xyz = list(data.shape[::-1])
    with h5py.File(path, "w") as f:
        d = f.create_dataset(dataset_name, data=data[None, ...].astype(np.float64))
        d.attrs["Component_Rank"] = np.int32(1)
        d.attrs["Component_Size"] = np.int32(data.size)
        d.attrs["Rank"] = np.int32(rank)
        d.attrs["Dimensions"] = np.array(dims_xyz, dtype=np.int32)
        d.attrs["TopGridDims"] = np.array(dims_xyz, dtype=np.int32)
        d.attrs["TopGridStart"] = np.zeros(rank, dtype=np.int32)
        d.attrs["TopGridEnd"] = np.array(dims_xyz, dtype=np.int32) - 1


def convert(Ax, Ay, Az, dx_pc, out_dir, enzo_domain=(1.0, 1.0, 1.0),
            centering="shift", hydro=None, prefix=""):
    """Write Enzo IC files from cell-centred A (each (nz, ny, nx)).

    dx_pc: Pencil cell widths (dx, dy, dz).
    hydro: optional dict with 'density' and 'velocity' (3 arrays) to write.
    Returns a dict of diagnostics.
    """
    nz, ny, nx = Ax.shape
    rank = 3 if nz > 1 else 2
    N = (nx, ny, nz)
    dx_en = tuple(enzo_domain[d] / N[d] for d in range(3))

    # Rescale A with the box so that B keeps its Pencil value:
    # B_enzo = Delta(A_enzo)/dx_enzo must equal Delta(A_pc)/dx_pc.
    r = [dx_en[d] / dx_pc[d] for d in range(rank)]
    if not np.allclose(r, r[0], rtol=1e-12):
        raise ValueError("Enzo/Pencil cell-size ratio differs between axes "
                         f"({r}); choose --enzo-domain proportional to the "
                         "Pencil box so lengths are rescaled isotropically.")
    scale = r[0]

    ex, ey, ez = edge_vector_potential(Ax * scale, Ay * scale, Az * scale,
                                       centering)
    if rank == 2:
        ex, ey, ez = ex[0], ey[0], ez[0]

    os.makedirs(out_dir, exist_ok=True)
    names = {}
    for comp, arr in zip("xyz", (ex, ey, ez)):
        name = f"{prefix}A{comp}.h5"
        write_enzo_field(os.path.join(out_dir, name), arr, name)
        names[f"A{comp}"] = name

    if hydro is not None:
        rho = hydro["density"]
        if rank == 2:
            rho = rho[0]
        name = f"{prefix}Density.h5"
        write_enzo_field(os.path.join(out_dir, name), rho, name)
        names["density"] = name
        for comp, v in zip("xyz", hydro["velocity"]):
            v = v[0] if rank == 2 else v
            name = f"{prefix}{comp}-velocity.h5"
            write_enzo_field(os.path.join(out_dir, name), v, name)
            names[f"v{comp}"] = name

    # Diagnostics with exactly Enzo's discrete curl and divergence.
    e3 = [a if a.ndim == 3 else a[None] for a in (ex, ey, ez)]
    bx, by, bz = curl_like_enzo(*e3, *dx_en, three_d=(rank == 3))
    div = divergence(bx, by, bz, *dx_en, three_d=(rank == 3))
    bmax = max(np.abs(bx).max(), np.abs(by).max(), np.abs(bz).max())
    diag = {
        "rank": rank, "dims": N, "scale_applied_to_A": scale,
        # |B| rms over the N^3 faces of each component (periodic copy dropped),
        # comparable with Pencil's brms.
        "B_rms": float(np.sqrt(
            np.mean(bx[:, :, :-1] ** 2) + np.mean(by[:, :-1, :] ** 2)
            + np.mean((bz[:-1] if rank == 3 else bz) ** 2))),
        "max_rel_divB": float(np.abs(div).max() * min(dx_en[:rank]) / bmax)
        if bmax > 0 else 0.0,
    }

    write_param_snippet(os.path.join(out_dir, f"{prefix}pc2enzo_params.enzo"),
                        names, N, rank, enzo_domain)
    return diag


def write_param_snippet(path, names, N, rank, enzo_domain):
    dims = " ".join(str(n) for n in N[:rank])
    right = " ".join(repr(float(x)) for x in enzo_domain[:rank])
    lines = [
        "# Generated by pc2enzo.py -- merge into your Enzo parameter file.",
        "# Run Enzo from the directory holding the .h5 files: the names below",
        "# are also the HDF5 dataset names Enzo opens.",
        "ProblemType             = 60",
        "HydroMethod             = 6       // MHD-CT",
        f"TopGridRank             = {rank}",
        f"TopGridDimensions       = {dims}",
        "DomainLeftEdge          = " + " ".join(["0.0"] * rank),
        f"DomainRightEdge         = {right}",
        "LeftFaceBoundaryCondition  = " + " ".join(["3"] * rank),
        "RightFaceBoundaryCondition = " + " ".join(["3"] * rank),
        f"TurbulenceSimulationVectorPotential1Name = {names['Ax']}",
        f"TurbulenceSimulationVectorPotential2Name = {names['Ay']}",
        f"TurbulenceSimulationVectorPotential3Name = {names['Az']}",
        "# Optional uniform field added to curl(A) (default 0):",
        "# TurbulenceSimulationInitialMagneticField = 0.0 0.0 0.0",
    ]
    if "density" in names:
        lines += [
            f"TurbulenceSimulationDensityName   = {names['density']}",
            f"TurbulenceSimulationVelocity1Name = {names['vx']}",
            f"TurbulenceSimulationVelocity2Name = {names['vy']}",
            f"TurbulenceSimulationVelocity3Name = {names['vz']}",
        ]
    else:
        lines += [
            "TurbulenceSimulationInitialDensity = 1.0",
            "# velocities default to zero when no velocity files are given",
        ]
    lines += [
        "# Thermal state, as in pc2pp.py (P = 1 for rho = 1):",
        "TurbulenceSimulationInitialPressure = 1.0",
        "# With ParallelRootGridIO = 1 each processor reads only its own slab.",
        "ParallelRootGridIO      = 1",
    ]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


# --------------------------------------------------------------------------
# Pencil front end
# --------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Pencil Code -> Enzo MHD-CT ICs")
    p.add_argument("--pc-dir", required=True, help="Pencil Code data directory")
    p.add_argument("--ivar", type=int, default=0, help="Snapshot index (ivar)")
    p.add_argument("--varfile", default=None,
                   help="Read this varfile (e.g. var.dat) instead of --ivar")
    p.add_argument("--out-dir", default=".", help="Directory for the Enzo ICs")
    p.add_argument("--prefix", default="", help="Prefix for output file names")
    p.add_argument("--enzo-domain", type=float, nargs="+", default=[1.0],
                   help="Enzo DomainRightEdge (domain starts at 0); one value "
                        "or one per axis. Default 1.0")
    p.add_argument("--centering", choices=["shift", "average"], default="shift",
                   help="shift: same discrete field as pc2pp.py for Athena++ "
                        "(default); average: interpolate A to the true edge "
                        "positions, matching Pencil's B")
    p.add_argument("--hydro", action="store_true",
                   help="Also write density and velocity from the snapshot")
    p.add_argument("--pencil-python", default=None,
                   help="Path to pencil-code/python (default: "
                        "$PENCIL_HOME/python)")
    return p.parse_args()


def main():
    args = parse_args()

    pc_path = args.pencil_python or (
        os.path.join(os.environ["PENCIL_HOME"], "python")
        if "PENCIL_HOME" in os.environ else None)
    if pc_path:
        sys.path.insert(0, pc_path)
    try:
        import pencil as pc
    except ImportError as e:
        raise ImportError("pencil-code Python module not found; pass "
                          "--pencil-python or set PENCIL_HOME") from e

    kw = dict(datadir=args.pc_dir, trimall=True, quiet=True)
    if args.varfile:
        kw["var_file"] = args.varfile
    else:
        kw["ivar"] = args.ivar
    var = pc.read.var(**kw)

    Ax, Ay, Az = var.aa            # each (nz, ny, nx), periodic
    dx_pc = (float(var.dx), float(var.dy), float(var.dz))

    dom = args.enzo_domain
    if len(dom) == 1:
        # Rescale isotropically so the Enzo cells keep the Pencil aspect.
        L_pc = [len(var.x) * dx_pc[0], len(var.y) * dx_pc[1],
                len(var.z) * dx_pc[2]]
        dom = [dom[0] * L / L_pc[0] for L in L_pc]
    elif len(dom) != 3:
        raise SystemExit("--enzo-domain takes 1 or 3 values")

    hydro = None
    if args.hydro:
        if hasattr(var, "rho"):
            rho = var.rho
        elif hasattr(var, "lnrho"):
            rho = np.exp(var.lnrho)
        else:
            raise SystemExit("--hydro: snapshot has neither rho nor lnrho")
        hydro = {"density": rho, "velocity": tuple(var.uu)}

    diag = convert(Ax, Ay, Az, dx_pc, args.out_dir, tuple(dom),
                   args.centering, hydro, args.prefix)

    print(f"Wrote Enzo ICs to {args.out_dir} (rank {diag['rank']}, "
          f"dims {diag['dims'][:diag['rank']]})")
    print(f"  A scaled by {diag['scale_applied_to_A']:.6g}; "
          f"|B| rms on faces = {diag['B_rms']:.6g} (cf. Pencil's brms)")
    print(f"  max |div B| dx / max|B| with Enzo's operators = "
          f"{diag['max_rel_divB']:.3e}")
    print(f"  parameter snippet: "
          f"{os.path.join(args.out_dir, args.prefix + 'pc2enzo_params.enzo')}")


if __name__ == "__main__":
    main()
