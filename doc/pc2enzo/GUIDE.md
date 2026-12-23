# Starting Enzo from a Pencil Code snapshot

Enzo (MHD-CT) can now start from the magnetic **vector potential** of a Pencil
Code snapshot. Enzo builds B = ∇×A with its own discrete curl, so the initial
field is divergence-free to machine precision (~1e-16) on every processor tile.

You need the `mhdct-vector-potential-ics` branch of enzo-dev, Python with
`numpy`, `h5py` and Pencil's `pencil` module, and a Pencil run with `VAR*`
files (periodic box).

## 1. Build Enzo

```bash
git checkout mhdct-vector-potential-ics
cmake -B build -S .
cmake --build build --target enzo --parallel 4      # -> bin/enzo
```

On macOS (AppleClang), add
`-DCMAKE_CXX_FLAGS="-Wno-reserved-user-defined-literal -Wno-write-strings -Wno-c++11-narrowing"`
to the first `cmake` line. If `src/enzo/ListIO.C` then fails on `"Error in: "__FILE__`,
add a space before `__FILE__` (8 places).

## 2. Convert the snapshot

```bash
mkdir enzo_run && cd enzo_run
python /path/to/enzo-dev/pc2enzo.py --pc-dir /path/to/pencil/data --ivar 0 \
       --centering average
```

This writes `Ax.h5`, `Ay.h5`, `Az.h5` and a parameter snippet
`pc2enzo_params.enzo`, and prints `|B| rms` (should match Pencil's `brms`) and
`max |div B|` (should be ~1e-16).

- `--centering average` puts A on the true cell edges, so Enzo's B matches
  Pencil's. Use it. The default, `shift`, reproduces `pc2pp.py`'s Athena++
  setup instead, which is off by half a cell.
- `--hydro` also writes density and velocity. You need it when starting from a
  snapshot other than a magnetic-only VAR0.
- `--ivar N` picks `VARN`; `--varfile var.dat` takes the latest state.

## 3. Parameter file

Take `pc2enzo_params.enzo` and add the solver settings and output times:

```
ProblemType                = 60
TopGridRank                = 3
TopGridDimensions          = 128 128 128
DomainLeftEdge             = 0 0 0
DomainRightEdge            = 1 1 1
LeftFaceBoundaryCondition  = 3 3 3
RightFaceBoundaryCondition = 3 3 3

HydroMethod                = 6          // MHD-CT (required)
MHD_CT_Method              = 1
RiemannSolver              = 6
ReconstructionMethod       = 6
NumberOfGhostZones         = 5
CourantSafetyNumber        = 0.5
EquationOfState            = 1          // isothermal, like Pencil with gamma = 1
IsothermalSoundSpeed       = 1.0        // Pencil's cs0

TurbulenceSimulationVectorPotential1Name = Ax.h5
TurbulenceSimulationVectorPotential2Name = Ay.h5
TurbulenceSimulationVectorPotential3Name = Az.h5
TurbulenceSimulationInitialDensity       = 1.0
ParallelRootGridIO         = 1

StopTime                   = 0.7957747  // Pencil t = 5, divided by 2 pi
dtDataDump                 = 0.1591549  // Pencil dsnap = 1, divided by 2 pi
```

For an adiabatic run, replace the two EOS lines with `Gamma = 1.6667` and set
`TurbulenceSimulationInitialPressure`.

**Units.** The Pencil box (usually 2π) is rescaled to 1, and B and velocities
keep their Pencil values, so **Enzo time = Pencil time / 2π**. Magnetic energy
is B²/2 in both codes.

## 4. Run

From the folder with the `.h5` files:

```bash
mpiexec -n 4 /path/to/enzo-dev/bin/enzo run.enzo
```

## What to expect

We tested two linked flux rings at 128³, isothermal:

- **t = 0:** Enzo's |B| matches Pencil's to 0.4% rms. The difference is the
  2nd-order curl and converges as dx² (6.5% at 32³).
- **To t = 5:** rms B and u track Pencil within 2.5% up to t = 2 and within
  3–7% by t = 5. Spectra agree up to k ≈ 10.
- **div B:** stays below 1e-14 throughout.

Things to know:

- **Small scales.** Enzo's 2nd-order scheme is more diffusive at small scales
  than Pencil's 6th-order derivatives. Expect less power near the grid scale
  and smoother filaments.
- **No explicit ν, η in MHD-CT.** Enzo's viscosity and resistivity only exist
  for its Runge-Kutta solvers, so a Pencil run with explicit ν, η won't be
  matched exactly.
- **Pencil with ν = η = 0** can go unstable once current sheets reach the grid
  scale. A small hyper-diffusion (e.g. `nu_hyper3 = eta_hyper3 =
  diffrho_hyper3 = 1e-9` at 128³) keeps it stable and otherwise ideal.
- **Constraints:** one initial grid only, and don't also set
  `TurbulenceSimulationMagneticNName`.

## Cosmology runs (ProblemType 30)

The same vector-potential start works for cosmological MHD-CT runs. Add to an
ordinary ProblemType 30 parameter file (with `HydroMethod = 6`):

```
CosmologySimulationVectorPotential1Name = Ax.h5
CosmologySimulationVectorPotential2Name = Ay.h5
CosmologySimulationVectorPotential3Name = Az.h5
```

**Units.** A is in **proper Gauss × box length**: B = ∇×A with derivatives in
box units [0, 1] gives proper Gauss at the initial redshift. That is the same
convention as `CosmologySimulationInitialUniformBField`, which is added on
top. Enzo divides A by `MagneticUnits` itself.

**Writing the files** from your own cell-centred A (numpy arrays, shape
`(N, N, N)` in `(z, y, x)` order, in proper Gauss × box length):

```python
import pc2enzo
pc2enzo.convert(Ax, Ay, Az, (1/N, 1/N, 1/N), "ics", centering="average")
# writes ics/Ax.h5, Ay.h5, Az.h5 (ignore the TurbulenceSimulation snippet)
```

Passing a cell size of 1/N with the default unit box leaves A unscaled.

**Requirements:** a `CosmologySimulationDensityName` file and a single initial
grid. Nested initial grids and `PartitionNestedGrids` are not supported yet;
Enzo stops with an error. `ParallelRootGridIO` on or off gives identical
results.

**Test.** A 32³ baryon-only box from z = 50 to 30 on 4 processes:
- **Unit conversion:** the faces equal curl(A)/`MagneticUnits` to 1e-15.
- **div B:** stays ≤ 2e-15.
- **Energy:** total energy includes B²/2ρ.
- **Flux freezing:** the code-unit field scales as (1+z)^½, i.e. proper
  B ∝ (1+z)².
