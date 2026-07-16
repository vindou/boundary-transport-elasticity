# Boundary-Transport Elasticity

Boundary-Transport Elasticity is a CAD-direct stochastic simulation package for 3D linear elasticity. It avoids volumetric meshing and conventional boundary-element assembly by estimating elastic boundary response through CUDA-parallel Monte Carlo boundary transport, then providing on-demand displacement, strain, and stress queries with uncertainty estimates.

This package does not implement a conventional BEM solver.

It implements a stochastic boundary-transport solver for linear elasticity,

`q = b + Kq`

and pointwise elastic field queries,

`u(x) = ∫_Γ [U(x,y)t(y) - T(x,y,n(y))u(y)] dS_y`

using Monte Carlo estimates over CAD boundary surfaces.

## v1.0 Scope

Included:

- core stochastic boundary-response cache
- CAD-direct boundary sampling on analytic faces and OCCT STEP faces
- CUDA stochastic fixed-point boundary transport
- CUDA boundary path tracing mode
- stochastic displacement, gradient, strain, stress, and von Mises queries
- variance/confidence reporting
- benchmark and validation harness
- CLI tools and C++ API
- solution save/load and CSV/PLY/VTK point export

Not included:

- deterministic dense BEM assembly
- volumetric meshing in the primary pipeline
- nonlinear elasticity, contact, dynamics, or plasticity

## Build

Requirements:

- CMake 3.24+
- C++17
- CUDA toolkit
- OpenCASCADE for STEP input
- `yaml-cpp` for CLI case files

Build:

```bash
cmake -S . -B build
cmake --build build -j4
ctest --test-dir build --output-on-failure
```

If you need an explicit CUDA target instead of the default `native` detection:

```bash
cmake -S . -B build -DBTE_CUDA_ARCHITECTURES=89
```

## CLI

Current binaries:

- `bte_solve <part.step> <case.yaml> [solution.bte]`
- `bte_query <solution.bte> <points.csv> [out.csv]`
- `bte_visualize <solution.bte> [out.ply]`
- `bte_benchmark <kelvin|affine|spherical_shell|fem_csv>`

Example solve/query flow:

```bash
./build/bte_solve part.step examples/step_case.yaml solution.bte
./build/bte_query solution.bte examples/query_points.csv query_results.csv
./build/bte_visualize solution.bte solution_cache.ply
```

`bte_query` also writes sibling `.ply` and `.vtk` point clouds next to the output CSV.

## Case Files

Example:

```yaml
geometry:
  type: step
  path: part.step

material:
  E: 1.0
  nu: 0.3

boundary_conditions:
  - selector:
      type: face_name
      name: face_0
    kind: dirichlet
    value: [0, 0, 0]

  - selector:
      type: face_name
      name: face_1
    kind: neumann
    value: [0, 0, -1]

  - selector:
      type: default
    kind: neumann
    value: [0, 0, 0]

boundary_transport:
  mode: stochastic_fixed_point
  cache_sites: 20000
  samples_per_site: 64
  iterations: 20
  relaxation: 0.2
  seed: 1234
```

Current selector support:

- `face_name`
- `face_id`
- `default`

Current STEP face names are generated as stable synthetic names such as `face_0`, `face_1`, and so on.

## C++ API

Primary wrapper:

- [boundary_transport_elasticity_solver.h](boundary_transport_elasticity/boundary_transport_elasticity_solver.h)

Main entry points:

- `load_geometry(path)`
- `set_material(E, nu)`
- `add_dirichlet_patch(...)`
- `add_neumann_patch(...)`
- `initialize_cache(n_sites)`
- `solve_boundary_transport(opts)`
- `query_point(x, opts)`
- `query_points(points, opts)`
- `save_solution(path)`
- `load_solution(path)`

## Geometry Support

Implemented:

- analytic primitives:
  - box
  - sphere patches
- STEP input through OpenCASCADE:
  - face extraction
  - exact host-side surface evaluation
  - CPU-side exact boundary sampling
  - GPU sample buffers

Planned but not fully implemented as first-class constructors in the current code surface:

- cylinder
- block with cylindrical hole convenience geometry

`make_spherical_shell_boundary` now exists as a first-class constructor (the inner
wall carries the -radial outward-solid normal, and `BoundaryCondition::pressure`
gives `t_bar = -p*n`).

These remain validation and packaging targets, but the present solver architecture does not require a mesh to support them once the corresponding CAD or analytic surface constructors are added.

## Validation

Included validation components:

- Kelvin kernel reference
- affine displacement reference
- thick spherical shell analytic reference
- Monte Carlo convergence-slope fitting
- external FEM CSV ingestion

See:

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- [docs/VALIDATION.md](docs/VALIDATION.md)

## Known Constraints (v2, honest)

Fixed since v1 (with the test that now catches each):

- The transport operator's **missing free term** is fixed. v1 evaluated the interior
  representation formula at a boundary point (`c = 1` where the truth is `1/2`) and was
  wrong by ~2x. v2 uses singularity subtraction, so `c` is exact without a principal
  value. (`transport_operator_annihilates_rigid_translation`)
- The **`dirichlet_impedance` penalty is deleted**. It only existed because `c` was
  missing, and its spring constant came from cache-site spacing, so the answer never
  stopped depending on discretization.
- The **sampler bias is fixed**: v1 reused one variate for both face selection and the
  `u` parameter (5/6 of every face unsampled) and divided by a uniform-`theta` density
  while area-warping `theta` (23.4% sphere bias that did not shrink with N). The sphere
  area estimator went 15.507 -> 4*pi exactly. (`sampler_reproduces_sphere_area_moments`)
- The build **configures and tests without CUDA** (`-DBTE_WITH_CUDA=OFF`), and CPU/GPU
  **solver** parity holds to 1e-9. CI runs the full CPU suite on every push.

Still true / not yet fixed:

- **The 2% bar is met on FLAT geometry and missed on CURVED geometry.** The tensile
  block reaches **1.25%** against the exact uniform-stress solution, but the spherical
  shell is at **10.9%** vs Lame. The cause is located: the omitted self-cell of the
  subtracted double layer, which is O(h) when `u` is represented piecewise-constant, and
  which is strongly suppressed on flat faces (where `n . r = 0` nearby) but not on curved
  ones. It is NOT the formulation and NOT the linear solve — a fully converged solve
  still leaves 9.4% at 6400 nodes, and the exact Lame solution satisfies the formulation
  to O(h). Importance sampling would NOT fix it (that is variance; this is bias). The
  lever is a linear face-local reconstruction of `u`. See
  [docs/VALIDATION.md](docs/VALIDATION.md) and
  [docs/PHASE6_DESIGN_NOTES.md](docs/PHASE6_DESIGN_NOTES.md).
- **Mixed Dirichlet + Neumann problems are not supported.** The solve is pure-Neumann;
  recovering the reaction traction on `Gamma_D` needs the traction BIE.
- `grad_x T` is still finite-difference based, so stress queries are interior-only and
  must not be trusted on the boundary.
- The **path tracer is still the v1 estimator**: its best-of-k selection is biased
  (argmax of k candidates weighted with the uniform pdf) and throughput clamping — which
  is biased truncation, not variance reduction — is still on. Do not use it for results.
- `make_box_boundary` produced INWARD normals in v1 (`int T dS = +I` instead of `-I`),
  which negated the double layer for every box problem. Fixed, and now gated by
  `geometry_constructors_produce_outward_normals`.
- The transport sweep is still `O(N^2)` (though no longer `O(N^2 * S)`: the collocation
  formulation has no nearest lookup in the transport at all). Warp-per-site and SoA are
  done (measured 2.6x); a treecode/FMM to break O(N^2) is not.
- MIS / importance sampling, adaptive sample allocation and the cache-as-control-variate
  are not implemented (variance work, not the accuracy lever).
- STEP face selectors use generated names, not semantic CAD labels.

## Release Artifacts

v1.0 repository deliverables:

- solver library
- CLI
- examples
- benchmark suite
- documentation
- architecture diagram
- validation report
