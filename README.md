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
- spherical shell convenience geometry
- block with cylindrical hole convenience geometry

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

## Known v1.0 Constraints

- Dirichlet reaction traction is currently closed with a local impedance proxy inside the stochastic transport solver, not a final hypersingular exact closure.
- `grad_x T` is currently finite-difference based, so stress queries should be treated as interior-only and not trusted directly on the boundary.
- Path-tracing importance sampling is still conservative; the strongest variance-reduction mechanisms currently implemented are cache-assisted termination and throughput clamping.
- STEP face selectors use generated names, not semantic CAD labels from upstream CAD systems.

## Release Artifacts

v1.0 repository deliverables:

- solver library
- CLI
- examples
- benchmark suite
- documentation
- architecture diagram
- validation report
