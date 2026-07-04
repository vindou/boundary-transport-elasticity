# Architecture

## Solver Identity

The primary solve is stochastic boundary transport, not deterministic BEM assembly.

The unknown boundary response is represented as:

`q(y) = t(y)` on Dirichlet boundary segments and `q(y) = u(y)` on Neumann boundary segments.

The central fixed-point equation is:

`q = b + Kq`

with Monte Carlo transport estimates over CAD boundary surfaces.

## Pipeline

```mermaid
flowchart LR
  A[STEP or Analytic Boundary] --> B[CPU Geometry Layer]
  B --> C[Boundary Faces and Exact Surface Evaluation]
  C --> D[CPU Boundary Sampler]
  D --> E[GPU Sample Buffer]
  D --> F[Boundary Cache Sites]
  F --> G[CUDA Fixed-Point Transport]
  F --> H[CUDA Boundary Path Tracer]
  G --> I[Boundary Response Cache]
  H --> I
  I --> J[CUDA Field Query Engine]
  E --> J
  J --> K[Displacement, Strain, Stress, von Mises, Variance]
```

## Major Components

- `geometry/`: CAD-direct host-side face extraction and boundary sampling
- `cache/`: boundary response state, interpolation, solution I/O, query export
- `transport/`: stochastic fixed-point solver and WoB-style boundary path tracer
- `query/`: Monte Carlo pointwise elastic field queries
- `validation/`: analytic references, external FEM IO, benchmark metrics
- `cli/`: packaged command-line workflows

## Why No Mesh

The package avoids the standard

`CAD -> surface triangulation -> panel assembly -> dense linear solve`

pipeline.

Instead it uses:

`CAD -> sampled boundary transport -> cached stochastic boundary response -> on-demand field queries`

No deterministic dense BEM assembly or direct `Az = b` solve is in the primary pipeline.

## Boundary Cache Role

The boundary cache is the solution representation.

It stores sampled boundary sites:

- position and normal
- CAD face/UV provenance
- boundary-condition type
- stochastic mean/variance of `q`
- sample count

Queries and transport updates operate against this cache rather than mesh nodes or panels.

## GPU Boundary

OpenCASCADE remains CPU-only.

The CUDA side consumes:

- cache-site arrays
- boundary sample buffers
- query-point arrays

This preserves CAD-direct sampling without trying to execute OCC inside device kernels.
