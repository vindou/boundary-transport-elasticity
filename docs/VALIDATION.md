# Validation Report

## Philosophy

This project does not use a deterministic BEM implementation as its validation baseline.

Validation comes from:

- analytic elasticity references
- kernel sanity checks
- Monte Carlo convergence behavior
- imported external FEM reference data

## Included Validation Cases

### Kelvin kernel

Purpose:

- validate the fundamental solution directly

Checks:

- symmetry of `U`
- `1/R` scaling
- direct force-to-displacement response

### Affine displacement

Purpose:

- validate strain and stress recovery from `grad u`

Checks:

- `grad u = A`
- `ε = 0.5(A + A^T)`
- `σ = 2με + λ tr(ε) I`

### Thick spherical shell

Purpose:

- analytic 3D pressure benchmark with nontrivial stress state

Checks:

- radial displacement reference
- radial and hoop stress reference
- pressure boundary values at `r = a` and `r = b`

### Monte Carlo convergence fit

Purpose:

- verify the expected stochastic error law

Expected:

- `error(M) ~ O(M^-1/2)`

### External FEM CSV ingestion

Purpose:

- enable comparison for engineering geometries such as tensile blocks and hole blocks

Current status:

- CSV ingestion and benchmark metrics are implemented
- bundled engineering reference datasets are not yet included in the repository

## Reported Metrics

For each validation case, the harness is structured to report:

- displacement error norm
- stress error norm
- displacement variance norm
- sample count
- runtime
- fitted convergence slope where multiple `M` values are supplied
- pass/fail against stochastic confidence bounds
- failure attribution

## Failure Attribution

Current failure categories:

- boundary response variance
- stress derivative variance
- near-singular geometry
- BC singularity or model bias

## Current v1.0 Interpretation

Analytic validation infrastructure is in place.

Important caveats when interpreting misses:

- Dirichlet reaction traction still uses a proxy closure in transport solves
- `grad_x T` is finite-difference based
- near-boundary stress remains sensitive
- path-mode importance sampling is still conservative

These are implementation limitations, not a reintroduction of deterministic BEM.
