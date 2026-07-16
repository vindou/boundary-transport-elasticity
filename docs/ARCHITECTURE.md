# Architecture

## Solver Identity

The primary solve is stochastic boundary transport, not deterministic BEM assembly.

The unknown boundary response is represented as:

`q(y) = t(y)` on Dirichlet boundary segments and `q(y) = u(y)` on Neumann boundary segments.

The central fixed-point equation is:

`q = b + Kq`

with Monte Carlo transport estimates over CAD boundary surfaces.

## Derivation of b, K and the free term c (v2)

Every sign below is stated explicitly. Conventions: `r = x - y`, `R = |r|`, `n_y` is
the **outward** normal at the source point.

### 1. Representation formula (interior x only)

    u(x) = int_Gamma U(x,z) t(z) dS_z  -  int_Gamma T(x,z,n_z) u(z) dS_z

### 2. The identity that fixes every sign

    int_Gamma T(x,z,n_z) dS_z = -I    for x strictly interior
                              =  0    for x exterior

Verified in `tests/invariant_tests.cpp` to ~3e-15 over sphere and box for
nu in {0, 0.15, 0.3, 0.45}. Sanity check: a rigid translation u = u0 (t = 0) gives
u(x) = -(-I) u0 = u0.

### 3. The free term (this is what v1 omitted)

The interior integral is **constant** at -I everywhere inside, but its
principal value **on** the boundary is -1/2 I. Measured by excluding a geodesic cap
of half-angle delta around a target on the unit sphere:

| delta | 0.4 | 0.1 | 0.025 | 0.00625 |
|---|---|---|---|---|
| M[0][0] | -0.36666 | -0.46619 | -0.49147 | **-0.49787** |

The jump is therefore

    lim_{x->y, interior} int_Gamma T(x,z) u(z) dS = CPV int_Gamma T(y,z) u(z) dS - 1/2 u(y)

Substituting into (1) as x -> y:

    u(y) = int U t dS - [ CPV int T u dS - 1/2 u(y) ]
    =>  1/2 u(y) + CPV int_Gamma T(y,z,n_z) u(z) dS_z = int_Gamma U(y,z) t(z) dS_z

i.e. the direct BIE with c(y) = 1/2 on a smooth boundary. In general

    c(y) I = - CPV int_Gamma T(y,z,n_z) dS_z          (exact, pointwise)

**v1 used (1) at a boundary point, i.e. c = 1 where the truth is 1/2 — the transport
operator was wrong by ~2x.** Concretely it mapped a rigid translation to 0.4979 of
itself instead of to itself.

### 4. Singularity subtraction (Liu & Rudolphi) — removes the CPV *and* supplies c

Using the identity of (3) as a simple-solution subtraction,

    CPV int T u dS = int_Gamma T(y,z)[u(z) - u(y)] dS  +  ( CPV int T dS ) u(y)
                   = int_Gamma T(y,z)[u(z) - u(y)] dS  -  c(y) u(y)

Substituting into the BIE, the free term `+c(y)u(y)` and the subtracted self-term
`-c(y)u(y)` **cancel identically**, leaving the fully regularized equation

    (L u)(y) := int_Gamma T(y,z,n_z) [u(z) - u(y)] dS_z  =  int_Gamma U(y,z) t_bar(z) dS_z =: f(y)

Consequences, all of which the implementation relies on:

- `c(y)` is obtained **without ever computing a principal value**, and remains exact
  at edges and corners where `c != 1/2`, because the identity is exact pointwise.
- The integrand drops from O(1/R^2) (non-integrable) to O(1/R) (weakly singular,
  MC-integrable), and `u(z) - u(y) -> 0` collapses the variance at the target.
- `L[rigid] = 0` exactly, so a pure-Neumann problem is determined only up to the six
  rigid modes — which is what the physics requires. Pinned by
  `transport_operator_annihilates_rigid_translation` (holds to 1e-12).
- No Dirichlet impedance/penalty is needed: with `c` present the equation closes.

### 5. b and K

The mandated fixed point `q = b + K q` is the relaxed Richardson form of `L u = f`:

    u <- u + omega ( f - L u )      =>      b = omega f,   K = I - omega L

with `omega = relaxation / c = 2 * relaxation` on a smooth boundary. Its fixed point
is exactly `L u = f`. For a Neumann boundary `q = u`; the Dirichlet case (`q = t`)
requires the traction BIE and is **not implemented in v2**.

### 6. Why node placement, not the operator, decides convergence

`rho(K) ~ 1` is expected and benign: it is the rigid-body nullspace
(`L[rigid] = 0 => K[rigid] = rigid`, eigenvalue 1, marginal). Every other mode
contracts — **provided the collocation nodes are well separated**. Because `T` is
O(1/R^2), a single near-coincident node pair injects an enormous coupling and
destroys the conditioning. Measured on the shell, same operator, nodes only:

| nodes | rho(K) | fixed point |
|---|---|---|
| iid 400 / 1000 / 2000 / 4000 | 4.7 / 7.4 / 7.5 / 24.7 | diverges (1e34 .. 1e90) |
| stratified 405 / 1022 / 2000 / 4061 | 0.994 / 0.994 / 1.006 / 1.018 | converges (4.7e-3 -> 5.6e-5) |

Hence `BoundaryResponseCache::initialize_from_stratified` (jittered grid, jitter
confined to the middle half of each cell so a minimum spacing is guaranteed) is used
for the solve. `rho` is estimated by matrix-free power iteration every solve, and a
divergent iteration is never reported as converged.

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
