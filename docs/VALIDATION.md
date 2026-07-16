# Validation Report (v2)

All numbers below are from real runs on this tree (RTX 4090 / CUDA 13.3), with
`E = 1`, `nu = 0.3`, nondimensional. Nothing here is aspirational; where a target is
missed it is stated as missed.

## Summary

| Gate | Status | Measured |
|---|---|---|
| `int_Gamma T dS = -I` interior, `0` exterior (sphere + box, nu in {0,.15,.3,.45}) | **PASS** | ~3e-15 / ~1e-16 (gate 1e-10) |
| Representation formula recovers affine `Ax` at interior `x` | **PASS** | ~1e-16 (gate 1e-9) |
| Free term `c -> 1/2` on smooth boundary | **PASS** | -0.49787 at delta=0.00625 |
| Sampler moments (`F=1`, `F=x^2`) on sphere **and** box | **PASS** | see below |
| Per-face `(u,v)` coverage | **PASS** | every bin of every face populated |
| `sample_pdf` == pushforward Jacobian of `sample_uv` | **PASS** | <1e-4 rel |
| Transport operator annihilates rigid motion | **PASS** | 1e-12 |
| Divergence reported, never silently converged | **PASS** | iid flagged, stratified not |
| CPU/GPU **solver** parity (transport, query, path trace) | **PASS** | ~1e-15 relative |
| Geometry constructors produce OUTWARD normals | **PASS** | box was +I (bug), now -I |
| Non-smooth geometry (box with corners) converges | **PASS** | rho 4.41 -> 1.0000 |
| **Tensile block vs exact uniform-stress solution, < 2%** | **PASS** | **1.25% at N=6144** (flat faces) |
| Rigid nullspace: pure-Neumann detected, 6 modes projected | **PASS** | orthogonal to 1e-8 |
| Query denominator unbiased (attempts, not accepted) | **PASS** | + truncation reported |
| Real CI + sample_count (no fake "confidence") | **PASS** | CI = mean +/- 1.96 sigma |
| Clamping off by default, events counted | **PASS** | bias diagnostic reported |
| CPU-only build + full suite, no CUDA toolkit | **PASS** | no CUDA runtime linked |
| **Spherical shell vs Lame, < 2%** | **FAIL** | **10.9% at N=8000** (curved; see below) |
| Rigid translation/rotation through the full solver, `eps = sigma = 0` | **PARTIAL** | operator-level (L[rigid]=0 to 1e-12) |
| Block-with-hole vs FEM | **NOT DONE** | needs mixed BC + FEM reference |
| Convergence slope in [-0.6,-0.4] from real solver output | **NOT DONE** | observed ~ -0.34 |

## Sampler (Phase 2a)

The v1 sampler was 23.4% biased on the sphere with a bias that did **not** decrease
with N, and sampled only 1/6 of every box face.

| integral | v1 | v2 | exact |
|---|---|---|---|
| sphere `int 1 dS` | 15.507 (N-independent bias) | **12.56637** (exact, zero variance) | 4*pi = 12.56637 |
| sphere `int x^2 dS` | — | 4.177 (0.27% MC, N=4e5) | 4*pi/3 = 4.18879 |
| box `int 1 dS` | 24.0 (passed while broken) | 24.0 | 24 |
| box `int x^2 dS` | wrong | 13.358 (0.19% MC, N=4e5) | 40/3 = 13.3333 |
| box face `u` span | `[0,1/6]`,`[1/6,1/3]`,... disjoint | full `[0,1]` on all 6 | full |

`F == 1` on the box is **not** a sufficient test: a plane's Jacobian is constant, so
the area estimate is exactly 24.0 even when 5/6 of each face is never sampled. That is
the exact test v1 passed while broken; hence the `x^2` moments and the coverage test.

## Free term

CPV of `int_Gamma T dS` on the unit sphere, excluding a geodesic cap of half-angle
`delta` around the target:

| delta | 0.4 | 0.1 | 0.025 | 0.00625 |
|---|---|---|---|---|
| M[0][0] | -0.36666 | -0.46619 | -0.49147 | **-0.49787** |

Converges to `-1/2 I`, not the interior value `-I`. This is the factor-of-~2 defect at
the root of v1.

## Convergence of the reformulated equation

The exact Lame boundary displacement satisfies the singularity-subtracted BIE, with
the residual falling first order in mesh size (deterministic lat-long quadrature):

| nth (nodes) | 20 (1600) | 40 (6400) | 80 (25600) |
|---|---|---|---|
| `|f - L u*| / |f|` | 2.63e-1 | 1.20e-1 | 5.74e-2 |

This checks that the **formulation** is right, independent of any solver.

## Node placement decides convergence

Same operator, only the collocation nodes changed:

| nodes | rho(K) | plain fixed point |
|---|---|---|
| iid 400 / 1000 / 2000 / 4000 | 4.7 / 7.4 / 7.5 / **24.7** | **diverges** (resid -> 1e34 .. 1e90) |
| stratified 405 / 1022 / 2000 / 4061 | **0.994 / 0.994 / 1.006 / 1.018** | **converges** (4.7e-3 -> 5.6e-5) |

`rho ~ 1.0` is the rigid-body nullspace mode and is benign. iid sampling produces
near-coincident node pairs, and `T` is O(1/R^2), so one collision wrecks the
conditioning. The solver estimates `rho` every solve and refuses to call a divergent
iteration converged.


## Performance (Phase 4), measured

N = 8000 nodes, 100 iterations, RTX 4090:

| configuration | ms/iter | Gpair/s | speedup |
|---|---|---|---|
| baseline (1 thread per node) | 330.2 | 0.19 | 1.0x |
| + warp-per-site (`__shfl_down_sync`) | 165.7 | 0.39 | 2.0x |
| + SoA node arrays | 167.4 | 0.38 | **neutral** |
| + Jacobi preconditioner | 128.1 | 0.50 | **2.6x** |

SoA is reported as neutral, not as a win: the sweep is FP64-compute-bound (the 4090 runs
FP64 at 1/64 rate and `kelvin_T` is division-heavy), so cutting bytes-per-pair ~3x buys
nothing here. Kept because it is the mandated layout and costs nothing.

v1's worst performance defect -- the O(N) `nearest_query_device` scan in the transport
inner loop, 5.1e11 distance evaluations for the README's config -- is gone by
construction: the collocation formulation performs no nearest lookup in the transport.

Still O(N^2) per sweep. A treecode/FMM is what would make 1e5+ nodes affordable, and is
not implemented.

## Non-smooth geometry: the corner fix

`omega = 1/c` hard-coded `c = 1/2`, which is the SMOOTH value. A cube's edges and corners
have `c` equal to the local solid-angle fraction:

| geometry | rho (scalar omega) | rho (Jacobi preconditioned) |
|---|---|---|
| shell (smooth) | 0.987 -> converges | 1.0000 |
| box (corners) | **4.412 -> diverges to 1e+23** | **1.0000 -> converges** |

The preconditioner `P_i = L_ii^{-1}` recovers `c(y_i)` numerically from the same identity
the formulation rests on, so corners need no special case. rho = 1.0000 is exactly the
rigid-body nullspace mode. The divergence gate correctly flagged the unpreconditioned box
rather than returning the 1e23 garbage.


## Tensile block vs the exact uniform-stress solution — 2% MET (flat geometry)

A self-equilibrated tension (`+s0` on x=+1, `-s0` on x=-1, all other faces traction
free) on `[-1,1]^3` is PURE NEUMANN, so it needs no Dirichlet data and is solvable
today. Its exact solution is a uniform uniaxial stress `sigma = diag(s0, 0, 0)` with the
affine displacement `u = (s0/E)(x, -nu*y, -nu*z)`, already rigid-free on a centred box.
This is an ANALYTIC gate on geometry WITH CORNERS -- strictly stronger than the FEM
comparison the plan called for.

| N (nodes) | rho | rel. residual | worst \|u - u_exact\| / (s0/E) |
|---|---|---|---|
| 1536 | 1.0000 | 7.49e-4 | **1.72%** |
| 6144 | 1.0000 | 2.15e-4 | **1.25%** |

**This case meets the 2% bar.** It also cannot pass without the Jacobi preconditioner:
with a scalar `omega = 2` the cornered box has rho = 4.41 and diverges to 1e23.

### Why the block hits 2% and the shell does not — the error is CURVATURE-driven

The box reaches 1.25% while the shell sits at 10.9%, with the same solver, the same
formulation and comparable node counts. The difference is the geometry:

- The box's faces are **flat**. For coplanar `y, z` on a flat patch the source normal is
  perpendicular to `(z - y)`, which collapses the double layer's near-field term (for
  Laplace it vanishes identically; for elasticity it is strongly reduced). The omitted
  self-cell therefore costs almost nothing.
- The shell is **curved**, so `n . r != 0` for nearby points and the self-cell term
  survives at full strength -- giving the O(h) behaviour measured above.

So the O(h) representation limit is not uniform: it is a **curvature** effect. That is
consistent with every other measurement here and further localises the remaining work to
the near-field treatment on curved faces (docs/PHASE6_DESIGN_NOTES.md note 0).

## Spherical shell under internal pressure — THE 2% BAR IS NOT MET

Thick shell `a = 0.5`, `b = 1.0`, `p_i = 0.1`, outer traction free (pure Neumann),
solved through the **full solver** (stratified nodes, transport fixed point), interior
field by the representation formula.

**N = 2000** (rel. residual 2.28e-2):

| r | u_r | Lame | err | s_rr | Lame | err |
|---|---|---|---|---|---|---|
| 0.60 | +0.02626 | +0.02922 | 10.2% | -0.05404 | -0.05185 | 4.2% |
| 0.70 | +0.02000 | +0.02295 | 12.9% | -0.03000 | -0.02736 | 9.7% |
| 0.75 | +0.01791 | +0.02079 | 13.9% | -0.02079 | -0.01958 | 6.2% |
| 0.80 | +0.01629 | +0.01908 | 14.6% | -0.01439 | -0.01362 | 5.7% |
| 0.90 | +0.01367 | +0.01661 | 17.7% | -0.01626 | -0.00531 | (see note) |

**N = 8000** (rel. residual 5.37e-3):

| r | u_r | Lame | err | s_rr | Lame | err |
|---|---|---|---|---|---|---|
| 0.60 | +0.02604 | +0.02922 | 10.9% | -0.03738 | -0.05185 | 27.9% |
| 0.70 | +0.02064 | +0.02295 | 10.1% | -0.02410 | -0.02736 | 11.9% |
| 0.75 | +0.01872 | +0.02079 | 10.0% | -0.01733 | -0.01958 | 11.5% |
| 0.80 | +0.01719 | +0.01908 | 9.9% | -0.01186 | -0.01362 | 12.9% |
| 0.90 | +0.01512 | +0.01661 | 8.9% | -0.00101 | -0.00531 | (see note) |

Note: `sigma_rr(r) -> 0` as `r -> b`, so **relative** error near `r = 0.9` is measured
against a near-zero quantity and is not meaningful. That metric needs normalizing by
`p_i`; it is a reporting artifact, not evidence of a local blow-up.

**Verdict: 10.9% worst-case `u_r`, against a 2% target. The gate fails.** The tolerance
has not been widened to manufacture a pass.

### Why — and why it is not the formulation or the solver

The cause is **near-singular quadrature**, pinned from three directions:

1. A fully converged solve (deterministic grid, CGNR driving the residual to **1e-16**)
   still leaves **9.4% error at 6400 nodes**. Solving the discrete system exactly does
   not help, so the error is in the discretization, not the iteration.
2. The formulation is verified independently: the exact Lame solution satisfies the
   equation to O(h) (table above).
3. Convergence with node count is only ~`N^-0.34` (17.7% at N=2000 -> 10.9% at
   N=8000). Reaching 2% by node count alone extrapolates to ~1e6 nodes, infeasible at
   the current O(N^2) sweep.

A fourth measurement localises it exactly. Evaluating the two terms at a FIXED target on
grids of increasing resolution:

| nth | 20 | 40 | 80 | 160 | 320 |
|---|---|---|---|---|---|
| `\|f\|` (single layer) | 0.00309430 | 0.00309501 | 0.00309518 | 0.00309522 | 0.00309523 |
| `\|f - L u*\|` | 1.99e-4 | 8.47e-5 | 4.45e-5 | 2.11e-5 | 1.09e-5 |

`|f|` converges immediately (~1e-7); `|f - Lu*|` halves with h, i.e. **O(h)**. So **all**
of the error is the subtracted double layer's near field.

The mechanism is the omitted self-cell:
`int_cell T(y,z)[u(z)-u(y)] dS ~ int_cell (1/R^2)(grad u . (z-y)) dS ~ grad u * O(h)`.
With `u` piecewise-constant (nearest-neighbour cache lookup) `u(z) - u(y) = 0` inside the
target's own cell, so that O(h) term is simply MISSING. This is constant-element
collocation BEM, and O(h) is its known rate.

**Importance sampling is NOT the lever.** An earlier revision of this document said it
was; that was wrong. Importance sampling reduces the VARIANCE of an unbiased estimator,
whereas this is a discretization BIAS — AGENTS.md §5 already says so ("that bias vanishes
only with more *sites*, never with more *samples*"). The lever is a LINEAR (face-local
bilinear) reconstruction of `u`, which takes O(h) -> O(h^2). See
docs/PHASE6_DESIGN_NOTES.md note 0. Read this as: Phase 2 delivered a correct equation and
a convergent solver; the boundary REPRESENTATION is what stands between here and 2%.

## Where the method is NOT yet trustworthy

- Any mixed (Dirichlet + Neumann) problem: unimplemented, needs the traction BIE. The
  solve is pure-Neumann only, so a clamped fixture cannot be run.
- Absolute accuracy better than ~10% on CURVED geometry at practical node counts. Flat
  geometry is fine (tensile block: 1.25%).
- Boundary stress (interior-only). `grad_x_T` is now analytic, but the regularized
  traction BIE is not implemented.
- The path tracer (`trace_boundary_paths`): still the v1 estimator with a biased
  best-of-k selection and throughput clamping on. Do not use for results.
