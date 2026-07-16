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
| CPU/GPU **solver** parity (transport, query, path trace) | **PASS** | 1e-9 |
| CPU-only build + full suite, no CUDA toolkit | **PASS** | no CUDA runtime linked |
| **Spherical shell vs Lame, < 2%** | **FAIL** | **10.9% at N=8000** (see below) |
| Rigid translation/rotation through the full solver, `eps = sigma = 0` | **PARTIAL** | operator-level only |
| Tensile block / block-with-hole vs FEM | **NOT DONE** | mixed BC unimplemented |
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

The single layer `int U t dS` and the subtracted double layer are both O(1/R) at the
target. Area-uniform sampling under-resolves that neighbourhood and its MC variance is
log-divergent. **The lever is near-target importance sampling**
(`p ~ 1/(|y-z|^2 + eps)`, kernel-norm, combined via MIS / Veach power heuristic) — i.e.
exactly the Phase 3 work, which is not done. Read this as: Phase 2 delivered a correct
equation and a convergent solver; Phase 3 is a **prerequisite for the accuracy target**,
not an optimization.

## Where the method is NOT yet trustworthy

- Any mixed (Dirichlet + Neumann) problem: unimplemented, needs the traction BIE.
- Absolute accuracy better than ~10% on curved geometry at practical node counts.
- Boundary stress (interior-only; `grad_x_T` is still finite differences).
- The path tracer (`trace_boundary_paths`): still the v1 estimator with a biased
  best-of-k selection and throughput clamping on. Do not use for results.
