# v1 -> v2 Upgrade Notes

For each defect: what was wrong, the mathematics of the fix, the test that now
catches it, and the measured before/after. Numbers are from real runs on this tree
(RTX 4090 / CUDA 13.3, `E = 1`, `nu = 0.3`).

---

## 1. The transport operator was missing its free term (BLOCKER)

**Wrong.** `stochastic_boundary_update_kernel` evaluated the *interior* representation
formula `u(x) = int U t - int T u` at a **boundary** site and called the result
`u(y)`. That formula is only valid for `x` strictly inside.

**Mathematics.** On the boundary the double layer jumps. Since
`int_Gamma T dS = -I` for interior `x` but the principal value on the boundary is
`-1/2 I`, the correct identity is `c(y) u(y) + CPV int T u dS = int U t dS` with
`c = 1/2` on a smooth boundary. Rather than compute a CPV, v2 subtracts the
singularity with the exact identity `c(y) I = -CPV int T dS`, which makes the free
term and the self-term cancel and yields

    int_Gamma T(y,z,n_z) [u(z) - u(y)] dS_z = int_Gamma U(y,z) t_bar(z) dS_z

See `docs/ARCHITECTURE.md` for every sign.

**Measured.** CPV of `int T dS` vs exclusion cap `delta`:

| delta | 0.4 | 0.1 | 0.025 | 0.00625 |
|---|---|---|---|---|
| M[0][0] | -0.36666 | -0.46619 | -0.49147 | **-0.49787** |

So `c -> 1/2`, not 1. Before: a rigid translation `u = c` was mapped to `0.4979 c`
(wrong by ~2x). After: `L[rigid] = 0` to **1e-12**.

**Tests.** `transport_operator_annihilates_rigid_translation`,
`traction_identity_sphere_interior_and_exterior` (`int T dS = -I` / `0`, ~3e-15),
`representation_formula_recovers_affine_field` (~1e-16).

---

## 2. The sampler was biased and non-covering (BLOCKER)

**Wrong (a).** `sample_boundary` consumed `r.u0` twice — once for the area-CDF face
pick, then again as that face's `u` parameter — so each face only ever saw the 1/6
band of `u` that selected it. **5/6 of every face was never sampled**, and because
`initialize_from_sampler` used the same call, cache *sites* lived on disjoint strips.

**Wrong (b).** `SphereFace::sample_uv` area-warps `cos(theta)` but the density was
computed as `1/(dphi*dtheta)`, i.e. as if `theta` were uniform — sampling from one
distribution and dividing by another.

**Mathematics.** Sampling and density are now one interface that cannot disagree:
`BoundaryFace::sample_pdf(uv)` returns the true pushforward density of `sample_uv`.
For the sphere `p(phi,theta) = sin(theta) / (dphi * |Delta cos theta|)`, which makes
the `F == 1` weight collapse to the exact patch area. Face selection and `(u,v)` now
draw independent variates from a counter-based hash (no per-sample `mt19937_64`).

**Measured.**

| integral | v1 | v2 | exact |
|---|---|---|---|
| sphere `int 1 dS` | 15.507 (23.4% bias, N-independent) | **12.56637** | 4*pi = 12.56637 |
| sphere `int x^2 dS` | — | 4.177 (<0.3% MC) | 4*pi/3 = 4.189 |
| box `int x^2 dS` | wrong (strip coverage) | 13.358 (<0.2% MC) | 40/3 = 13.333 |
| box face `u` span | 1/6 each, disjoint | **full [0,1]** | full |

**Tests.** `sampler_reproduces_sphere_area_moments`, `sampler_reproduces_box_area_moments`,
`sampler_covers_every_box_face`, `sampler_pdf_matches_sampling_jacobian`.
Note `F == 1` on the box is **not** sufficient — a plane's Jacobian is constant, so
the area test returns exactly 24.0 while the sampler is broken. That is precisely the
test v1 passed.

---

## 3. `dirichlet_impedance` — a penalty that existed only because `c` was missing

**Wrong.** With no free term the equation cannot close for the reaction traction on
`Gamma_D`, so v1 invented `t ~ k (u_bar - u_est)` with `k = E / mean_min_dist`. That
`k` is derived from **cache-site spacing**, so the converged answer never stopped
depending on discretization: it solved a different (Robin) BVP.

**Fix.** Deleted, along with `estimate_dirichlet_impedance`. With `c` present the
Neumann problem closes on its own. (Mixed Dirichlet patches now need the traction
BIE — see Known Gaps.)

---

## 4. iid node placement makes the fixed point diverge (NEW finding)

**Wrong.** Not a v1 defect per se — a property of purely random boundary sampling
that we hit while validating v2, and the reason `AGENTS.md 25.1` ("the fixed point
may not be contractive") kept appearing to be true.

**Mathematics.** `rho(K) ~ 1` is expected and benign: it is the rigid-body nullspace
(`L[rigid]=0 => K[rigid]=rigid`, eigenvalue 1, marginal). But `T` is O(1/R^2), so a
single near-coincident node pair — which iid sampling produces routinely — injects an
enormous coupling and destroys the conditioning. Stratified (jittered-grid) sampling
with jitter confined to the middle half of each cell guarantees a minimum spacing.

**Measured** (same operator, only node placement changed):

| nodes | rho(K) | fixed point |
|---|---|---|
| iid 400 / 1000 / 2000 / 4000 | 4.7 / 7.4 / 7.5 / **24.7** | **diverges** (resid -> 1e34 .. 1e90) |
| stratified 405 / 1022 / 2000 / 4061 | **0.994 / 0.994 / 1.006 / 1.018** | **converges** (4.7e-3 -> 5.6e-5) |

This **vindicates** `AGENTS.md`'s premise that the free term is what makes the series
converge: §25.1 was a symptom (of the missing `c`, and of node placement), not a law.
An intermediate conclusion reached during this work — "the elastic double layer is
indefinite, so the fixed point can never converge, use least squares" — was **wrong**,
an artifact of iid nodes. It is recorded here so it is not re-derived.

**Test.** `solver_flags_iid_nodes_divergent_and_stratified_nodes_convergent` pins both
halves, and pins `AGENTS.md 18`: a divergent iteration is never reported as converged.

---

## 5. Cache Welford state was inconsistent

**Wrong.** The GPU wrote `q_var` = variance *of the mean* from one iteration's
samples, then `replace_entries` reconstructed `m2 = q_var * (count - 1)` using a
`count` accumulated across iterations. The reconstruction was not self-consistent, and
`BoundaryCacheEntry` lacked the `q_m2` and `residual_estimate` fields `AGENTS.md 12`
requires.

**Fix.** `q_m2` and `residual_estimate` are now first-class fields, carried and
serialized; `replace_entries` uses the stored accumulator directly instead of
reconstructing it. `weight` (the node's quadrature weight = area owned) was added so
the transport operator has a well-defined discrete measure.

---

## 6. Build could not configure without CUDA; no CPU solver path

**Wrong.** `project(... LANGUAGES CXX CUDA)` meant no CUDA toolkit => no configure,
and only the *kernels* had a CPU path, not the *solvers*, so there was no CI.

**Fix.** CUDA is opt-in via `BTE_WITH_CUDA` (auto-detected). Every device kernel body
now lives in a single `BTE_HD` free function in a header that both the CUDA launcher
and a CPU serial/OpenMP driver call, so the backends cannot drift. Added
`solve_stochastic_boundary_transport_cpu`, `trace_boundary_paths_cpu`,
`query_fields_monte_carlo_cpu` and a `ComputeBackend {kAuto,kCpu,kCuda}` dispatcher.
GitHub Actions runs the full CPU suite on every push.

**Measured.** `cmake -S . -B build -DBTE_WITH_CUDA=OFF && cmake --build build && ctest`
passes with no CUDA runtime linked. CPU/GPU **solver** parity agrees to **~1e-15
RELATIVE** for transport, query and path tracing. (The parity tests use a relative
tolerance: the CUDA warp reduction sums in a different ORDER than the CPU serial loop,
so bitwise equality is not expected, and an absolute tolerance is meaningless -- the
same absolute gap is machine precision on a small solution and total disagreement on a
large one.)

---

## 7. `<<<N, 1>>>` launches (partially addressed)

**Wrong.** Both primary transport kernels launched one thread per block and returned
on `threadIdx.x != 0` — 1/32 lane utilization with no latency hiding.

**Fix.** Warp-per-site with `__shfl_down_sync` (see section 11 for the measured 2.6x),
plus SoA node arrays. The precomputed sample->site map is moot: the collocation
formulation has no nearest lookup in the transport at all. A spatial index (treecode/FMM)
to break the remaining O(N^2) sweep is **not done**.

---

---

## 8. make_box_boundary produced INWARD normals (every box result sign-flipped)

**Wrong.** The face normal is `cross(axis_u, axis_v)`, and all six box faces had the
`(u, v)` pair swapped, so every normal pointed into the solid:

    int_Gamma T(x,y,n_y) dS_y  =  +I   (interior x)      -- should be -I

That negates the double layer for every box problem.

**Why nothing caught it.** The sampler tests check areas and weights, which are blind to
the normal's SIGN (a face contributes the same area whichever way its normal points),
and `traction_identity_box_interior_and_exterior` builds its box BY HAND rather than via
the constructor -- so it validated the kernel, not the geometry. Same lesson as the
`F == 1` sampler test: a passing suite testing the wrong invariant.

**Measured.** box `int T dS`: `diag(+1.0001, +1.0000, +1.0002)` -> `diag(-1.0001, -1.0000, -1.0002)`.

**Test.** `geometry_constructors_produce_outward_normals` runs the Kelvin identity
THROUGH the constructor and the sampler -- the only path that can catch this -- for box,
shell (inner wall must point at the centre) and solid sphere.

---

## 9. Non-smooth geometry diverged: omega = 1/c hard-coded c = 1/2

**Wrong.** The relaxation `omega = 1/c` used `c = 1/2`, which holds only on a SMOOTH
boundary. A cube's edges and corners have `c` equal to the local solid-angle fraction, so
a single scalar omega over-relaxes them:

| geometry | rho | outcome |
|---|---|---|
| shell (smooth) | 0.987 | converges, \|q\| ~ 2e-2 |
| box (corners) | **4.412** | **diverges**, \|q\| -> 1.5e+23 |

The divergence gate caught it instead of returning the garbage, which is AGENTS.md 18
working as intended.

**Mathematics.** Precondition with `P_i = L_ii^{-1}`, where the diagonal block
    `D_i = sum_{j!=i} w_j T(y_i,y_j,n_j)  ~  CPV int T dS  =  -c(y_i) I`
recovers the free term NUMERICALLY from the identity the formulation already rests on --
no solid-angle formula. `P` reduces to `2I` on smooth patches (reproducing the old
omega = 2 exactly) and adapts by itself at corners. `D_i` is independent of `u`, so it is
built once. This is what AGENTS.md 4.3 asks for ("c(y) given by the local solid angle at
edges and corners").

**Measured.** box rho `4.412 -> 1.0000`; shell rho `0.987 -> 1.0000`. rho = 1.0000 is
exactly the rigid-body nullspace mode (marginal, as pure Neumann requires); every other
mode contracts. The fixed point `L u = f` is unchanged -- only the iteration reaching it.

**Test.** `tensile_block_matches_uniform_stress_solution` -- a self-equilibrated tension
is PURE NEUMANN with the exact uniform-stress solution, so it is an analytic gate on
geometry WITH CORNERS. It cannot pass without the preconditioner.

---

## 10. Estimator honesty (Phase 3)

- **Sample rejection biased every query.** The clearance cut skipped samples and then
  divided by the ACCEPTED count, estimating `int_{Gamma\B} F dS / P(accept)` -- inflated,
  and missing the near field. Now divides by ATTEMPTS (a truncated sample contributes 0
  but stays in the denominator), and reports `truncated_sample_count`.
- **Fake confidence.** `confidence = signal/(signal+stderr+eps)` is neither a probability
  nor an interval, and there was no sample count. Replaced with a real 95% CI
  (`mean +/- 1.96 sigma`), `sample_count`, and `truncated_sample_count` (AGENTS.md 15/24.9).
- **Clamping** is documented as biased truncation (the README called it variance
  reduction), stays off by default, and every clamp event is counted into
  `clamp_event_fraction`.
- **Rigid-body nullspace** (AGENTS.md 25.7): pure-Neumann is now DETECTED, and all SIX
  rigid modes (3 translations + 3 rotations) are projected out in the area-weighted inner
  product -- removing only the mean would leave rotations free to drift. With projection
  disabled the solver FAILS LOUDLY instead of returning an arbitrary rigid component.

---

## 11. Performance (Phase 4), measured

N = 8000, 100 iterations, RTX 4090:

| configuration | ms/iter | Gpair/s | speedup |
|---|---|---|---|
| baseline (1 thread per node) | 330.2 | 0.19 | 1.0x |
| + warp-per-site (`__shfl_down_sync`) | 165.7 | 0.39 | 2.0x |
| + SoA node arrays | 167.4 | 0.38 | **neutral** |
| + Jacobi preconditioner | 128.1 | 0.50 | **2.6x** |

SoA is reported as NEUTRAL rather than as a win: the sweep is FP64-compute-bound (the
4090 runs FP64 at 1/64 rate; `kelvin_T` is division-heavy), so cutting bytes-per-pair ~3x
buys nothing. It is kept because it is the mandated layout and costs nothing.

v1's worst perf defect -- the O(N) `nearest_query_device` scan in the transport inner loop
(5.1e11 distance evaluations for the README's config) -- is **gone by construction**: the
collocation formulation performs no nearest lookup in the transport at all.

## Known Gaps (not fixed — do not read this document as "done")

- **The 2% spherical-shell bar is NOT met.** Worst interior `u_r` error is 17.7% at
  N=2000 and 10.9% at N=8000 through the full solver. The tolerance has deliberately
  **not** been loosened. The cause is now located exactly, and it is NOT what an earlier
  pass of this document claimed:
    - it is not the linear solve — a fully converged solve (residual 1e-16) still leaves
      9.4% at 6400 nodes;
    - it is not the formulation — the exact Lame solution satisfies it to O(h);
    - evaluating the two terms at a fixed target across resolutions, `|f|` (single layer)
      converges immediately (~1e-7) while `|L u*|` converges only as O(h). **All of the
      error is the subtracted double layer's near field.**
  The mechanism is the omitted self-cell: `int_cell T [u(z)-u(y)] dS ~ grad u * O(h)`,
  which is identically ZERO when `u` is piecewise-constant (nearest-neighbour lookup).
  This is constant-element BEM and O(h) is its known rate.
  **Importance sampling is NOT the lever** — an earlier iteration of this work said it
  was, and that was wrong: importance sampling reduces the VARIANCE of an unbiased
  estimator, while this is a discretization BIAS. AGENTS.md §5 already states it ("that
  bias vanishes only with more *sites*, never with more *samples*"). The lever is a
  LINEAR (face-local bilinear) boundary reconstruction, which should take O(h) -> O(h^2).
  See docs/PHASE6_DESIGN_NOTES.md note 0.
- **Mixed Dirichlet boundary conditions are not implemented.** The solve is
  pure-Neumann. Recovering `q = t` on `Gamma_D` requires the traction BIE.
- **The path tracer is still v1.** Its best-of-k selection is biased (argmax of k
  candidates weighted with the uniform pdf), throughput clamping is still on, and it
  still uses its own impedance proxy. Its comparison test was deleted rather than
  left as a test that cannot fail.
- **Non-smooth geometry now works** (Jacobi preconditioner), but the accuracy on a box
  has only been checked against the uniform-stress solution at a loose tolerance.
- **Boundary stress** is still unavailable (interior-only), pending the regularized
  traction BIE.
- **MIS / importance sampling, adaptive sample allocation, and the cache-as-control-
  variate** (Phase 3.1/3.2/3.5) are not implemented. Per the analysis above they are
  variance work, not the accuracy lever.
- **Spatial acceleration** is not implemented: the transport sweep is still O(N^2). It is
  no longer O(N^2 * S) as in v1, but a treecode/FMM is what would make 1e5+ nodes cheap.
- **The FEM reference generator** (`validation/reference_gen/`) is not committed. The
  analytic tensile-block gate covers the same ground more strongly for that one case, but
  block-with-hole still has no reference.
- **The convergence-slope gate from real solver output** ([-0.6,-0.4]) is not met: the
  observed slope is ~-0.34, consistent with the O(h) representation limit above.
