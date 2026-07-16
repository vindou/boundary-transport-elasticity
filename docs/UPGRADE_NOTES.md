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
passes with no CUDA runtime linked. CPU/GPU **solver** parity agrees to **1e-9** for
transport, query and path tracing (`transport_cpu_cuda_parity` et al).

---

## 7. `<<<N, 1>>>` launches (partially addressed)

**Wrong.** Both primary transport kernels launched one thread per block and returned
on `threadIdx.x != 0` — 1/32 lane utilization with no latency hiding.

**Fix so far.** All launches are now `<<<grid, 128>>>` with one thread per element.
Full warp-per-site with `__shfl_down_sync`, the precomputed sample->site map, the
spatial index and SoA layout remain **Phase 4 and are not done**.

---

## Known Gaps (not fixed — do not read this document as "done")

- **The 2% spherical-shell bar is NOT met.** Worst interior `u_r` error is 17.7% at
  N=2000 and 10.9% at N=8000 through the full solver. The tolerance has deliberately
  **not** been loosened. Cause is established: it is the **near-singular quadrature**,
  not the formulation and not the linear solve — a fully converged deterministic-grid
  solve (residual driven to 1e-16) still leaves 9.4% error at 6400 nodes. The observed
  rate (~N^-0.34) means node count alone would need ~1e6 nodes; the lever is
  near-target importance sampling (`p ~ 1/(|y-z|^2 + eps)` with MIS), i.e. Phase 3.
- **Mixed Dirichlet boundary conditions are not implemented.** The solve is
  pure-Neumann. Recovering `q = t` on `Gamma_D` requires the traction BIE.
- **The path tracer is still v1.** Its best-of-k selection is biased (argmax of k
  candidates weighted with the uniform pdf), throughput clamping is still on, and it
  still uses its own impedance proxy. Its comparison test was deleted rather than
  left as a test that cannot fail.
- **`grad_x_T` is still finite differences** (`h = 1e-6`, 6 full `Tensor3` builds,
  catastrophically cancelling at small R). Interior stress only. Phase 2e not done.
- **Field query still rejects samples and divides by the accepted count**, which
  estimates `int_{Gamma\B} F dS / P(accept)`. Phase 3.
- Phases 3, 4 and 5 (estimator quality, performance, full validation suite + FEM
  references) are **not started**.
