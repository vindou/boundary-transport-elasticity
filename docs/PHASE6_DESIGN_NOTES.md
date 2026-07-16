# Phase 6 Design Notes — proposals, NOT implemented

Per the working agreement these are written for review before any code. Each note
states the idea, the concrete construction, what this codebase already provides, the
risks, and how it would be falsified. They are ordered by value.

A cross-cutting caveat learned the hard way this cycle: **the accuracy ceiling today is
the piecewise-constant boundary representation (O(h)), not the formulation, not the
solver, and not variance.** Several items below are worth much less until note 0 lands.

---

## 0. (Prerequisite) Linear boundary reconstruction — the real accuracy lever

**Not in the original Phase 6 list, but it gates the project's definition of success.**

The shell sits at ~10% error and converges only as ~`N^-0.34`. Three independent
measurements locate the cause precisely:

1. A fully converged solve (residual driven to **1e-16**) still leaves **9.4%** at 6400
   nodes -> not the linear solve.
2. The exact Lame solution satisfies the formulation to O(h) -> not the formulation.
3. Evaluating the two terms at a fixed target on grids of increasing resolution:
   `|f|` (single layer) converges immediately (~1e-7), while `|L u*|` converges only as
   O(h). **All of the error is the subtracted double layer's near field.**

The mechanism: the self-cell contribution is
`int_cell T(y,z)[u(z)-u(y)] dS ~ int_cell (1/R^2)(grad u . (z-y)) dS ~ grad u * O(h)`.
With `u` represented as piecewise-constant (nearest-neighbour cache lookup),
`u(z) - u(y) = 0` inside the target's own cell, so that O(h) term is simply MISSING.
This is constant-element collocation BEM, and O(h) is exactly its known rate.

**Note this kills a plausible-sounding fix:** importance sampling does NOT help. It
reduces the VARIANCE of an unbiased estimator; this is a discretization BIAS. AGENTS.md
§5 already says so ("that bias vanishes only with more *sites*, never with more
*samples*"). An earlier iteration of this work proposed importance sampling as the lever
and was wrong.

**Construction.** Represent `u` per face over the stratification grid in `(u01, v01)` and
reconstruct bilinearly from the 4 surrounding nodes. Then:
- the self/near cells carry a genuine `grad_s u`, so the O(h) term is captured;
- the far field keeps the node-midpoint rule (smooth integrand);
- near cells get graded/polar sub-quadrature around the target to resolve the 1/R.

Expected: O(h) -> O(h^2), i.e. ~2% at the node counts we already run, instead of ~1e6
nodes.

**Already available:** nodes come from a per-face `(a, b)` stratification grid, so the
enclosing cell is O(1) to find from `(face_id, uv)` -- no search. This simultaneously
delivers Phase 4's "exploit (face_id, uv) provenance for O(1) face-local lookup" and
Phase 3's "fall back to face-local UV interpolation before RBF".

**Risk.** The reconstruction stencil couples neighbours, changing the operator's
spectrum; the Jacobi preconditioner may need revisiting. **Falsified by:** the shell
convergence slope failing to steepen from ~-0.34 toward -1.0 in `h`.

---

## 1. Differentiable boundary transport

**The highest-value item, and the project's actual thesis.** The stated motivation is
design-space exploration; the payoff is `d(QoI)/d(shape parameters)`.

**Why it is structurally better here than in meshed FEM.** A meshed adjoint must
differentiate through the mesh: `dx/dtheta` for every node, plus the mesh-quality terms,
which is the painful part and the reason shape optimization pipelines are brittle. Here
sampling is CAD-parametric: a sample is `y = S_f(u, v; theta)`, so `dy/dtheta` is
**analytic from the CAD surface definition**. There is no mesh to differentiate.

**Construction.** The solution satisfies `L(theta) u = f(theta)`. Differentiating,
    `L du/dtheta = df/dtheta - (dL/dtheta) u`
so one extra solve with the SAME operator (already matrix-free, already converging)
gives `du/dtheta`. `dL/dtheta` and `df/dtheta` need `dU/dy . dy/dtheta` and
`dT/dy . dy/dtheta` -- and `grad_x_U` and `grad_x_T` are now BOTH analytic (Phase 2e), so
every ingredient exists. For a scalar QoI, the adjoint form costs one adjoint solve
regardless of the number of shape parameters, which is the whole point.

**Risk.** `dL/dtheta` involves the derivative of a near-singular kernel; the same
near-field care as note 0 applies, and it should probably wait for it. **Falsified by:**
comparing against central differences of the whole solver on a 1-parameter family (e.g.
shell thickness), where the analytic derivative must match to the solver's own accuracy.

---

## 2. Correlated sampling across design variants

**Where a stochastic method structurally beats remeshing.** Two nearby geometries
remeshed independently produce uncorrelated discretization error, so the DIFFERENCE
between two candidates is dominated by mesh noise -- often larger than the real effect.

**Construction.** Drive both variants from the same counter-based stream keyed by
`(seed, iteration, site, sample, dim)`, so node `i` of variant A and node `i` of variant
B are the *same* stratified cell with the *same* jitter. The estimator of
`QoI(A) - QoI(B)` then has variance proportional to the geometric difference, not to the
absolute noise of either.

**Already available:** the RNG is already counter-based and stateless (`core/mc_random.h`),
and stratified node placement is already deterministic given `(seed, face, cell)`. This
is close to free.

**Risk.** Topological changes break the correspondence (cell counts change), so the
variance reduction degrades exactly where design exploration is most interesting.
**Falsified by:** the variance of the difference failing to fall below the variance of
either estimate on a smooth 1-parameter family.

---

## 3. Learned / RBF cache field as a control variate

Largely SUBSUMED by note 0 for accuracy purposes, and should not be attempted first.
Bilinear face-local reconstruction is simpler, has no training, and is what actually
removes the O(h) bias. An RBF or learned field over `(face_id, u, v)` buys smoothness
and compression, not correctness.

If pursued, keep it strictly as a **control variate**: `E[F] = E[F - g] + E[g]` with `g`
the learned approximation, so the estimator stays unbiased no matter how bad `g` is. A
learned field used AS the estimate would reintroduce exactly the bias this project has
spent its whole cycle removing.

**Falsified by:** failing to beat bilinear reconstruction at equal cost.

---

## 4. Boundary stress via the fully regularized traction BIE

This is also the missing piece for **mixed (Dirichlet) boundary conditions**, which is
currently the largest capability gap: the solver is pure-Neumann only, so the clamped
block and any real fixture cannot be run.

**Construction.** Extend the same simple-solution subtraction that made the displacement
BIE work, using the constant-stress solution instead of the rigid-body one. Where the
displacement BIE isolates `u` (via `c(y)u(y)`), the traction BIE isolates `t`, which is
what a Dirichlet target needs: the two together ("dual BIE") close the mixed problem
with no penalty -- and deleting the penalty was the point of Phase 2d.

**Already available:** `grad_x_T` is analytic (Phase 2e), which is the ingredient the
hypersingular kernel needs. The `diagonal_block_at` trick that recovers `c(y)`
numerically should have a direct analogue for the traction equation's free term, which
would avoid a second round of solid-angle special-casing.

**Risk.** The hypersingular kernel is the most convention-sensitive object in the
codebase, and this project's history is a history of sign errors. Do not start it
without the rigid-body and constant-stress identities wired up as executable tests
FIRST -- those identities are what caught every previous sign error.

**Falsified by:** boundary stress on the shell disagreeing with the Lame `sigma_rr`,
`sigma_theta` at the walls, where the interior-only caveat currently forces us to stop
short.
