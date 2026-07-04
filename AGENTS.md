# AGENTS.md

## Project: Boundary-Transport Elasticity

This repository implements **Boundary-Transport Elasticity**, a CAD-direct, mesh-free, stochastic solver for 3D static linear elasticity.

The central idea is to avoid both volumetric meshing and conventional deterministic boundary-element assembly. Instead of building a tetrahedral FEM mesh or assembling a dense BEM system, the solver treats elastic response as a **stochastic boundary-transport problem** over the boundary representation of the solid.

The primary implementation target is:

$$
q = b + \mathcal{K}q
$$

not:

$$
Az=b.
$$

All agents working in this repository should preserve that design principle. The codebase should be organized around stochastic boundary sampling, boundary response estimation, cached response fields, and on-demand displacement/strain/stress queries.

---

## 1. High-level project intent

Boundary-Transport Elasticity is motivated by the observation that early-stage computational design often requires evaluating many geometries, many of which may involve large shape changes, discontinuous design-space moves, or topology changes. Conventional structural simulation usually requires converting each candidate geometry into an analysis-quality volume mesh before solving the mechanics problem. That meshing step is often slow, brittle, and difficult to automate.

This project explores a different route:

$$
\text{CAD / B-rep geometry}
\rightarrow
\text{stochastic boundary transport}
\rightarrow
\text{cached elastic boundary response}
\rightarrow
\text{on-demand field queries}
$$

The solver should provide approximate but fast and highly parallel estimates of displacement, displacement gradient, strain, stress, von Mises stress, and uncertainty/variance estimates for stochastic queries.

The long-term design motivation is that fast, noisy physics estimates may enable large design-space exploration before conventional meshing, FEM validation, and local high-fidelity optimization take over. However, this repository should initially focus on the **solver package itself**, not on proving downstream optimization gains.

---

## 2. Core non-negotiable design principle

The primary solver is not a conventional BEM implementation.

Do not implement the primary pipeline as:

$$
\text{boundary discretization}
\rightarrow
\text{dense matrix assembly}
\rightarrow
Az=b
\rightarrow
\text{direct solve or GMRES}.
$$

The mathematical boundary integral identity may be used to derive the transport equation, but the implementation target is the stochastic fixed-point / path-transport form:

$$
q(y)=b(y)+\int_\Gamma K(y,z)q(z)\,dS_z.
$$

The computational target is a Monte Carlo estimator of this boundary equation:

$$
\widehat{q}_{k+1}(y)
=
b(y)
+
\frac{1}{S}
\sum_{s=1}^{S}
\frac{K(y,z_s)\widehat{q}_{k}(z_s)}{p(z_s\mid y)},
\qquad
z_s\sim p(\cdot\mid y).
$$

For CAD-parametric surfaces, the measure factor must be included explicitly:

$$
z_s=S_f(u_s,v_s),
$$

$$
dS = J_f(u_s,v_s)\,du\,dv,
$$

$$
J_f(u,v)=\left\|S_u(u,v)\times S_v(u,v)\right\|.
$$

Then the estimator becomes:

$$
\widehat{q}_{k+1}(y)
=
b(y)
+
\frac{1}{S}
\sum_{s=1}^{S}
\frac{
K(y,S_{f_s}(u_s,v_s))
\widehat{q}_{k}(S_{f_s}(u_s,v_s))
J_{f_s}(u_s,v_s)
}{
p(f_s)p_{f_s}(u_s,v_s\mid y)
}.
$$

The solver should therefore be structured around sampling boundary points, evaluating elastic kernels, querying/interpolating cached boundary response, accumulating stochastic estimates, and updating means, variances, and residual estimates.

---

## 3. Governing physical problem

The target physical model is 3D static, small-strain, isotropic linear elasticity.

Let:

$$
\Omega\subset\mathbb{R}^3
$$

be the solid domain, and let:

$$
\Gamma=\partial\Omega
$$

be its boundary.

The displacement field is:

$$
u:\Omega\rightarrow\mathbb{R}^3.
$$

The strain tensor is:

$$
\varepsilon(u)
=
\frac{1}{2}
\left(
\nabla u+\nabla u^T
\right).
$$

Component-wise:

$$
\varepsilon_{ij}
=
\frac{1}{2}
\left(
\frac{\partial u_i}{\partial x_j}
+
\frac{\partial u_j}{\partial x_i}
\right).
$$

The stress tensor is:

$$
\sigma(u)
=
2\mu\varepsilon(u)
+
\lambda\operatorname{tr}(\varepsilon(u))I.
$$

The Lame parameters are:

$$
\mu=\frac{E}{2(1+\nu)}
$$

and:

$$
\lambda=\frac{E\nu}{(1+\nu)(1-2\nu)}.
$$

The static equilibrium equation is:

$$
\nabla\cdot\sigma(u)=0
\qquad x\in\Omega.
$$

This repository should initially assume zero body force. Body forces may be added later, but they are not part of the initial v1 target.

---

## 4. Boundary conditions

The boundary is split into displacement-prescribed and traction-prescribed regions:

$$
\Gamma=\Gamma_D\cup\Gamma_N,
$$

$$
\Gamma_D\cap\Gamma_N=\emptyset.
$$

On the Dirichlet boundary:

$$
u=\bar{u}
\qquad x\in\Gamma_D.
$$

On the Neumann boundary:

$$
t=\sigma n=\bar{t}
\qquad x\in\Gamma_N.
$$

Here, $n(x)$ is the outward boundary normal and $t(x)$ is the traction vector.

Every boundary sample must be classifiable as either Dirichlet or Neumann. The default boundary condition for unspecified surfaces should usually be traction-free:

$$
t=0.
$$

For structural test cases, at least one sufficiently large Dirichlet patch should be present unless rigid-body modes are handled explicitly.

Avoid pure traction-only test cases at the beginning unless rigid-body nullspace removal is implemented.

---

## 5. Boundary response unknown

The solver does not solve directly for all boundary displacement and all boundary traction. It solves for the missing boundary response.

Define the boundary response unknown:

$$
q(y)=
\begin{cases}
t(y), & y\in\Gamma_D,\\
u(y), & y\in\Gamma_N.
\end{cases}
$$

Interpretation:

- On displacement-prescribed boundaries, displacement $u=\bar{u}$ is known, so the unknown is reaction traction $t$.
- On traction-prescribed boundaries, traction $t=\bar{t}$ is known, so the unknown is displacement $u$.

This definition is central. Every transport update, cache entry, and boundary query must respect it.

Given $q(y)$, the physical boundary fields are reconstructed as:

$$
u(y)=
\begin{cases}
\bar{u}(y), & y\in\Gamma_D,\\
q(y), & y\in\Gamma_N,
\end{cases}
$$

$$
t(y)=
\begin{cases}
q(y), & y\in\Gamma_D,\\
\bar{t}(y), & y\in\Gamma_N.
\end{cases}
$$

---

## 6. Boundary integral representation

The method is derived from the direct boundary integral identity for linear elasticity.

For an interior point $x\in\Omega$:

$$
u(x)
=
\int_{\Gamma}
U(x,y)t(y)\,dS_y
-
\int_{\Gamma}
T(x,y,n_y)u(y)\,dS_y.
$$

Equivalently:

$$
u(x)
=
\int_{\Gamma}
\left[
U(x,y)t(y)
-
T(x,y,n_y)u(y)
\right]dS_y.
$$

Here:

- $U(x,y)$ is the Kelvin displacement kernel.
- $T(x,y,n_y)$ is the elastic traction kernel.
- $n_y$ is the outward normal at the source boundary point $y$.

As $x$ approaches the boundary, this identity induces a coupled boundary equation. For this project, the implementation should abstract that equation into:

$$
q(y)=b(y)+\int_\Gamma K(y,z)q(z)\,dS_z.
$$

The exact definitions of $b$ and $K$ depend on the chosen boundary-response convention and sign convention. Once implemented, they must be documented in the code and tested against analytic problems.

---

## 7. Kelvin displacement kernel

For 3D isotropic linear elasticity, the Kelvin displacement kernel is:

$$
U_{ij}(x,y)
=
\frac{1}{16\pi\mu(1-\nu)}
\left[
(3-4\nu)\frac{\delta_{ij}}{R}
+
\frac{r_i r_j}{R^3}
\right],
$$

where:

$$
r=x-y,
$$

$$
R=\|r\|.
$$

This is a $3\times 3$ matrix. It maps a point force at $y$ into displacement at $x$:

$$
u_i(x)=U_{ij}(x,y)F_j.
$$

Implementation requirements:

- Define and document whether $r=x-y$ or $r=y-x$. The default convention should be $r=x-y$.
- Ensure $U_{ij}=U_{ji}$.
- Ensure $\|U\|\sim 1/R$.
- Handle near-singular evaluation carefully.
- Avoid evaluating kernels at exactly coincident points unless a singular treatment is explicitly implemented.

Suggested API:

```cpp
__host__ __device__
Mat3 kelvin_U(Vec3 x, Vec3 y, Material mat);
```

---

## 8. Elastic traction kernel

The traction kernel is denoted:

$$
T(x,y,n_y).
$$

It maps boundary displacement into the traction-like part of the boundary integral identity. It depends on the target point $x$, source point $y$, outward source normal $n_y$, material parameters, and sign convention.

The traction kernel is the most convention-sensitive part of the implementation. The sign and normal orientation must be documented and tested.

Implementation requirements:

- Use the same $r=x-y$ convention as the Kelvin kernel.
- Use outward source normal $n_y$.
- State clearly whether the implemented $T$ corresponds to the sign convention in:

$$
u(x)
=
\int_\Gamma U(x,y)t(y)dS_y
-
\int_\Gamma T(x,y,n_y)u(y)dS_y.
$$

Suggested API:

```cpp
__host__ __device__
Mat3 kelvin_T(Vec3 x, Vec3 y, Vec3 normal_y, Material mat);
```

Do not hide sign flips in calling code. If a sign is required, place it near the boundary-integral formula implementation and document it.

---

## 9. Boundary-transport kernel

The stochastic solver uses a matrix-valued transport kernel:

$$
K(y,z).
$$

This kernel is derived from the boundary integral identity after substituting the known and unknown boundary components into the boundary equation.

The transport equation is:

$$
q(y)=b(y)+\int_\Gamma K(y,z)q(z)\,dS_z.
$$

The source term $b(y)$ contains only prescribed boundary values: prescribed displacement $\bar{u}$ on $\Gamma_D$ and prescribed traction $\bar{t}$ on $\Gamma_N$.

The kernel $K(y,z)$ transports unknown response values $q(z)$ from one boundary point to another. Because $q$ is vector-valued, $K$ is matrix-valued:

$$
K(y,z)\in\mathbb{R}^{3\times 3}.
$$

Therefore:

$$
K(y,z)q(z)\in\mathbb{R}^{3}.
$$

Implementation requirement:

```cpp
__host__ __device__
TransportEval eval_transport_kernel(
    BoundarySite target,
    BoundarySample source,
    Material mat,
    TransportConvention convention
);
```

The source term should usually be evaluated separately:

```cpp
__host__ __device__
Vec3 eval_boundary_source(BoundarySite target, Material mat);
```

Keep $K$ and $b$ conceptually separate.

---

## 10. CAD-direct boundary representation

The final solver should not require surface triangulation. It should operate on CAD/B-rep boundary surfaces directly when possible.

A CAD face is a parametric surface:

$$
S_f(u,v):D_f\subset\mathbb{R}^2\rightarrow\mathbb{R}^3.
$$

For a sample $(u,v)$:

$$
y=S_f(u,v),
$$

$$
S_u=\frac{\partial S_f}{\partial u},
$$

$$
S_v=\frac{\partial S_f}{\partial v},
$$

$$
J_f(u,v)=\left\|S_u\times S_v\right\|,
$$

$$
n_f(u,v)=\frac{S_u\times S_v}{\left\|S_u\times S_v\right\|}.
$$

A boundary integral becomes:

$$
\int_{\Gamma}F(y)\,dS_y
=
\sum_f
\int_{D_f}
F(S_f(u,v))J_f(u,v)\,du\,dv.
$$

A Monte Carlo estimate is:

$$
\widehat{I}
=
\frac{1}{M}
\sum_{s=1}^{M}
\frac{
F(S_{f_s}(u_s,v_s))J_{f_s}(u_s,v_s)
}{
p(f_s)p_{f_s}(u_s,v_s)
}.
$$

The geometry backend must provide samples with sufficient information to form this estimator.

Required sample structure:

```cpp
struct BoundarySample {
    Vec3 y;
    Vec3 normal;
    double jacobian;
    double pdf;
    double weight; // usually jacobian / pdf, or dS / p
    int face_id;
    Vec2 uv;
    int bc_type;
    Vec3 prescribed_u;
    Vec3 prescribed_t;
};
```

The solver should use `weight` rather than assuming triangles, panels, or uniform sampling.

---

## 11. OpenCASCADE and CUDA boundary

OpenCASCADE is CPU-side. CUDA device kernels should not call OpenCASCADE directly.

The correct architecture is:

$$
\text{OpenCASCADE B-rep}
\rightarrow
\text{CPU face extraction / sampling / preprocessing}
\rightarrow
\text{GPU-friendly boundary sample buffers or face descriptors}
\rightarrow
\text{CUDA transport and query kernels}.
$$

Acceptable implementations:

1. CPU-generated boundary sample cache from exact B-rep evaluation.
2. CPU-generated face descriptors for simple analytic surfaces.
3. GPU-evaluable parametric patches for supported surface types.
4. Later: GPU NURBS/B-spline evaluation.

Initial CAD support should prioritize plane, sphere, cylinder, box, spherical shell, and block with cylindrical hole.

Avoid making general trimmed NURBS support a blocker for the first solver.

---

## 12. Boundary cache

The boundary cache is the solution representation. It stores stochastic estimates of $q(y)$ at sampled boundary sites.

Required cache entry:

```cpp
struct BoundaryCacheEntry {
    Vec3 y;
    Vec3 normal;

    int face_id;
    Vec2 uv;
    int bc_type;

    Vec3 prescribed_u;
    Vec3 prescribed_t;

    Vec3 q_mean;
    Vec3 q_m2;       // for online variance, Welford accumulator
    Vec3 q_var;
    int sample_count;

    double residual_estimate;
};
```

The cache should support initialization from CAD boundary samples, query/interpolation of $\hat{q}(z)$, online mean/variance updates, residual estimates, and save/load to disk.

During transport, when a sampled source point $z$ is not exactly a cache site, the solver must approximate:

$$
\hat{q}(z).
$$

Possible approximations:

1. nearest neighbor,
2. local $k$-nearest weighted average,
3. face-local UV interpolation,
4. radial basis interpolation,
5. recursive path estimation.

Initial implementation may use nearest neighbor or $k$-nearest interpolation, but this must be clearly marked as an approximation.

---

## 13. Stochastic fixed-point boundary solver

The first primary solver should be the stochastic fixed-point iteration.

For every boundary cache site $y_i$:

$$
\widehat{q}_{k+1}(y_i)
=
b(y_i)
+
\frac{1}{S}
\sum_{s=1}^{S}
\frac{K(y_i,z_s)\widehat{q}_k(z_s)}{p(z_s\mid y_i)}.
$$

If CAD sampling uses parametric faces:

$$
z_s=S_{f_s}(u_s,v_s),
$$

then:

$$
\widehat{q}_{k+1}(y_i)
=
b(y_i)
+
\frac{1}{S}
\sum_{s=1}^{S}
\frac{
K(y_i,z_s)\widehat{q}_k(z_s)J_{f_s}(u_s,v_s)
}{
p(f_s)p_{f_s}(u_s,v_s\mid y_i)
}.
$$

Use relaxation:

$$
q_{k+1}
\leftarrow
(1-\alpha)q_k
+
\alpha
\left[
b+\widehat{\mathcal{K}q_k}
\right],
$$

with:

$$
0<\alpha\leq 1.
$$

The implementation should expose:

```cpp
struct TransportOptions {
    int iterations;
    int samples_per_site;
    double relaxation;
    uint64_t seed;
    SamplingStrategy sampling_strategy;
    bool estimate_residual;
};
```

CUDA kernel shape:

- one block per boundary cache site, or one warp per boundary cache site for lighter workloads,
- one or more random samples per thread,
- reduce contributions within block/warp.

Do not design this as dense matrix multiplication.

---

## 14. Boundary path tracer

In addition to fixed-point iteration, the solver may implement a recursive/path estimator.

The transport equation:

$$
q=b+\mathcal{K}q
$$

has the formal expansion:

$$
q=b+\mathcal{K}b+\mathcal{K}^2b+\mathcal{K}^3b+\cdots.
$$

A path is:

$$
\omega=(y_0,y_1,\ldots,y_L),
$$

with:

$$
y_{\ell+1}\sim p(\cdot\mid y_\ell).
$$

The throughput is:

$$
W_0=I,
$$

$$
W_{\ell+1}
=
W_\ell
\frac{K(y_\ell,y_{\ell+1})}{p(y_{\ell+1}\mid y_\ell)}.
$$

For CAD-parametric samples:

$$
W_{\ell+1}
=
W_\ell
\frac{
K(y_\ell,y_{\ell+1})J(y_{\ell+1})
}{
p(f_{\ell+1})p_{f_{\ell+1}}(u_{\ell+1},v_{\ell+1}\mid y_\ell)
}.
$$

The path estimator is:

$$
\widehat{q}(y_0)
=
\sum_{\ell=0}^{L}
W_\ell b(y_\ell).
$$

Use Russian roulette or fixed max depth.

If Russian roulette continuation probability is $p_c$, then when the path continues:

$$
W\leftarrow \frac{W}{p_c}.
$$

Path tracing mode is expected to be higher-variance than fixed-point cache iteration. It is experimental unless validation shows otherwise.

---

## 15. Interior field queries

Once the boundary response $q$ is available or estimable, reconstruct boundary displacement and traction:

$$
u(y)=
\begin{cases}
\bar{u}(y), & y\in\Gamma_D,\\
q(y), & y\in\Gamma_N,
\end{cases}
$$

$$
t(y)=
\begin{cases}
q(y), & y\in\Gamma_D,\\
\bar{t}(y), & y\in\Gamma_N.
\end{cases}
$$

Interior displacement:

$$
u(x)
=
\int_\Gamma
\left[
U(x,y)t(y)
-
T(x,y,n_y)u(y)
\right]dS_y.
$$

Monte Carlo query estimator:

$$
\widehat{u}(x)
=
\frac{1}{M}
\sum_{s=1}^{M}
\frac{
\left[
U(x,y_s)t(y_s)
-
T(x,y_s,n_s)u(y_s)
\right]
J_s
}{
p(f_s)p_{f_s}(u_s,v_s)
}.
$$

For strain/stress, estimate the displacement gradient:

$$
\nabla u(x)
=
\int_\Gamma
\left[
\nabla_x U(x,y)t(y)
-
\nabla_x T(x,y,n_y)u(y)
\right]dS_y.
$$

Then:

$$
\varepsilon(x)
=
\frac{1}{2}
\left(
\nabla u(x)+\nabla u(x)^T
\right),
$$

$$
\sigma(x)
=
2\mu\varepsilon(x)
+
\lambda\operatorname{tr}(\varepsilon(x))I.
$$

Von Mises stress:

$$
\sigma_{\mathrm{vm}}
=
\sqrt{
\frac{1}{2}
\left[
(\sigma_{11}-\sigma_{22})^2
+
(\sigma_{22}-\sigma_{33})^2
+
(\sigma_{33}-\sigma_{11})^2
+
6(\sigma_{12}^2+\sigma_{23}^2+\sigma_{13}^2)
\right]
}.
$$

Query output must include uncertainty estimates when running in stochastic mode.

Suggested output structure:

```cpp
struct QueryOutput {
    Vec3 u_mean;
    Vec3 u_var;

    Mat3 grad_u_mean;
    Mat3 grad_u_var;

    SymMat3 strain_mean;
    SymMat3 stress_mean;

    double von_mises_mean;
    double von_mises_var;

    int sample_count;
};
```

---

## 16. Sampling strategies

The solver quality depends heavily on sampling.

Required baseline strategies:

1. uniform area sampling over the whole boundary,
2. face-area proportional sampling,
3. distance-weighted sampling,
4. kernel-norm approximate importance sampling,
5. mixture sampling.

A generic mixture can be:

$$
p(z\mid y)
=
\sum_{m=1}^{M}
\alpha_m p_m(z\mid y),
$$

with:

$$
\sum_m \alpha_m=1.
$$

The estimator must divide by the actual mixture pdf:

$$
\frac{F(z)}{p(z\mid y)}.
$$

Do not sample from one distribution and divide by another.

For interior query at $x$, useful sampling distributions include:

$$
p(z\mid x)\propto \frac{1}{\|x-z\|^2+\epsilon}
$$

and:

$$
p(z\mid x)\propto \|U(x,z)\|+\|T(x,z,n_z)\|.
$$

For boundary transport from $y$, useful distributions include:

$$
p(z\mid y)\propto \|K(y,z)\|.
$$

All sampling strategies must return both the sample and the correct pdf or integration weight.

---

## 17. Variance estimation

Every stochastic estimate should track variance.

For a vector-valued estimate:

$$
\hat{a}
=
\frac{1}{M}
\sum_{s=1}^{M} a_s,
$$

track component-wise sample variance:

$$
\widehat{\operatorname{Var}}[a_i]
=
\frac{1}{M-1}
\sum_{s=1}^{M}
(a_{s,i}-\bar{a}_i)^2.
$$

The variance of the mean is:

$$
\widehat{\operatorname{Var}}[\bar{a}_i]
=
\frac{\widehat{\operatorname{Var}}[a_i]}{M}.
$$

Use Welford online accumulation for numerical stability.

For a cache entry, keep mean, second moment accumulator, variance, and sample count.

For a query point, report estimate, variance, standard error, and sample count.

The package should expose variance because uncertainty is part of the value proposition of stochastic simulation.

---

## 18. Convergence assumptions and warnings

The fixed-point form:

$$
q=b+\mathcal{K}q
$$

is well behaved only if the induced operator behaves like a contraction or is otherwise stabilized.

In operator terms, a sufficient condition is:

$$
\rho(\mathcal{K})<1,
$$

where $\rho$ is the spectral radius.

In practice, this may not hold automatically. Therefore, the solver must include stabilization mechanisms:

- relaxation,
- residual monitoring,
- variance monitoring,
- sample count increase,
- cache smoothing,
- control variates,
- path termination,
- clamping only as a debug feature, not as a physically justified fix.

The code should never silently hide divergence. Report residual estimate, update norm, variance growth, invalid samples, near-singular kernel evaluations, and maximum path throughput.

If a case diverges, the solver should say so.

---

## 19. Near-singular and singular behavior

The kernels become singular or nearly singular when source and target points are close:

$$
x\rightarrow y.
$$

The Kelvin displacement kernel behaves like:

$$
U(x,y)\sim \frac{1}{R}.
$$

Derivative kernels and traction kernels are more singular.

Rules:

1. Avoid evaluating kernels at exactly coincident points.
2. Track minimum source-target distance.
3. Use near-field special handling if required.
4. Do not trust stress queries exactly on the boundary in early versions.
5. Prefer interior query points with a nonzero clearance from $\Gamma$.
6. Report when a query is too close to the boundary.

Initial implementation may use epsilon regularization, but it must be marked as numerical regularization, not as a physically exact treatment.

---

## 20. Validation requirements

Because the primary solver does not implement BEM assembly, validation must rely on analytic elasticity cases and external FEM references.

Required validation cases:

### 20.1 Kelvin point-force kernel

Validate the fundamental solution:

$$
u_i(x)=U_{ij}(x,y)F_j.
$$

Check:

$$
U_{ij}=U_{ji},
$$

$$
\|U\|\sim 1/R.
$$

### 20.2 Rigid translation and rotation

Rigid translation:

$$
u(x)=c
$$

should imply:

$$
\varepsilon=0,\qquad \sigma=0.
$$

Rigid rotation:

$$
u(x)=\omega\times x
$$

should also imply:

$$
\varepsilon=0,\qquad \sigma=0.
$$

### 20.3 Affine displacement

For:

$$
u(x)=Ax,
$$

expected:

$$
\nabla u=A,
$$

$$
\varepsilon=\frac{1}{2}(A+A^T),
$$

$$
\sigma=2\mu\varepsilon+\lambda\operatorname{tr}(\varepsilon)I.
$$

### 20.4 Thick spherical shell under pressure

Geometry:

$$
a\le r\le b.
$$

Boundary pressures:

$$
p_i,\quad p_o.
$$

Analytic form:

$$
u_r(r)=Ar+\frac{B}{r^2},
$$

$$
\sigma_{rr}(r)=C-\frac{D}{r^3},
$$

$$
\sigma_{\theta\theta}(r)=\sigma_{\phi\phi}(r)=C+\frac{D}{2r^3}.
$$

This is the most important early 3D benchmark.

### 20.5 Tensile block

Compare displacement and stress against an external FEM solution.

### 20.6 Block with cylindrical hole

Compare stress concentration qualitatively and against external FEM.

For stochastic convergence, check whether error decreases approximately like:

$$
O(M^{-1/2}).
$$

---

## 21. Recommended implementation order

Implement in this order:

1. Material model and tensor utilities.
2. Kelvin displacement kernel.
3. Traction kernel.
4. Strain/stress recovery.
5. Analytic primitive boundary sampler.
6. Boundary condition classification.
7. Boundary cache initialization.
8. Boundary source term $b(y)$.
9. Transport kernel $K(y,z)$.
10. Stochastic fixed-point update on CPU.
11. Stochastic fixed-point update on CUDA.
12. Interior displacement query.
13. Interior strain/stress query.
14. Variance estimation.
15. Boundary path tracer.
16. CAD/OpenCASCADE preprocessing.
17. External validation harness.
18. CLI and package interface.

Do not start with arbitrary STEP files. Start with analytic primitives.

Recommended first geometries:

1. sphere,
2. spherical shell,
3. box,
4. cylinder,
5. block with cylindrical hole,
6. filleted bracket.

Recommended first load cases:

1. prescribed affine displacement,
2. pressure on spherical shell,
3. clamped block with opposite traction,
4. tensile block with hole.

---

## 22. File/module expectations

Suggested repository layout:

```text
boundary_transport_elasticity/
  core/
    material.h
    vec_math.h
    tensors.h
    random.h

  kernels/
    kelvin.cuh
    traction.cuh
    kernel_derivatives.cuh
    transport_kernel.cuh

  geometry/
    boundary_geometry.h
    analytic_surfaces.h
    analytic_surfaces.cpp
    occ_brep_loader.cpp
    boundary_sampler.cpp
    bc_selectors.cpp

  cache/
    boundary_cache.h
    boundary_cache.cu
    cache_interpolation.cu
    cache_io.cpp

  transport/
    stochastic_fixed_point.cu
    boundary_path_tracer.cu
    residual_estimator.cu

  query/
    field_query.cu
    stress_recovery.cu
    variance_estimator.cu

  validation/
    kelvin_tests.cpp
    affine_field_tests.cpp
    spherical_shell_tests.cpp
    fem_compare_io.cpp

  cli/
    bte_solve.cpp
    bte_query.cpp
    bte_benchmark.cpp

  examples/
    sphere/
    spherical_shell/
    tensile_block/
    hole_block/
    bracket/
```

Keep mathematical kernels separate from geometry and sampling code. This allows isolated testing.

---

## 23. CLI expectations

A typical workflow should eventually look like:

```bash
bte solve case.yaml
bte query solution.bte points.csv --out fields.csv
bte benchmark spherical_shell.yaml
```

Example case file:

```yaml
geometry:
  type: analytic_spherical_shell
  inner_radius: 0.5
  outer_radius: 1.0

material:
  E: 1.0
  nu: 0.3

boundary_conditions:
  - selector:
      type: radius
      value: 0.5
    kind: neumann
    value: [-pressure_normal]

  - selector:
      type: radius
      value: 1.0
    kind: neumann
    value: [0, 0, 0]

boundary_transport:
  mode: stochastic_fixed_point
  cache_sites: 200000
  samples_per_site: 64
  iterations: 100
  relaxation: 0.2
  seed: 1234

query:
  samples_per_point: 2048
  outputs:
    - displacement
    - strain
    - stress
    - von_mises
    - variance
```

Exact YAML schema may change, but the conceptual fields should remain.

---

## 24. Agent coding rules

When contributing code, follow these rules:

1. Do not introduce a dense BEM assembly path as the primary solver.
2. Do not make surface triangulation mandatory.
3. Do not hide geometry assumptions inside solver kernels.
4. Do not call OpenCASCADE from CUDA device code.
5. Every stochastic sample must carry the correct pdf or integration weight.
6. Every kernel convention must document $r=x-y$ or $r=y-x$.
7. Every traction-kernel sign must be documented.
8. Every boundary point must have a boundary-condition classification.
9. Every stochastic estimate should expose sample count and variance.
10. Every benchmark should report error, variance, runtime, and sample count.
11. Avoid stress queries exactly on boundaries unless a special boundary-stress method is implemented.
12. Avoid point loads in early validation; use distributed tractions.
13. Avoid near-incompressible materials early; use $\nu=0.3$ by default.
14. Prefer nondimensional tests with $E=1$, $\nu=0.3$.
15. Keep CPU reference versions of kernels even if the solver is CUDA-first.
16. Keep validation cases small, analytic, and reproducible.
17. If a case diverges, report divergence instead of clamping silently.

---

## 25. Known technical risks

### 25.1 Operator convergence

The fixed-point equation may not be contractive:

$$
q=b+\mathcal{K}q.
$$

Relaxation and variance control may be necessary.

### 25.2 High variance

Elastic kernels are vector-valued, matrix-valued, and signed. Monte Carlo cancellation may be severe.

### 25.3 Traction kernel sensitivity

The traction kernel is singular and sign-sensitive. Many early bugs will likely come from normal orientation or sign convention errors.

### 25.4 Boundary cache bias

Cache interpolation introduces bias. Nearest-neighbor cache lookup is easy but crude.

### 25.5 CAD trimming

Trimmed NURBS surfaces complicate uniform sampling and pdf calculation.

### 25.6 Stress recovery

Stress requires displacement derivatives and is more sensitive than displacement.

### 25.7 Rigid-body modes

Pure Neumann problems have rigid-body null modes. Avoid them initially.

---

## 26. Definition of v1.0 success

A successful v1.0 does not need to prove design-optimization gains.

A successful v1.0 should demonstrate:

1. CAD-direct or analytic-boundary stochastic sampling.
2. No volumetric mesh.
3. No required surface triangulation.
4. Stochastic fixed-point boundary response estimation.
5. Boundary response cache with variance.
6. On-demand displacement, strain, stress, and von Mises queries.
7. Validation on analytic elasticity cases.
8. External FEM comparison for engineering cases.
9. CUDA acceleration of boundary transport and queries.
10. Clear documentation of assumptions, limitations, and convergence behavior.

The final project description should be:

> Boundary-Transport Elasticity is a CUDA-accelerated, CAD-direct stochastic simulation package for 3D linear elasticity. It avoids volumetric meshing and conventional boundary-element assembly by estimating elastic boundary response through Monte Carlo boundary transport, then providing on-demand displacement, strain, and stress queries with uncertainty estimates.

---

## 27. Non-goals for initial versions

The initial version should not attempt:

- nonlinear elasticity,
- large deformation,
- contact,
- friction,
- dynamics,
- plasticity,
- fracture,
- near-incompressible robustness,
- certified FEM replacement,
- production-grade CAD healing,
- arbitrary trimmed NURBS GPU evaluation,
- topology optimization proof,
- design optimization benchmarking.

These may be future directions, but they should not distract from the first solver.

---

## 28. Minimal first working demo

The first working demo should be:

$$
\text{spherical shell}
+
\text{pressure load}
+
\text{stochastic boundary transport}
+
\text{radial displacement/stress queries}
+
\text{analytic comparison}.
$$

Required output:

- radial displacement $u_r(r)$,
- radial stress $\sigma_{rr}(r)$,
- hoop stress $\sigma_{\theta\theta}(r)$,
- stochastic variance,
- convergence plot versus sample count,
- runtime.

This case should be the first serious validation target because it has smooth geometry, known analytic structure, and nontrivial stress.

---

## 29. Summary for agents

When in doubt, remember the solver identity:

$$
\boxed{
q(y)=b(y)+\int_\Gamma K(y,z)q(z)\,dS_z
}
$$

and the implementation identity:

$$
\boxed{
\widehat{q}_{k+1}(y)
=
b(y)
+
\frac{1}{S}
\sum_s
\frac{
K(y,z_s)\widehat{q}_k(z_s)
}{
p(z_s\mid y)
}
}
$$

Everything in this repository should support that equation.

The project is not "BEM but faster."

The project is:

$$
\boxed{
\text{CAD-direct stochastic boundary transport for linear elasticity.}
}
$$
