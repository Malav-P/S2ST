# MPPI-ST: Spacecraft Pointing Optimization on S²

Trajectory optimization for spacecraft sensor pointing on the unit sphere $S^2$, with two complementary formulations: a gradient-free sampling approach (MPPI) and a gradient-based approach (iLQR / adjoint).

---

## Problem Setup

A spacecraft sensor's **pointing direction** is a unit vector $x \in S^2$. The goal is to find a sequence of pointing directions over a horizon $T$ that maximizes target visibility while minimizing slew cost.

---

## Formulation 1: Trajectory-Space MPPI

**Optimization variable:** the full pointing trajectory $X = [x_0, \ldots, x_T]$, $x_t \in S^2$.

**How it works:** $K$ perturbed trajectories are sampled by injecting tangent-space Gaussian noise at each waypoint via the $S^2$ exponential map. Each trajectory is scored by a cost function, and the nominal is updated as the importance-weighted average of the noise — no gradients required.

**Cost terms:**
- *Slew cost* — penalizes large geodesic steps: $\sum_t d_g(x_t, x_{t+1})^2$
- *FOV visibility cost* — rewards centroiding on detectable targets inside a cone-shaped field of view, gated by apparent magnitude

**Key properties:**
- Gradient-free; handles non-smooth and discontinuous costs
- Waypoints stay on $S^2$ exactly (tangent-space noise + exp map)
- Cost functions are composable callables `(K, T+1, 3) -> (K,)`

See [`docs/MPPI.md`](docs/MPPI.md) for the full formulation and [`docs/theory.md`](docs/theory.md) for the KL-regularized optimal control derivation.

---

## Formulation 2: iLQR / Adjoint on S²

**Optimization variable:** control sequence $u_0, \ldots, u_{T-1}$, $u_k \in \mathbb{R}^3$ (angular velocities).

**Dynamics:** the pointing direction is propagated exactly on $S^2$ via the SO(3) exponential map:

$$
x_{k+1} = \exp(\Delta t\,[u_k]_\times)\,x_k
$$

**Cost:** log-sum-exp over target alignments rewards soft attention across multiple targets, plus a quadratic control penalty:

$$
\ell(x_k, u_k) = -\frac{1}{\beta}\log\sum_i \exp\!\left(\beta\, x_k^\top x_k^{(i)}\right) + u_k^\top R\, u_k
$$

**Key properties:**
- Exact Jacobians available in closed form ($A_k = R_k$, $B_k = -\Delta t\,[x_{k+1}]_\times J_L(\Delta t\, u_k)$)
- Unit norm preserved exactly at every step
- Smooth cost enables gradient-based optimization via iLQR (second-order) or the adjoint method (first-order)

See [`docs/iLQR.md`](docs/iLQR.md) for the full formulation and Jacobians, and [`docs/adjoint.md`](docs/adjoint.md) for the adjoint gradient method.

---

## Project Structure

```
src/mppi_st/
    config.py       — MPPIConfig dataclass (K, T, sigma, lambda_mppi)
    rollout.py      — perturb_trajectory(): tangent-space noise + exp_map
    controller.py   — mppi_weights(), mppi_update(), mppi_step()
    cost.py         — slew_cost, fov_visibility_cost, tracking_cost, ...
    simulate.py     — optimize(), simulate_open_loop()
    dynamics.py     — CR3BP integrator, gen_state_history(), get_sun_trajectory()
    geometry.py     — exp_map, project_to_tangent, normalize

docs/
    MPPI.md            — trajectory-space MPPI formulation
    iLQR.md            — iLQR formulation with SO(3) Jacobians
    adjoint.md         — adjoint gradient method (first-order, exact, no Hessian)
    greedy_baseline.md — greedy LSE controller derivation and comparison
    theory.md          — KL-regularized optimal control derivation

scripts/
    run_demo.py                — basic MPPI pointing demo on S²
    run_fov_demo.py            — full astrodynamics FOV tracking demo
    test_sphere_dynamics.py    — SO(3) dynamics visualization on S²
    compare_greedy_adjoint.py  — greedy vs adjoint gradient method comparison
```
