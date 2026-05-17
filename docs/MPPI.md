# Trajectory-Space MPPI on S²

## Overview

A spacecraft sensor's **pointing direction** is a unit vector $x_t \in S^2$. Rather than optimizing a sequence of controls that propagate dynamics forward, this formulation optimizes the **pointing trajectory** $X = [x_0, x_1, \ldots, x_T]$ directly. Each waypoint is independently perturbed on the sphere, costs are evaluated on the perturbed trajectories, and the nominal is updated via weighted noise blending.

This is closely related to **STOMP** (Stochastic Trajectory Optimization for Motion Planning), adapted to Riemannian geometry on $S^2$. See `docs/theory.md` for the KL-regularized optimal control derivation that grounds the MPPI weights.

---

## 1. Optimization Variable

The full trajectory of pointing directions:

$$
X = [x_0, x_1, \ldots, x_T], \quad x_t \in S^2, \quad \|x_t\| = 1
$$

There is no explicit dynamical model — smoothness is enforced by the cost function via a geodesic slew penalty.

---

## 2. Trajectory Perturbation

At each MPPI iteration, $K$ perturbed trajectories are sampled. For each waypoint $t$, Gaussian noise is drawn in $\mathbb{R}^3$ and projected onto the tangent space at the nominal point $\bar{x}_t$:

$$
w_t^{(k)} \sim \mathcal{N}(0, \sigma^2 I_3)
$$

$$
\epsilon_t^{(k)} = w_t^{(k)} - \left(w_t^{(k)\top} \bar{x}_t\right)\bar{x}_t \in T_{\bar{x}_t}S^2
$$

Each perturbed waypoint is obtained via the exponential map:

$$
x_t^{(k)} = \exp_{\bar{x}_t}\!\left(\epsilon_t^{(k)}\right) = \cos\!\left(\|\epsilon_t^{(k)}\|\right)\bar{x}_t + \sin\!\left(\|\epsilon_t^{(k)}\|\right)\frac{\epsilon_t^{(k)}}{\|\epsilon_t^{(k)}\|}
$$

All $T+1$ waypoints (including $x_0$) are perturbed independently, giving trajectories $X^{(k)} \in (S^2)^{T+1}$.

---

## 3. Cost Function

Each trajectory is assigned a scalar cost composed of composable terms.

### 3.1 Slew Cost

Penalizes large angular steps between adjacent waypoints:

$$
J_{\text{slew}}(X) = \sum_{t=0}^{T-1} d_g(x_t,\, x_{t+1})^2
$$

where $d_g(a, b) = \arccos(a^\top b)$ is the geodesic distance on $S^2$.

### 3.2 FOV Visibility Cost

Models the observability of $N$ targets from a satellite with a cone-shaped field of view. At each timestep $t$, target $n$ is **detectable** if:

1. **Apparent magnitude** is below the sensor limit ($m < m_{\lim}$):

$$
m_{n,t} = m_\odot - 2.5\log_{10}\!\left(\frac{d^2}{\zeta_{n,t}^2}\left(\frac{\alpha_{\text{spec}}}{4} + \alpha_{\text{diff}}\,p(\psi_{n,t})\right)\right)
$$

where $\zeta_{n,t}$ is the observer–target distance, $\psi_{n,t}$ is the solar phase angle, and $p(\psi)$ is the Lambertian phase function:

$$
p(\psi) = \frac{2}{3\pi}\left(\sin\psi + (\pi - \psi)\cos\psi\right)
$$

2. **Target direction falls within the FOV cone**:

$$
\bar{x}_t \cdot \hat{r}_{n,t}^{\text{OT}} > \cos\theta_{\text{FOV}}
$$

For each detectable target at each timestep, a centroiding reward is accumulated:

$$
r_{k,n,t} = \mathbf{1}[\text{visible}_{k,n,t}] \cdot \frac{\theta_{\text{FOV}} - d_g(x_t^{(k)},\,\hat{r}_{n,t}^{\text{OT}})}{\theta_{\text{FOV}}}
$$

This reward is 1 when the pointing is perfectly centroided on the target, 0 at the FOV edge, and 0 outside. The cost is the negative sum over all targets and timesteps:

$$
J_{\text{vis}}(X^{(k)}) = -\sum_{n,t} r_{k,n,t}
$$

### 3.3 Total Cost

$$
J = \alpha\,J_{\text{slew}} + J_{\text{vis}}
$$

---

## 4. MPPI Update

Each perturbed trajectory receives an importance weight:

$$
\tilde{w}_k = \exp\!\left(-\frac{J^{(k)} - \min_j J^{(j)}}{\lambda}\right), \qquad w_k = \frac{\tilde{w}_k}{\sum_j \tilde{w}_j}
$$

The temperature $\lambda$ controls selectivity: lower $\lambda$ concentrates weight on the lowest-cost trajectory.

The nominal trajectory is updated by adding the weighted noise and normalizing back to $S^2$:

$$
\bar{x}_t \leftarrow \frac{\bar{x}_t + \sum_k w_k\,\epsilon_t^{(k)}}{\left\|\bar{x}_t + \sum_k w_k\,\epsilon_t^{(k)}\right\|}
$$

This is the original MPPI additive formula applied pointwise in trajectory space; normalization projects each waypoint back onto the manifold.

---

## Key Properties

- **Gradient-free** — pure sampling; handles discontinuous and non-smooth costs
- **Manifold-consistent** — noise lives in $T_{\bar{x}_t}S^2$; waypoints stay on $S^2$ exactly
- **Composable costs** — cost functions are plain callables `(K, T+1, 3) -> (K,)`, combined by the user
- **Dense visibility signal** — centroiding reward provides a smooth gradient proxy inside the FOV, not just a binary in/out indicator
- **No dynamics model required** — smoothness enforced by cost; dynamics can be added as additional cost terms

---

## Astrodynamics Demo

`scripts/run_fov_demo.py` places the observer on an **NRHO** (Near-Rectilinear Halo Orbit) and tracks a target on a **DRO** (Distant Retrograde Orbit), both propagated in the **CR3BP** (Circular Restricted Three-Body Problem) via a Heyoka Taylor integrator.

The sun moves in the synodic frame at retrograde angular velocity:

$$
\omega_s = \frac{2\pi}{T_{\text{year}}} - 1 \quad [\text{rad/TU}]
$$

MPPI optimizes the NRHO satellite's pointing trajectory over one orbital period to maximize time-on-target and centroiding quality, subject to the apparent magnitude constraint.
