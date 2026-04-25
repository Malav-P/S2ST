# MPPI on the Unit Sphere for Active Sensing

## 1. Problem Setup
We consider a spacecraft (or sensor platform) whose **pointing direction** is modeled as a unit vector on the sphere:

$$
x_t \in S^2, \quad \|x_t\| = 1
$$

The goal is to control the pointing direction over time in order to:
- Maximize visibility of targets in a field-of-view (FOV)
- Minimize control effort (slew cost)

This is formulated as a **sampling-based optimal control problem** solved using MPPI.

---

## 2. State and Control Representation

### State
The state is the pointing direction:
$$
x_t \in S^2
$$

### Control
Control is defined in the **tangent space of the sphere**:
$$
u_t \in T_{x_t}S^2
$$

This represents an instantaneous rotational / pointing change.

---

## 3. Dynamics (Geodesic Update)
The system evolves on the sphere using the exponential map:

$$
x_{t+1} = \exp_{x_t}(u_t)
$$

Equivalent closed-form update:

$$
x_{t+1} = \cos(\|u_t\|) x_t + \sin(\|u_t\|) \frac{u_t}{\|u_t\|}
$$

This ensures:
- The state remains on the unit sphere
- Motion follows geodesics (great circles)

---

## 4. Control Sampling in MPPI

At each iteration, MPPI samples K control trajectories.

### Noise model
We sample Gaussian noise in ambient space:
$$
w \sim \mathcal{N}(0, \sigma^2 I)
$$

Then project onto tangent space:
$$
u_t = w - (w^\top x_t) x_t
$$

This produces valid tangent-space controls.

---

## 5. Rollout Procedure
For each sampled trajectory k:

1. Initialize state: \(x_0\)
2. For t = 0...T:
   - Sample control: \(u_t^{(k)}\)
   - Propagate dynamics using geodesic update
   - Evaluate FOV visibility of targets

---

## 6. Cost Function
Each trajectory is assigned a cost composed of two terms:

### 6.1 Control (Slew) Cost
Penalizes aggressive pointing changes:
$$
J_{\text{ctrl}} = \sum_t \|u_t\|^2
$$

---

### 6.2 Visibility Cost / Reward
Encourages observing unique targets:
$$
J_{\text{vis}} = -\lambda \cdot |S|
$$
where:
- \(S\) = set of unique targets observed during rollout

---

### 6.3 Total Cost
$$
J = J_{\text{ctrl}} + J_{\text{vis}}
$$

---

## 7. MPPI Update Rule

Each trajectory receives weight:
$$
w_k = \exp(-J_k / \lambda_{\text{MPPI}})
$$

The nominal control sequence is updated as:
$$
\bar{u}_t \leftarrow \bar{u}_t + \frac{\sum_k w_k \epsilon_t^{(k)}}{\sum_k w_k}
$$

where \(\epsilon_t^{(k)}\) is the sampled noise.

---

## 8. Key Properties of the Method

### Advantages
- No need for gradients
- Handles discontinuous visibility rewards
- Naturally supports trajectory-level objectives
- Geometrically consistent control on \(S^2\)

### Challenges
- Visibility cost is non-smooth and discrete
- Requires sufficient sampling for stability
- Performance depends on noise scale and horizon

---

## 9. Interpretation

This method can be viewed as:

> Sampling-based optimal control on a Riemannian manifold (the sphere), where the objective is active sensing / coverage maximization under energy constraints.

It is closely related to:
- Active vision planning
- Coverage control
- Sampling-based MPC (MPPI / CEM)

---

## 10. Summary

We formulate spacecraft pointing as a **geometric MPPI problem on the unit sphere**, where:
- Controls are tangent-space perturbations
- Dynamics evolve via geodesic updates
- Costs combine slew energy and visibility coverage

This provides a neural-network-free framework for active sensing and trajectory optimization on manifolds.



## TODO:
- develop a cost model that places the satellite along an orbit, and calculate targets in FOV