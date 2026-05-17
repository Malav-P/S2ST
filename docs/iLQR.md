
# iLQR Formulation for Multi-Target Pointing on the Unit Sphere

## State and Control

The pointing direction is modeled as a unit vector:

$$
x_k \in \mathbb{S}^2, \qquad \|x_k\| = 1
$$

where $x_k$ represents the sensor pointing direction at timestep $k$.

The control is angular velocity:

$$
u_k \in \mathbb{R}^3
$$

---

## Discrete Dynamics

To preserve the unit norm exactly, propagate the state using the exponential map on $SO(3)$:

$$
x_{k+1} = f(x_k,u_k) = \exp(\Delta t [u_k]_\times)x_k
$$

where the skew-symmetric matrix is:

$$
[u]_\times =
\begin{bmatrix}
0 & -u_3 & u_2 \\
u_3 & 0 & -u_1 \\
-u_2 & u_1 & 0
\end{bmatrix}
$$

This guarantees:

$$
\|x_{k+1}\| = 1
$$

---

## Target Set

At each timestep $k$, assume there are $N_k$ target directions:

$$
x_k^{(i)} \in \mathbb{S}^2, \qquad i=1,\dots,N_k
$$

---

## Similarity Score

The alignment score between the current pointing direction and target $i$ is:

$$
s_i(x_k) = x_k^\top x_k^{(i)}
$$

Since both vectors are unit norm:

$$
s_i(x_k) = \cos(\theta_i)
$$

where $\theta_i$ is the angular separation.

---

## Log-Sum-Exp Multi-Target Cost

The running cost is:

$$
\ell(x_k,u_k) =
-\frac{1}{\beta}
\log\left(
\sum_{i=1}^{N_k}
\exp\left(\beta x_k^\top x_k^{(i)}\right)
\right)
+
u_k^\top R u_k
$$

where:

- $\beta > 0$: softmax sharpness parameter
- $R \succ 0$: control penalty matrix

Interpretation:

- first term rewards pointing toward the best-aligned target(s)
- second term penalizes excessive angular motion

---

## Full Optimal Control Problem

$$
\min_{u_0,\dots,u_{T-1}}
\sum_{k=0}^{T-1}\ell(x_k,u_k)+\ell_T(x_T)
$$

subject to:

$$
x_{k+1}=f(x_k,u_k)
$$

$$
x_0 \text{ given}
$$

---

## Softmax Weights

Define:

$$
p_i(x_k)=
\frac{\exp(\beta x_k^\top x_k^{(i)})}
{\sum_j \exp(\beta x_k^\top x_k^{(j)})}
$$

These weights act like soft attention over targets.

---

## Exact Cost Gradient

The state gradient of the LSE term is:

$$
\frac{\partial \ell}{\partial x_k}
=
-\sum_{i=1}^{N_k} p_i(x_k)x_k^{(i)}
$$

This can be interpreted as the negative attention-weighted target direction.

---

## Dynamics Jacobians for iLQR

The Jacobians below are the **first-order** terms $A_k = \partial f/\partial x_k$ and $B_k = \partial f/\partial u_k$ used by iLQR (the Gauss-Newton approximation of DDP). Full DDP would additionally require the second-order tensor terms $V'_x \cdot f_{uu}$ and $V'_x \cdot f_{ux}$, which are dropped here. Because our dynamics are linear in $x$ ($f_{xx} = 0$), that particular term is exact; the $f_{uu}$ and $f_{ux}$ omissions are the actual approximation.

## Dynamics Jacobians

### State Jacobian

Let:

$$
R_k = \exp(\Delta t [u_k]_\times)
$$

Then:

$$
A_k = \frac{\partial f}{\partial x_k} = R_k
$$

---

### Control Jacobian

Let:

$$
\theta_k = \Delta t u_k
$$

Then:

$$
B_k =
\frac{\partial f}{\partial u_k}
=
-\Delta t [x_{k+1}]_\times J_L(\theta_k)
$$

where:

$$
x_{k+1} = R_k x_k
$$

and $J_L(\theta)$ is the left Jacobian of $SO(3)$:

$$
J_L(\theta)=
I
+\frac{1-\cos\|\theta\|}{\|\theta\|^2}[\theta]_\times
+\frac{\|\theta\|-\sin\|\theta\|}{\|\theta\|^3}[\theta]_\times^2
$$

---

## Final Compact Formulation

$$
\begin{aligned}
\min_{u_{0:T-1}} \quad &
\sum_{k=0}^{T-1}
\left[
-\frac1\beta
\log\sum_i \exp(\beta x_k^\top x_k^{(i)})
+u_k^\top R u_k
\right]
+\ell_T(x_T)
\\
\text{s.t.}\quad &
x_{k+1}=\exp(\Delta t [u_k]_\times)x_k
\\
& x_k\in \mathbb{S}^2
\end{aligned}
$$

with iLQR Jacobians (first-order in dynamics):

$$
A_k = R_k
$$

$$
B_k = -\Delta t [x_{k+1}]_\times J_L(\Delta t u_k)
$$

