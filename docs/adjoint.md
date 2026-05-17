# Adjoint Gradient Method for Trajectory Optimization on S²

The adjoint method computes the **exact gradient** of the full-horizon cost with respect to every control $u_k$ simultaneously, using a single backward pass through the dynamics. It is the foundation of gradient-based trajectory optimization and is equivalent to backpropagation through time in the optimal control setting.

Unlike iLQR, it uses no second-order information and requires no Hessian — making it valid regardless of whether the cost is convex or concave in the state.

---

## 1. Problem Setup

Same optimal control problem as in `iLQR.md`:

$$
\min_{u_0,\dots,u_{T-1}} J = \sum_{k=0}^{T-1} \ell(x_k, u_k) + \ell_T(x_T)
\qquad \text{s.t.} \quad x_{k+1} = f(x_k, u_k)
$$

with running cost $\ell(x_k, u_k)$, terminal cost $\ell_T(x_T)$, and dynamics $f(x_k, u_k) = \exp(\Delta t [u_k]_\times) x_k$. See `iLQR.md` for the specific LSE cost used in this project.

The linearized dynamics at step $k$ are characterized by two Jacobians (derived in `iLQR.md`):

$$
A_k = \frac{\partial f}{\partial x_k} = \exp(\Delta t\,[u_k]_\times) \in \mathbb{R}^{3\times 3}
$$

$$
B_k = \frac{\partial f}{\partial u_k} = -\Delta t\,[x_{k+1}]_\times J_L(\Delta t\, u_k) \in \mathbb{R}^{3\times 3}
$$

where $[v]_\times$ is the skew-symmetric cross-product matrix of $v$ and $J_L(\theta)$ is the left Jacobian of SO(3).

---

## 2. Gradient via Chain Rule

The total cost $J$ depends on $u_k$ both directly (through $\ell(x_k, u_k)$) and indirectly through all future states $x_{k+1}, x_{k+2}, \dots, x_T$. Define the cost-to-go from time $j$ as:

$$
J_j = \sum_{i=j}^{T-1} \ell(x_i, u_i) + \ell_T(x_T)
$$

so that $J_0 = J$. By the chain rule:

$$
\frac{dJ}{du_k} = \frac{\partial \ell_k}{\partial u_k} + \sum_{j=k+1}^{T} \frac{\partial J_j}{\partial x_j} \cdot \frac{\partial x_j}{\partial u_k}
$$

The sensitivity of future states to $u_k$ propagates forward via repeated application of the chain rule through the dynamics:

$$
\frac{\partial x_j}{\partial u_k} = \frac{\partial x_j}{\partial x_{j-1}} \frac{\partial x_{j-1}}{\partial x_{j-2}} \cdots \frac{\partial x_{k+2}}{\partial x_{k+1}} \frac{\partial x_{k+1}}{\partial u_k}, \qquad j > k
$$

Substituting the Jacobians $A_i = \partial x_{i+1}/\partial x_i$ and $B_k = \partial x_{k+1}/\partial u_k$:

$$
\frac{\partial x_j}{\partial u_k} = A_{j-1} A_{j-2} \cdots A_{k+1} B_k
$$

Computing this explicitly for every $(j, k)$ pair would cost $O(T^2)$. The adjoint method computes all gradients in $O(T)$ by propagating a **costate** (adjoint) vector backward.

---

## 3. Costate Equations

Define the costate $\lambda_k \in \mathbb{R}^3$ as the sensitivity of the cost-to-go to the state at time $k$:

$$
\lambda_k = \frac{dJ_k}{dx_k}
$$

Since $J_k = \sum_{i=k}^{T-1}\ell(x_i,u_i) + \ell_T(x_T)$ contains no terms before time $k$, this equals $dJ/dx_k$ — past costs don't depend on $x_k$.

Intuitively, $\lambda_k$ is the **future regret sensitivity**: if you could nudge $x_k$ by a small vector $\delta$, the total future cost would change by $\lambda_k^\top \delta$. The backward recursion propagates this sensitivity from the terminal condition back through the dynamics, accumulating contributions from every future stage.

**Terminal condition:**

$$
\lambda_T = \nabla_x \ell_T(x_T)
$$

**Backward recursion:**

The Bellman decomposition of the cost-to-go is $J_k = \ell(x_k, u_k) + J_{k+1}(x_{k+1})$. Differentiating w.r.t. $x_k$:

$$
\lambda_k = \frac{dJ_k}{dx_k} = \nabla_x \ell(x_k, u_k) + \frac{\partial x_{k+1}}{\partial x_k}^\top \frac{dJ_{k+1}}{dx_{k+1}}
$$

Substituting $A_k = \partial x_{k+1}/\partial x_k$ and $\lambda_{k+1} = dJ_{k+1}/dx_{k+1}$:

$$
\lambda_k = \nabla_x \ell(x_k, u_k) + A_k^\top \lambda_{k+1}
$$

This recursion propagates the downstream cost sensitivity backward through the dynamics, accumulating contributions from every future timestep.

### 3.1 Concrete Example: T = 3

To see where the costate comes from, expand $dJ/du_1$ explicitly for a horizon of $T = 3$:

$$
J = \ell(x_1, u_1) + \ell(x_2, u_2) + \ell_T(x_3)
$$

Perturbing $u_1$ affects $x_2 = f(x_1, u_1)$ directly, and then $x_3 = f(x_2, u_2)$ downstream. The chain rule gives:

$$
\frac{dJ}{du_1} = \underbrace{\nabla_u \ell(x_1, u_1)}_{\text{direct}} + \underbrace{\nabla_x \ell(x_2, u_2) \cdot B_1}_{\text{via } x_2} + \underbrace{\nabla_x \ell_T(x_3) \cdot A_2 B_1}_{\text{via } x_3}
$$

Factor out $B_1$ from the last two terms:

$$
\frac{dJ}{du_1} = \nabla_u \ell(x_1, u_1) + B_1^\top \underbrace{\bigl[\nabla_x \ell(x_2, u_2) + A_2^\top \nabla_x \ell_T(x_3)\bigr]}_{\lambda_2}
$$

The bracketed quantity $\lambda_2$ is exactly the costate defined above, evaluated at $k=2$. It summarizes everything downstream of $x_2$ in a single vector — so we never need to recompute the $A_2 B_1$ product for every $k$. Extending this pattern to all timesteps gives the general backward recursion.

---

## 4. Control Gradient

Given the costate, the exact gradient of $J$ with respect to $u_k$ is:

$$
\boxed{
\frac{dJ}{du_k} = \nabla_u \ell(x_k, u_k) + B_k^\top \lambda_{k+1}
}
$$


The two terms have clear interpretations:
- $\nabla_u \ell(x_k, u_k)$: direct gradient of the running cost w.r.t. $u_k$
- $B_k^\top \lambda_{k+1}$: how a perturbation to $u_k$ propagates to affect all future costs, summarized by $\lambda_{k+1}$

---

## 5. Algorithm

```
Initialize u_0, ..., u_{T-1}
Repeat until convergence:
    // Forward pass
    Simulate x_0, x_1, ..., x_T using current controls

    // Backward pass (adjoint)
    lambda_T = grad_x ell_T(x_T)
    for k = T-1 down to 0:
        grad[k] = grad_u ell(x_k, u_k) + B_k^T * lambda_{k+1}
        lambda_k = grad_x ell(x_k, u_k) + A_k^T * lambda_{k+1}

    // Gradient step
    u <- u - alpha * grad          // e.g. via Adam or backtracking line search
```

---

## 6. Relation to Other Methods

| Property | Greedy | Adjoint | iLQR | MPPI |
|---|---|---|---|---|
| Horizon | 0 | $T$ | $T$ | $T$ |
| Gradient order | 0 | 1st (exact) | 2nd (approx.) | 0 (sampling) |
| Cost convexity required | No | No | No (needs $\mu$ regularization) | No |
| Convergence rate | — | Linear | Quadratic (near optimum) | — |
| Cost evaluations per iter | 1 | 1 fwd + 1 bwd | 1 fwd + 1 bwd + line search | $K$ rollouts |
| Requires dynamics Jacobians | No | Yes ($A_k$, $B_k$) | Yes ($A_k$, $B_k$) | No |

**vs iLQR:** iLQR adds a quadratic model of the value function (via $V_{xx}$), enabling Newton-like convergence when well-conditioned. For our concave LSE cost, $V_{xx}$ is NSD, forcing iLQR to use large regularization $\mu$ — at which point it degrades toward the adjoint gradient step. The adjoint method avoids this issue entirely and is the safer default for non-convex state costs.

**vs MPPI:** MPPI requires no Jacobians and handles arbitrary (even non-differentiable) costs, at the price of needing $K \gg 1$ rollouts per iteration. The adjoint method needs only one forward and one backward pass per gradient step, making it much cheaper per iteration when Jacobians are available.

---

## 7. Note on the LSE Cost

For our specific cost, the LSE term is **concave** in $x$ — its Hessian $\ell_{xx} = -\beta \operatorname{Cov}_p[x^{(i)}]$ is negative semidefinite. This is not a problem for the adjoint method, which only uses the gradient $\nabla_x \ell = -\bar{x}$. It is the reason iLQR requires adaptive regularization: the NSD $\ell_{xx}$ propagates into $V_{xx}$ and can make $Q_{uu}$ indefinite without a large enough $\mu$.
