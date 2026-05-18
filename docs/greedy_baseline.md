# Greedy LSE Controller — Baseline for iLQR Comparison

The greedy controller is the zero-horizon baseline for the iLQR/adjoint problem: at each timestep, ignore the planning horizon and immediately rotate toward the soft-attention-weighted target average. It falls directly from the LSE cost gradient and requires no backward pass or optimization.

---

## 1. Recall the State Cost

The running cost (ignoring control penalty) is:

$$
\ell(x) = -\frac{1}{\beta}\log\left(\sum_i e^{\beta x^\top x^{(i)}}\right)
$$

Its gradient with respect to $x$ is:

$$
\nabla_x \ell(x) = -\sum_i p_i(x)\, x^{(i)} = -\bar{x}
$$

where the softmax weights and soft target average are:

$$
p_i(x) = \frac{e^{\beta x^\top x^{(i)}}}{\sum_j e^{\beta x^\top x^{(j)}}}, \qquad \bar{x} = \sum_i p_i(x)\, x^{(i)}
$$

---

## 2. Projecting onto Valid Rotational Dynamics

The state lives on $\mathbb{S}^2$, so valid motion must satisfy $\dot{x} \perp x$. The gradient $-\bar{x}$ is not generally tangent to $x$, so it cannot be applied directly as a velocity.

A control $u \in \mathbb{R}^3$ rotates $x$ via:

$$
\dot{x} = u \times x
$$

To rotate $x$ toward $\bar{x}$, choose $u$ so that $u \times x$ points in the direction of $\bar{x}$. The natural choice is:

$$
\boxed{u_k = K\left(x_k \times \bar{x}_k\right)}
$$

---

## 3. Why This Works

The cross product $x_k \times \bar{x}_k$:

- gives the **axis of shortest rotation** from $x_k$ toward $\bar{x}_k$
- has **magnitude** $\|x_k\|\|\bar{x}_k\|\sin\theta \approx \sin\theta$ (proportional to misalignment)
- **vanishes** when $x_k = \bar{x}_k$ (no control at convergence)

This is precisely **Riemannian gradient descent on $\mathbb{S}^2$**: the Euclidean gradient is $-\bar{x}_k$; the cross product form is its projection into sphere-compatible angular velocity.

---

## 4. Full Algorithm

At each timestep $k$:

**Step 1** — compute alignment scores:
$$s_i = x_k^\top x_k^{(i)}$$

**Step 2** — softmax weights:
$$p_i = \frac{e^{\beta s_i}}{\sum_j e^{\beta s_j}}$$

**Step 3** — soft target average:
$$\bar{x}_k = \sum_i p_i\, x_k^{(i)}$$

**Step 4** — control and propagate:
$$u_k = K\left(x_k \times \bar{x}_k\right), \qquad x_{k+1} = \exp(\Delta t\,[u_k]_\times)\,x_k$$

```python
for k in range(T):
    scores = np.array([x @ tgt for tgt in targets])
    p = softmax(beta * scores)
    x_bar = sum(p_i * tgt for p_i, tgt in zip(p, targets))
    u = K * np.cross(x, x_bar)
    x = rodrigues(dt * u) @ x
```

---

## 5. Optional Damping

To reduce oscillation near a target:

$$
u_k = K_p\left(x_k \times \bar{x}_k\right) - K_d\, u_{k-1}
$$

---

## 6. Comparison with iLQR

| Property | Greedy | iLQR |
|---|---|---|
| Horizon | 0 (current step only) | $T$ steps |
| Anticipation | None | Full |
| Cost function | Same LSE cost | Same LSE cost |
| Computation | $O(N)$ per step | Backward + forward pass |
| Implementation | ~10 lines | iLQR backward + forward pass |

The greedy controller uses only current target positions; iLQR may temporarily point away from the best current target to achieve higher reward over the horizon (e.g. to intercept a moving target or reduce total slew cost).

---

## 7. When Greedy Works Well

- Targets move slowly relative to the planning horizon
- No occlusions or future constraints
- Responsive tracking is sufficient

Expected to recover ~80% of adjoint/iLQR performance with a fraction of the implementation cost — making it a strong baseline for any comparative study.
