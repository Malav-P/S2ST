# MPPI, KL-Regularization, and Importance Sampling — Grounded Summary

This document connects the MPPI algorithm to KL-regularized optimal control and importance sampling.

---

# 1. Optimization Problem Behind MPPI

MPPI solves a **KL-regularized control problem**:

$$
\min_{q(\tau)} \;\; \mathbb{E}_q[S(\tau)] + \lambda \, \mathrm{KL}(q(\tau)\|p(\tau))
$$

Where:
- $p(\tau)$: proposal / prior trajectory distribution (dynamics + noise)
- $q(\tau)$: optimal trajectory distribution (unknown)
- $S(\tau)$: trajectory cost
- $\lambda$: temperature (controls sharpness vs exploration)

---

# 2. Optimal Solution (Key Result)

The solution has closed form (see [Appendix A](#appendix-a-derivation-of-the-optimal-distribution) for derivation):

$$
q^*(\tau) \propto p(\tau)\exp\left(-\frac{1}{\lambda}S(\tau)\right)
$$

Interpretation:
- low-cost trajectories get exponentially higher probability
- prior dynamics are preserved via $p(\tau)$

---

# 3. Importance Sampling View

We want expectations under $q^*$, but can only sample from $p$.

For any function $f(\tau)$:

$$
\mathbb{E}_{q^*}[f(\tau)]
= \int f(\tau)\frac{q^*(\tau)}{p(\tau)}p(\tau)d\tau
$$

Monte Carlo estimate:

$$
\mathbb{E}_{q^*}[f(\tau)]
\approx \sum_k w^{(k)} f(\tau^{(k)})
$$

where importance weights are:

$$
w^{(k)} \propto \frac{q^*(\tau^{(k)})}{p(\tau^{(k)})}
$$

Substituting $q^*$:

$$
w^{(k)} \propto \exp\left(-\frac{1}{\lambda}S(\tau^{(k)})\right)
$$

Note that because we chose to add a KL penalty in the objective, the weights are agnostic to the proposal distribution $p$. This grounds the exponential form of the weights a bit better compared to if our original objective had no KL penalty at all ($\lambda = 0$)

---

# 4. MPPI Algorithm Steps (Grounded)

## Step 1: Sample trajectories
$$
\tau^{(k)} \sim p(\tau)
$$

Interpretation:
- roll out dynamics with noise (proposal distribution)

---

## Step 2: Evaluate cost
$$
S^{(k)} = S(\tau^{(k)})
$$

---

## Step 3: Compute weights
$$
w^{(k)} =
\frac{\exp(-S^{(k)}/\lambda)}
{\sum_j \exp(-S^{(j)}/\lambda)}
$$

Interpretation:
- these are normalized importance weights
- approximate the KL-optimal distribution $q^*$

---

## Step 4: Update control (mean update)

$$
u_t^{new} = \sum_k w^{(k)} u_t^{(k)}
$$

Interpretation:
- Monte Carlo estimate of:
$$
\mathbb{E}_{q^*}[u_t]
$$

---

# 5. Role of the KL Term

The KL divergence:

$$
\mathrm{KL}(q\|p)
$$

is responsible for:

### (1) Staying near the proposal
Prevents collapse to a single trajectory.

### (2) Producing exponential weighting
Leads directly to:
$$
q^*(\tau) \propto p(\tau)\exp(-S/\lambda)
$$

### (3) Stabilizing importance sampling
Prevents high variance updates.

---

# 6. Key Interpretation

MPPI is:

> **Sampling from a prior distribution and using importance sampling to approximate expectations under the KL-optimal (Boltzmann) trajectory distribution.**

---

# 7. Big Picture

| Component | Meaning |
|----------|--------|
| $p(\tau)$ | dynamics + noise (proposal) |
| $S(\tau)$ | energy / cost |
| $q^*(\tau)$ | optimal trajectory posterior |
| exponential weights | importance sampling ratio |
| weighted mean update | expectation under $q^*$ |

---

# 8. One-Line Summary

MPPI performs:

> **Variational inference over trajectories using importance sampling, where exponential cost weights arise from a KL-regularized optimal control objective.**

---

---

# Appendix A: Derivation of the Optimal Distribution

## A.0 Discrete Analogy (Finite Outcomes)

Before tackling the functional calculus version, it helps to see the same argument with plain calculus over a finite set of outcomes $i = 1, \ldots, N$.

**Problem:** minimize over probabilities $q_i \geq 0$:

$$
\min_{q} \sum_i q_i S_i + \lambda \sum_i q_i \log\frac{q_i}{p_i}
\quad \text{subject to} \quad \sum_i q_i = 1
$$

**Lagrangian:**

$$
\mathcal{L} = \sum_i q_i S_i + \lambda \sum_i q_i \log\frac{q_i}{p_i} + \eta\left(\sum_i q_i - 1\right)
$$

**Take the derivative with respect to $q_j$:**

$$
\frac{\partial \mathcal{L}}{\partial q_j} = S_j + \lambda\left(\log\frac{q_j}{p_j} + 1\right) + \eta = 0
$$

**Solve:**

$$
\log\frac{q_j}{p_j} = -\frac{1}{\lambda}S_j - \frac{\lambda + \eta}{\lambda}
\implies q_j \propto p_j \exp\!\left(-\frac{S_j}{\lambda}\right)
$$

**Normalize** by summing over all $j$:

$$
q_j^* = \frac{p_j \exp(-S_j/\lambda)}{\sum_i p_i \exp(-S_i/\lambda)}
$$

This is identical in structure to the MPPI weight formula — the continuous derivation below is the same argument, but with integrals and functional derivatives replacing sums and partial derivatives.

---

## A.1 Continuous Problem

We solve:

$$
\min_{q} \int q(\tau) S(\tau)\, d\tau
+ \lambda \int q(\tau)\log\frac{q(\tau)}{p(\tau)}\, d\tau
$$

subject to:
$$
\int q(\tau)\, d\tau = 1
$$

---

## A.2 Form the Lagrangian

$$
\mathcal{L}[q] =
\int q(\tau) S(\tau)\, d\tau
+ \lambda \int q(\tau)\log\frac{q(\tau)}{p(\tau)}\, d\tau
+ \eta \left(\int q(\tau)\, d\tau - 1\right)
$$

---

## A.3 Functional Derivative

Take variation $q \to q + \epsilon \phi$.

Each term contributes:

### Term 1:
$$
\frac{\delta}{\delta q(\tau)} \int q(\tau) S(\tau)\, d\tau = S(\tau)
$$

### Term 2 (KL term):
$$
\frac{\delta}{\delta q(\tau)} \left[q(\tau)\log\frac{q(\tau)}{p(\tau)}\right]
= \log\frac{q(\tau)}{p(\tau)} + 1
$$

So contribution:
$$
\lambda \left(\log\frac{q(\tau)}{p(\tau)} + 1\right)
$$

### Term 3 (constraint):
$$
\eta
$$

---

## A.4 First-Order Optimality Condition

Set derivative to zero:

$$
S(\tau)
+ \lambda \log\frac{q(\tau)}{p(\tau)}
+ \lambda
+ \eta
= 0
$$

Rearrange:

$$
\log\frac{q(\tau)}{p(\tau)}
= -\frac{1}{\lambda} S(\tau) - \frac{\lambda + \eta}{\lambda}
$$

---

## A.5 Solve for $q(\tau)$

Exponentiate:

$$
q(\tau) = p(\tau)\exp\left(-\frac{1}{\lambda}S(\tau)\right)\cdot C
$$

where $C$ is a normalization constant.

---

## A.6 Normalize

Define partition function:

$$
Z = \int p(\tau)\exp\left(-\frac{1}{\lambda}S(\tau)\right)d\tau
$$

Final result:

$$
q^*(\tau) =
\frac{1}{Z} p(\tau)\exp\left(-\frac{1}{\lambda}S(\tau)\right)
$$

---

## A.7 Interpretation

This is a **Boltzmann distribution over trajectories**:
- low cost → high probability
- high cost → exponentially suppressed
- prior dynamics preserved via $p(\tau)$
