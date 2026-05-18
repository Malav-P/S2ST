"""
Compare greedy LSE controller vs adjoint gradient method on S².

Both minimize the same cost over a T-step horizon:

    J = sum_{k=0}^{T-1} [ -1/beta * log(sum_i exp(beta * x_k^T x_k^(i)))
                          + u_k^T R u_k ]
      + terminal LSE term

Greedy:  u_k = K * (x_k x x_bar_k)  — reacts only to current targets
Adjoint: exact first-order gradient of J w.r.t. all u_k via a single
         backward pass (costate recursion), updated with Adam

Scenario (2-target crossing):
  Target A starts near x0 (immediate high reward) and drifts away.
  Target B starts far from x0 and approaches over the horizon.
  Greedy locks onto A too long; adjoint pre-commits to B while it's still
  approaching, trading early reward for sustained late reward.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import matplotlib.pyplot as plt


# ── SO(3) geometry ─────────────────────────────────────────────────────────────

def skew(v):
    return np.array([[ 0,   -v[2], v[1]],
                     [ v[2], 0,   -v[0]],
                     [-v[1], v[0], 0   ]])

def rodrigues(omega):
    theta = np.linalg.norm(omega)
    if theta < 1e-12:
        return np.eye(3)
    K = skew(omega / theta)
    return np.eye(3) + np.sin(theta) * K + (1 - np.cos(theta)) * (K @ K)

def left_jacobian(theta):
    """SO(3) left Jacobian J_L(theta) — see docs/iLQR.md."""
    angle = np.linalg.norm(theta)
    if angle < 1e-9:
        return np.eye(3)
    K = skew(theta)
    return (np.eye(3)
            + (1 - np.cos(angle)) / angle**2 * K
            + (angle - np.sin(angle)) / angle**3 * (K @ K))

def dyn_step(x, u, dt):
    return rodrigues(dt * u) @ x

def dyn_jac(x_k, u_k, dt):
    """Returns A_k, B_k, x_{k+1} per docs/iLQR.md."""
    theta  = dt * u_k
    R_k    = rodrigues(theta)
    x_next = R_k @ x_k
    A_k    = R_k
    B_k    = -dt * skew(x_next) @ left_jacobian(theta)
    return A_k, B_k, x_next


# ── LSE cost and derivatives ───────────────────────────────────────────────────

def softmax_p(x, tgts, beta):
    s = beta * (tgts @ x)
    s -= s.max()
    w  = np.exp(s)
    return w / w.sum()

def lse_cost(x, tgts, beta):
    s = beta * (tgts @ x)
    c = s.max()
    return -(np.log(np.sum(np.exp(s - c))) + c) / beta

def lse_gx(x, tgts, beta):
    """Gradient of LSE cost w.r.t. x: -x_bar."""
    p = softmax_p(x, tgts, beta)
    return -(p @ tgts)

def total_cost(xs, us, tgts_seq, beta, R_mat):
    T  = len(us)
    J  = sum(lse_cost(xs[k], tgts_seq[k], beta) + us[k] @ R_mat @ us[k]
             for k in range(T))
    J += lse_cost(xs[T], tgts_seq[T], beta)
    return J


# ── Greedy controller ──────────────────────────────────────────────────────────

def run_greedy(x0, tgts_seq, beta, K_gain, dt):
    """
    Closed-loop greedy: u_k = K * (x_k x x_bar_k).

    x_bar_k is the softmax-weighted target average — the steepest-descent
    direction on S² for the LSE cost at step k. No lookahead.
    """
    T  = len(tgts_seq) - 1
    xs = np.empty((T + 1, 3)); xs[0] = x0
    us = np.empty((T, 3))
    for k in range(T):
        p       = softmax_p(xs[k], tgts_seq[k], beta)
        x_bar   = p @ tgts_seq[k]
        us[k]   = K_gain * np.cross(xs[k], x_bar)
        xs[k+1] = dyn_step(xs[k], us[k], dt)
    return xs, us


# ── Adjoint gradient method ────────────────────────────────────────────────────

def run_adjoint(x0, u_init, tgts_seq, beta, R_mat, dt, n_iter=300,
                lr=0.05, b1=0.9, b2=0.999, eps=1e-8):
    """
    Adjoint gradient descent with Adam.

    Each iteration:
      Forward pass  — simulate x_0..x_T and store A_k, B_k.
      Backward pass — propagate costate lambda backward:
          lambda_T = grad_x ell_T(x_T)
          for k = T-1 .. 0:
              grad[k] = grad_u ell(x_k, u_k) + B_k^T lambda_{k+1}
              lambda_k = grad_x ell(x_k, u_k) + A_k^T lambda_{k+1}
      Adam step     — u <- u - lr * adam(grad)
    """
    T  = len(u_init)
    u  = u_init.copy()
    m  = np.zeros_like(u)   # Adam first moment
    v  = np.zeros_like(u)   # Adam second moment

    for t in range(1, n_iter + 1):
        # ── forward rollout ───────────────────────────────────────────────
        xs = np.empty((T + 1, 3)); xs[0] = x0
        As, Bs = [], []
        for k in range(T):
            A, B, xn = dyn_jac(xs[k], u[k], dt)
            xs[k+1] = xn; As.append(A); Bs.append(B)

        # ── backward pass (adjoint / costate recursion) ───────────────────
        grad = np.empty((T, 3))
        lam  = lse_gx(xs[T], tgts_seq[T], beta)   # lambda_T
        for k in range(T - 1, -1, -1):
            grad[k] = 2 * R_mat @ u[k] + Bs[k].T @ lam
            lam     = lse_gx(xs[k], tgts_seq[k], beta) + As[k].T @ lam

        # ── Adam update ───────────────────────────────────────────────────
        m = b1 * m + (1 - b1) * grad
        v = b2 * v + (1 - b2) * grad ** 2
        m_hat = m / (1 - b1 ** t)
        v_hat = v / (1 - b2 ** t)
        u -= lr * m_hat / (np.sqrt(v_hat) + eps)

    xs_final = np.empty((T + 1, 3)); xs_final[0] = x0
    for k in range(T):
        xs_final[k+1] = dyn_step(xs_final[k], u[k], dt)
    return xs_final, u


# ── Scenario: two-target crossing ─────────────────────────────────────────────

def make_crossing_targets(T, dt, speed=0.18):
    """
    Target A: starts at x0 (north pole) and drifts away.
    Target B: starts at the south pole and moves toward the north pole.

    At the horizon midpoint both targets are equidistant from x0.
    Greedy locks onto A and misses B; horizon opt anticipates B.
    """
    x0 = np.array([0., 0., 1.])
    # Rotation axes (in the x-z plane so targets move in a visible arc)
    omega_A = np.array([1., 0., 0.]) * speed   # A drifts toward equator
    omega_B = np.array([-1., 0., 0.]) * speed  # B rises toward north pole

    tgts = np.empty((T + 1, 2, 3))
    xA = x0.copy()
    xB = -x0.copy()   # south pole
    for k in range(T + 1):
        tgts[k, 0] = xA
        tgts[k, 1] = xB
        xA = rodrigues(dt * omega_A) @ xA
        xB = rodrigues(dt * omega_B) @ xB
    return tgts


def sphere_mesh(n=40):
    u = np.linspace(0, 2 * np.pi, n); v = np.linspace(0, np.pi, n)
    return (np.outer(np.cos(u), np.sin(v)),
            np.outer(np.sin(u), np.sin(v)),
            np.outer(np.ones(n), np.cos(v)))


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    T        = 15
    dt       = 1.0        # each step ≈ 9 hours
    beta     = 8.0        # sharp softmax so the "winner" is decisive
    R_mat    = 0.02 * np.eye(3)
    K_greedy = 3.0
    speed    = 0.18       # rad/step — targets cross at ~T/2

    x0   = np.array([0., 0., 1.])
    tgts = make_crossing_targets(T, dt, speed)

    xs_g, us_g = run_greedy(x0, tgts, beta, K_greedy, dt)
    xs_h, us_h = run_adjoint(x0, np.zeros((T, 3)), tgts, beta, R_mat, dt)

    J_g = total_cost(xs_g, us_g, tgts, beta, R_mat)
    J_h = total_cost(xs_h, us_h, tgts, beta, R_mat)

    print(f"Greedy  total cost : {J_g:.4f}")
    print(f"Adjoint total cost : {J_h:.4f}")
    print(f"Improvement        : {100*(J_g - J_h)/abs(J_g):.1f}%")

    lse_g  = [-lse_cost(xs_g[k], tgts[k], beta) for k in range(T + 1)]
    lse_h  = [-lse_cost(xs_h[k], tgts[k], beta) for k in range(T + 1)]
    ctrl_g = np.linalg.norm(us_g, axis=1)
    ctrl_h = np.linalg.norm(us_h, axis=1)

    # Which target does each controller track at each step?
    def dominant_target(xs, tgts_seq, beta):
        return [np.argmax(softmax_p(xs[k], tgts_seq[k], beta)) for k in range(len(xs))]

    track_g = dominant_target(xs_g, tgts, beta)
    track_h = dominant_target(xs_h, tgts, beta)

    # ── Plot ───────────────────────────────────────────────────────────────────
    xs_m, ys_m, zs_m = sphere_mesh()
    tgt_colors = ['limegreen', 'tomato']
    tgt_labels = ['Target A (drifts away)', 'Target B (approaches)']
    fig = plt.figure(figsize=(16, 9))

    # ── 3D sphere (top row, spanning 2 cols) ──────────────────────────────────
    ax1 = fig.add_subplot(231, projection='3d')
    ax1.plot_surface(xs_m, ys_m, zs_m, alpha=0.06, color='lightblue', linewidth=0)

    for i, (col, lbl) in enumerate(zip(tgt_colors, tgt_labels)):
        for k in range(T + 1):
            alpha = 0.15 + 0.6 * k / T
            ax1.scatter(*tgts[k, i], color=col, s=10, alpha=alpha)
        ax1.scatter(*tgts[0, i],  color=col, s=60, zorder=5, label=f'{lbl} t=0')
        ax1.scatter(*tgts[T, i],  color=col, s=60, zorder=5, marker='^')

    ax1.plot(*xs_g.T, 'o-', color='steelblue', ms=4, lw=1.5, label='Greedy')
    ax1.plot(*xs_h.T, 's-', color='crimson',   ms=4, lw=1.5, label='Adjoint')
    ax1.scatter(*x0, color='black', s=100, zorder=6, marker='*')
    ax1.set_box_aspect([1, 1, 1])
    ax1.set_title('Trajectories on S²', fontsize=10)
    ax1.legend(fontsize=6, loc='upper left')

    # ── Per-step LSE reward ───────────────────────────────────────────────────
    ax2 = fig.add_subplot(232)
    ax2.plot(lse_g, 'o-', color='steelblue', ms=4, label=f'Greedy      J={J_g:.3f}')
    ax2.plot(lse_h, 's-', color='crimson',   ms=4, label=f'Adjoint J={J_h:.3f}')
    ax2.set_xlabel('Timestep k')
    ax2.set_ylabel('LSE reward  $-\\ell_{\\mathrm{LSE}}(x_k)$')
    ax2.set_title('Per-step alignment reward', fontsize=10)
    ax2.legend(fontsize=8); ax2.grid(alpha=0.3)

    # ── Control effort ────────────────────────────────────────────────────────
    ax3 = fig.add_subplot(233)
    ax3.plot(ctrl_g, 'o-', color='steelblue', ms=4, label='Greedy')
    ax3.plot(ctrl_h, 's-', color='crimson',   ms=4, label='Adjoint')
    ax3.set_xlabel('Timestep k')
    ax3.set_ylabel('$\\|u_k\\|$  (rad/step)')
    ax3.set_title('Control effort', fontsize=10)
    ax3.legend(fontsize=8); ax3.grid(alpha=0.3)

    # ── Target alignment scores over time ─────────────────────────────────────
    ax4 = fig.add_subplot(234)
    for i, (col, lbl) in enumerate(zip(tgt_colors, tgt_labels)):
        scores_g = [xs_g[k] @ tgts[k, i] for k in range(T + 1)]
        ls = '--' if i == 1 else '-'
        ax4.plot(scores_g, f'o{ls}', color=col, ms=4, lw=1.5, label=lbl)
    ax4.set_xlabel('Timestep k'); ax4.set_ylabel('Alignment  $x_k^\\top x_k^{(i)}$')
    ax4.set_title('Greedy: per-target alignment', fontsize=10)
    ax4.legend(fontsize=8); ax4.grid(alpha=0.3); ax4.axhline(0, color='gray', lw=0.8)

    ax5 = fig.add_subplot(235)
    for i, (col, lbl) in enumerate(zip(tgt_colors, tgt_labels)):
        scores_h = [xs_h[k] @ tgts[k, i] for k in range(T + 1)]
        ls = '--' if i == 1 else '-'
        ax5.plot(scores_h, f's{ls}', color=col, ms=4, lw=1.5, label=lbl)
    ax5.set_xlabel('Timestep k'); ax5.set_ylabel('Alignment  $x_k^\\top x_k^{(i)}$')
    ax5.set_title('Adjoint: per-target alignment', fontsize=10)
    ax5.legend(fontsize=8); ax5.grid(alpha=0.3); ax5.axhline(0, color='gray', lw=0.8)

    # ── Dominant target ────────────────────────────────────────────────────────
    ax6 = fig.add_subplot(236)
    ax6.step(range(T + 1), track_g, where='post', color='steelblue',
             lw=2, label='Greedy')
    ax6.step(range(T + 1), track_h, where='post', color='crimson',
             lw=2, linestyle='--', label='Adjoint')
    ax6.set_yticks([0, 1]); ax6.set_yticklabels(['A (drifts away)', 'B (approaches)'])
    ax6.set_xlabel('Timestep k')
    ax6.set_title('Dominant softmax target', fontsize=10)
    ax6.legend(fontsize=8); ax6.grid(alpha=0.3)

    plt.suptitle(
        f'Greedy vs Horizon Opt — 2-target crossing, T={T} steps (~9 hr each), '
        f'β={beta}, R={R_mat[0,0]:.2f}',
        fontsize=11,
    )
    plt.tight_layout()
    plt.savefig('greedy_vs_adjoint.png', dpi=150)
    print('Saved greedy_vs_adjoint.png')
    plt.show()


if __name__ == '__main__':
    main()
