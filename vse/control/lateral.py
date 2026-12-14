"""Lateral path-tracking controllers: Stanley, Pure Pursuit, linear MPC.

All take the rear-axle pose estimate (x, y, psi), speed v and return a
steering command (rad). Sign convention: lateral error e > 0 means the
vehicle is left of the path; heading error e_psi = psi - psi_path.
"""

import math

import numpy as np
import osqp
from scipy import linalg, sparse

from vse.paths import wrap


class Stanley:
    """Stanley (front-axle cross-track) with an understeer feed-forward.

    delta = -e_psi_f - atan(k e_f / (v + k_soft)) + K_us v^2 kappa
    e_psi_f is measured against the path tangent at the front-axle projection,
    which already contains the kinematic L*kappa term, so only the understeer
    part of the steady-state steering is fed forward.
    """
    name = 'stanley'

    def __init__(self, L, k=0.8, k_soft=1.0, K_us=0.0, steer_max=0.55):
        self.L, self.k, self.k_soft, self.K_us, self.steer_max = L, k, k_soft, K_us, steer_max

    def __call__(self, path, x, y, psi, v):
        xf = x + self.L * math.cos(psi)
        yf = y + self.L * math.sin(psi)
        i, s, e_f, psi_p, kappa, v_ref = path.project(xf, yf)
        e_psi = float(wrap(psi - psi_p))
        ff = self.K_us * v * v * kappa
        d = -e_psi - math.atan2(self.k * e_f, v + self.k_soft) + ff
        return float(np.clip(d, -self.steer_max, self.steer_max))

    def gain(self, v):
        """Linearized feedback gain on (e_psi, e_y_rear) at speed v (straight path)."""
        g = self.k / (v + self.k_soft)
        return np.array([1.0 + g * self.L, g])


class PurePursuit:
    """Pure Pursuit about the rear axle, lookahead ld = clip(k_ld v, ld_min, ld_max)."""
    name = 'pure_pursuit'

    def __init__(self, L, k_ld=1.5, ld_min=8.0, ld_max=30.0, steer_max=0.55):
        self.L, self.k_ld, self.ld_min, self.ld_max, self.steer_max = L, k_ld, ld_min, ld_max, steer_max

    def lookahead(self, v):
        return float(np.clip(self.k_ld * v, self.ld_min, self.ld_max))

    def __call__(self, path, x, y, psi, v):
        ld = self.lookahead(v)
        i, s, e, psi_p, kappa, v_ref = path.project(x, y)
        tx, ty, _ = path.lookahead_point(i, ld)
        alpha = math.atan2(ty - y, tx - x) - psi
        d = math.atan2(2.0 * self.L * math.sin(alpha), ld)
        return float(np.clip(d, -self.steer_max, self.steer_max))

    def gain(self, v):
        ld = self.lookahead(v)
        c = 2.0 * self.L / ld ** 2
        return np.array([c * ld, c])


class LinearMPC:
    """Linear time-varying MPC on the path-error model, solved with OSQP.

    Model (rear axle, prediction step Ts):
        e_y'   = v e_psi
        e_psi' = v / (L + K_us v^2) * delta - v kappa(s)
        delta' = (u - delta) / tau
    Cost  sum q_y e_y^2 + q_psi e_psi^2 + r u^2 + r_d (u_k - u_{k-1})^2
    Constraints |u| <= steer_max, |u_k - u_{k-1}| <= rate_max * Ts.
    The actuator state delta is the controller's own model of the steering
    (no steering-angle sensor is assumed).
    """
    name = 'mpc'

    def __init__(self, L, tau=0.25, K_us=0.0, Ts=0.1, N=25, q_y=1.0, q_psi=2.0,
                 r=5.0, r_d=50.0, steer_max=0.55, rate_max=0.35, ctrl_dt=0.05):
        self.L, self.tau, self.K_us, self.Ts, self.N = L, tau, K_us, Ts, N
        self.q_y, self.q_psi, self.r, self.r_d = q_y, q_psi, r, r_d
        self.steer_max, self.rate_max, self.ctrl_dt = steer_max, rate_max, ctrl_dt
        self.delta_hat = 0.0
        self.u_prev = 0.0
        self.solve_times = []

    def _model(self, v):
        Lg = self.L + self.K_us * v * v
        Ac = np.array([[0.0, v, 0.0],
                       [0.0, 0.0, v / Lg],
                       [0.0, 0.0, -1.0 / self.tau]])
        Bc = np.array([[0.0], [0.0], [1.0 / self.tau]])
        M = np.zeros((4, 4))
        M[:3, :3] = Ac * self.Ts
        M[:3, 3:] = Bc * self.Ts
        E = linalg.expm(M)
        Ad, Bd = E[:3, :3], E[:3, 3:]
        # affine curvature term: integral of expm(Ac t) dt * [0, -v kappa, 0]
        M2 = np.zeros((4, 4))
        M2[:3, :3] = Ac * self.Ts
        M2[:3, 3] = np.array([0.0, -v, 0.0]) * self.Ts
        Ed = linalg.expm(M2)[:3, 3]
        return Ad, Bd, Ed

    def _condensed(self, v, kappas):
        Ad, Bd, Ed = self._model(v)
        N, nx = self.N, 3
        Phi = np.zeros((N * nx, nx))
        Gam = np.zeros((N * nx, N))
        D = np.zeros(N * nx)
        AB = [Bd[:, 0]]
        for k in range(1, N):
            AB.append(Ad @ AB[-1])          # Ad^k Bd
        A_pow = np.eye(nx)
        d = np.zeros(nx)
        for k in range(N):
            A_pow = Ad @ A_pow
            Phi[k * nx:(k + 1) * nx] = A_pow
            d = Ad @ d + Ed * kappas[k]
            D[k * nx:(k + 1) * nx] = d
            for j in range(k + 1):
                Gam[k * nx:(k + 1) * nx, j] = AB[k - j]
        Qx = np.kron(np.eye(N), np.diag([self.q_y, self.q_psi, 0.0]))
        Dm = np.eye(N) - np.eye(N, k=-1)
        H = Gam.T @ Qx @ Gam + self.r * np.eye(N) + self.r_d * Dm.T @ Dm
        return Phi, Gam, D, Qx, Dm, H

    def gain(self, v):
        """Unconstrained first-move feedback gain on (e_y, e_psi, delta), straight path."""
        Phi, Gam, D, Qx, Dm, H = self._condensed(v, np.zeros(self.N))
        Kfull = np.linalg.solve(H, Gam.T @ Qx @ Phi)
        return Kfull[0]

    def prev_input_gain(self, v):
        """Unconstrained first-move gain on the previous command u_prev (rate penalty r_d).

        On a straight path the first move is u = -gain(v) @ (e_y, e_psi, delta_hat)
        + prev_input_gain(v) * u_prev, so the controller has memory of its last output.
        """
        _, _, _, _, Dm, H = self._condensed(v, np.zeros(self.N))
        e0 = np.zeros(self.N)
        e0[0] = 1.0
        return float(self.r_d * np.linalg.solve(H, Dm.T @ e0)[0])

    def __call__(self, path, x, y, psi, v):
        import time
        v = max(v, 1.0)
        i, s, e, psi_p, kappa, v_ref = path.project(x, y)
        e_psi = float(wrap(psi - psi_p))
        z0 = np.array([e, e_psi, self.delta_hat])
        ss = s + v * self.Ts * np.arange(self.N)
        kappas = np.interp(ss, path.s, path.kappa)
        t0 = time.perf_counter()
        Phi, Gam, D, Qx, Dm, H = self._condensed(v, kappas)
        e0 = np.zeros(self.N)
        e0[0] = self.u_prev
        g = Gam.T @ Qx @ (Phi @ z0 + D) - self.r_d * Dm.T @ e0
        A = np.vstack([np.eye(self.N), Dm])
        du = self.rate_max * self.Ts
        lo = np.concatenate([np.full(self.N, -self.steer_max), np.full(self.N, -du)])
        hi = np.concatenate([np.full(self.N, self.steer_max), np.full(self.N, du)])
        lo[self.N] += self.u_prev
        hi[self.N] += self.u_prev
        prob = osqp.OSQP()
        prob.setup(sparse.csc_matrix(np.triu(H)), g, sparse.csc_matrix(A), lo, hi,
                   verbose=False, eps_abs=1e-6, eps_rel=1e-6, polish=False)
        res = prob.solve()
        self.solve_times.append(time.perf_counter() - t0)
        u = float(res.x[0]) if res.x is not None and np.all(np.isfinite(res.x)) else self.u_prev
        u = float(np.clip(u, -self.steer_max, self.steer_max))
        self.u_prev = u
        # controller-side actuator model over one control period
        dd = np.clip((u - self.delta_hat) / self.tau, -self.rate_max, self.rate_max)
        self.delta_hat += dd * self.ctrl_dt
        return u


def make(name, L, K_us=0.0, tau=0.25):
    if name == 'stanley':
        return Stanley(L, K_us=K_us)
    if name == 'pure_pursuit':
        return PurePursuit(L)
    if name == 'mpc':
        return LinearMPC(L, tau=tau, K_us=K_us)
    raise KeyError(name)
