"""Unscented Kalman filter with the same models and gating as the EKF.

Scaled sigma points (Van der Merwe), alpha = 1, beta = 2, kappa = 0, i.e.
2n + 1 = 15 points spread by sqrt(n) standard deviations, W0(mean) = 0.
Yaw is averaged as a weighted sum of wrapped differences to the central
sigma point; all yaw residuals are wrapped.
"""

import math

import numpy as np

from vse.estimators import model as m


class UKF:
    name = 'ukf'

    def __init__(self, x0, P0=None, params: m.FilterParams = None,
                 alpha=1.0, beta=2.0, kappa=0.0):
        self.p = params or m.FilterParams()
        self.x = np.array(x0, dtype=float)
        self.P = np.array(P0 if P0 is not None else self.p.P0(), dtype=float)
        n = m.N_STATE
        lam = alpha ** 2 * (n + kappa) - n
        self.c = n + lam
        self.Wm = np.full(2 * n + 1, 1.0 / (2 * self.c))
        self.Wc = self.Wm.copy()
        self.Wm[0] = lam / self.c
        self.Wc[0] = lam / self.c + (1 - alpha ** 2 + beta)
        self.consecutive_rejects = 0
        self._R_gnss = np.eye(2) * self.p.gnss_sigma ** 2
        self._Q_cache = {}

    def _sigma(self):
        P = 0.5 * (self.P + self.P.T)
        L = np.linalg.cholesky(self.c * P)
        X = np.repeat(self.x[:, None], 2 * m.N_STATE + 1, axis=1)
        X[:, 1:m.N_STATE + 1] += L
        X[:, m.N_STATE + 1:] -= L
        return X

    def _mean(self, X):
        ref = X[m.YAW, 0]
        mu = X @ self.Wm
        mu[m.YAW] = m.wrap(ref + float(m.wrap(X[m.YAW] - ref) @ self.Wm))
        return mu

    @staticmethod
    def _resid(X, mu):
        D = X - mu[:, None]
        D[m.YAW] = (D[m.YAW] + math.pi) % (2 * math.pi) - math.pi
        return D

    def predict(self, wz, ax, dt):
        X = m.f_batch(self._sigma(), wz, ax, dt)
        mu = self._mean(X)
        D = self._resid(X, mu)
        Q = self._Q_cache.get(dt)
        if Q is None:
            Q = self._Q_cache[dt] = self.p.Q(dt)
        self.x = mu
        self.P = (D * self.Wc) @ D.T + Q

    def _ut_update(self, X, Z, z, R):
        """Unscented update given sigma points X and predicted measurements Z (k, 2n+1)."""
        zhat = Z @ self.Wm
        Dz = Z - zhat[:, None]
        Dx = self._resid(X, self.x)
        S = (Dz * self.Wc) @ Dz.T + R
        Pxz = (Dx * self.Wc) @ Dz.T
        y = z - zhat
        nis = float(y @ np.linalg.solve(S, y))
        return S, Pxz, y, nis

    def _apply(self, S, Pxz, y):
        K = np.linalg.solve(S, Pxz.T).T
        self.x = self.x + K @ y
        self.x[m.YAW] = m.wrap(self.x[m.YAW])
        self.P = self.P - K @ S @ K.T
        self.P = 0.5 * (self.P + self.P.T)

    def update_odo(self, z):
        X = self._sigma()
        Z = (X[m.S] * X[m.V])[None, :]
        S, Pxz, y, nis = self._ut_update(X, Z, np.array([z]),
                                         np.array([[self.p.odo_sigma ** 2]]))
        self._apply(S, Pxz, y)
        return {'nis': nis}

    def update_gnss(self, z):
        X = self._sigma()
        Z = X[:2]
        S, Pxz, y, nis = self._ut_update(X, Z, np.asarray(z, float), self._R_gnss)
        forced = False
        if nis > self.p.gate:
            if self.consecutive_rejects < self.p.max_consecutive_rejects:
                self.consecutive_rejects += 1
                return {'nis': nis, 'accepted': False, 'forced': False}
            forced = True
        self.consecutive_rejects = 0
        self._apply(S, Pxz, y)
        return {'nis': nis, 'accepted': True, 'forced': forced}
