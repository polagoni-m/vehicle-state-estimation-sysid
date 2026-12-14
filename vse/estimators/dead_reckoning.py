"""Dead-reckoning baseline: integrate the gyro (no bias estimate) and the raw
wheel speed (nominal scale 1.0). GNSS is ignored. Starts from the same
initial estimate as the filters."""

import math

import numpy as np

from vse.estimators import model as m


class DeadReckoning:
    name = 'dr'

    def __init__(self, x0, P0=None, params=None):
        self.x = np.array(x0, dtype=float)
        self.x[m.BG] = 0.0
        self.x[m.BA] = 0.0
        self.x[m.S] = 1.0
        self.P = np.full((m.N_STATE, m.N_STATE), np.nan)

    def predict(self, wz, ax, dt):
        px, py, psi, v = self.x[:4]
        self.x[m.PX] = px + v * math.cos(psi) * dt
        self.x[m.PY] = py + v * math.sin(psi) * dt
        self.x[m.YAW] = m.wrap(psi + wz * dt)

    def update_odo(self, z):
        self.x[m.V] = z
        return {'nis': float('nan')}

    def update_gnss(self, z):
        return {'nis': float('nan'), 'accepted': False, 'forced': False}
