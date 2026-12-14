"""Longitudinal speed control: PI(D) with feed-forward from the identified
first-order-plus-delay throttle-to-speed model.

Model around the operating point (u0, v0):  tau dv/dt = -(v - v0) + K (u - u0)
Feed-forward:  u_ff = u0 + (v_ref - v0) / K + tau / K * a_ref
PI gains from the IMC rule with closed-loop time constant tau_c:
    Kp = tau / (K (tau_c + theta)),  Ki = Kp / tau
"""

import numpy as np


class SpeedPID:
    def __init__(self, K, tau, theta, u0, v0, tau_c=3.0, kd=0.0, u_min=-1.0, u_max=1.0,
                 use_ff=True):
        self.K, self.tau, self.theta, self.u0, self.v0 = K, tau, theta, u0, v0
        self.kp = tau / (K * (tau_c + theta))
        self.ki = self.kp / tau
        self.kd = kd
        self.u_min, self.u_max = u_min, u_max
        self.use_ff = use_ff
        self.integ = 0.0
        self.prev_e = None

    @classmethod
    def from_sysid(cls, ident: dict, **kw):
        return cls(ident['K'], ident['tau'], ident['theta'], ident['u0'], ident['v0'], **kw)

    def feedforward(self, v_ref, a_ref):
        return self.u0 + (v_ref - self.v0) / self.K + self.tau / self.K * a_ref

    def __call__(self, v_meas, v_ref, a_ref, dt):
        e = v_ref - v_meas
        ff = self.feedforward(v_ref, a_ref) if self.use_ff else 0.0
        de = 0.0 if self.prev_e is None else (e - self.prev_e) / dt
        self.prev_e = e
        u_unsat = ff + self.kp * e + self.integ + self.kd * de
        u = float(np.clip(u_unsat, self.u_min, self.u_max))
        if u == u_unsat:                # conditional integration (anti-windup)
            self.integ += self.ki * e * dt
        return u
