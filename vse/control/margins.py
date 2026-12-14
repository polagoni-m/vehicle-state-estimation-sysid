"""Gain and phase margins of the linearized lateral loops (python-control).

Plant (straight path, speed v): dynamic bicycle with first-order steering
actuator plus path-error kinematics, states x = [vy, r, delta, e_psi, e_y]
    e_psi' = r
    e_y'   = v e_psi + vy - lr r       (rear-axle lateral velocity)
The loop is broken at the steering command, with a second-order Pade
approximation of a one-control-period (50 ms) delay D(s) for sampling, hold
and computation.

Stanley and Pure Pursuit are static state feedback u = -K x:
    L(s) = K (sI - A)^-1 B D(s)
The MPC (unconstrained, straight path) is not static. Its first move is
    u_k = -k_y e_y - k_psi e_psi - k_d delta_hat + a u_(k-1)
where delta_hat is the controller's own actuator model (driven by u, not
measured on the plant) and a u_(k-1) comes from the steering-rate penalty
r_d. Both are controller states, so they stay inside the controller when the
loop is broken at u:
    C(s) = 1 / (1 + k_d / (tau s + 1) - a D_T(s))      (D_T: Pade, one control period)
    L(s) = [k_psi, k_y] (sI - A)^-1 B D(s) C(s)
"""

import math

import control as ct
import numpy as np

from vse.sysid import bicycle_ss
from vse.vehicle import VehicleParams


def loop_plant(Cf, Cr, tau, v, p: VehicleParams):
    A3, B3, _ = bicycle_ss(Cf, Cr, tau, v, p)
    A = np.zeros((5, 5))
    A[:3, :3] = A3
    A[3, 1] = 1.0
    A[4, 0] = 1.0
    A[4, 1] = -p.lr
    A[4, 3] = v
    B = np.zeros((5, 1))
    B[:3] = B3
    return A, B


def controller_gain(ctrl, v):
    """Gain on the plant states [vy, r, delta, e_psi, e_y] (the estimated part)."""
    K = np.zeros(5)
    if ctrl.name in ('stanley', 'pure_pursuit'):
        k_psi, k_y = ctrl.gain(v)
        K[3], K[4] = k_psi, k_y
    elif ctrl.name == 'mpc':
        k = ctrl.gain(v)          # on (e_y, e_psi, delta_hat); delta_hat is a controller state
        K[4], K[3] = k[0], k[1]
    return K


def controller_dynamics(ctrl, v):
    """Transfer function of the controller's internal states (1 for static controllers)."""
    if ctrl.name != 'mpc':
        return ct.tf([1.0], [1.0]), {}
    k_d = float(ctrl.gain(v)[2])
    a = ctrl.prev_input_gain(v)
    num, den = ct.pade(ctrl.ctrl_dt, 2)
    C = 1 / (1 + k_d * ct.tf([1.0], [ctrl.tau, 1.0]) - a * ct.tf(num, den))
    return C, {'k_delta_hat': k_d, 'k_u_prev': a}


def margins(Cf, Cr, tau, v, ctrl, p: VehicleParams = None, delay=0.05):
    p = p or VehicleParams()
    A, B = loop_plant(Cf, Cr, tau, v, p)
    K = controller_gain(ctrl, v)
    C, extra = controller_dynamics(ctrl, v)
    Lss = ct.ss(A, B, K.reshape(1, -1), np.zeros((1, 1)))
    num, den = ct.pade(delay, 2)
    Ls = ct.tf(Lss) * ct.tf(num, den) * C
    gm, pm, wcg, wcp = ct.margin(Ls)
    cl = ct.feedback(Ls, 1)
    stable = bool(np.all(np.real(ct.poles(cl)) < 0))
    gm_db = 20 * math.log10(gm) if np.isfinite(gm) and gm > 0 else float('inf')
    out = {'gm_db': gm_db, 'pm_deg': float(pm), 'w_gm_rad_s': float(wcg),
           'w_pm_rad_s': float(wcp), 'closed_loop_stable': stable, 'v': v,
           'delay_s': delay, 'K': K.tolist()}
    out.update(extra)
    return out
