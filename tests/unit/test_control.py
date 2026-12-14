import math

import control as ct
import numpy as np
import pytest

from vse import paths as P
from vse.control import lateral as lat
from vse.control.longitudinal import SpeedPID
from vse.control.margins import margins
from vse.vehicle import VehicleParams

L = VehicleParams().L


def straight():
    x = np.arange(0, 200, 0.25)
    return P.Path(x, np.zeros_like(x))


@pytest.mark.parametrize('name', ['stanley', 'pure_pursuit', 'mpc'])
def test_on_path_straight_gives_zero_steering(name):
    c = lat.make(name, L)
    assert c(straight(), 50.0, 0.0, 0.0, 10.0) == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize('name', ['stanley', 'pure_pursuit', 'mpc'])
def test_left_offset_steers_right(name):
    c = lat.make(name, L)
    assert c(straight(), 50.0, 1.0, 0.0, 10.0) < -1e-3


def test_pure_pursuit_on_circle_returns_kinematic_steering():
    R = 50.0
    x, y = P.from_curvature([(300.0, 1 / R, 1 / R)])
    path = P.Path(x, y)
    c = lat.PurePursuit(L)
    d = c(path, x[400], y[400], float(path.psi[400]), 8.0)
    ld = c.lookahead(8.0)
    alpha = ld / (2 * R)          # target ld of arc ahead: chord angle = half the arc angle
    assert d == pytest.approx(math.atan(2 * L * math.sin(alpha) / ld), rel=0.01)
    assert d == pytest.approx(math.atan(L / R), rel=0.05)


def test_speed_pid_feedforward_inverts_model():
    pid = SpeedPID(K=30.0, tau=20.0, theta=0.5, u0=0.4, v0=10.0)
    assert pid.feedforward(10.0, 0.0) == pytest.approx(0.4)
    assert pid.feedforward(13.0, 0.0) == pytest.approx(0.5)
    assert pid(10.0, 10.0, 0.0, 0.05) == pytest.approx(0.4)


@pytest.mark.req('CTL-005', 'CTL-006')
def test_margin_computation_matches_textbook_loop():
    # L(s) = 2 / (s (s + 1)): crossover where w^2 sqrt(1 + w^2) = 2, PM = 180 - 90 - atan(w)
    Ls = ct.tf([2.0], [1.0, 1.0, 0.0])
    gm, pm, _, wcp = ct.margin(Ls)
    w = 1.2496
    assert wcp == pytest.approx(w, rel=1e-3)
    assert pm == pytest.approx(90.0 - math.degrees(math.atan(w)), rel=1e-3)
    assert not np.isfinite(gm)


def test_stanley_loop_margins_are_finite_and_closed_loop_stable():
    p = VehicleParams()
    m = margins(p.Cf, p.Cr, p.tau_steer, 10.0, lat.Stanley(L), p)
    assert m['closed_loop_stable']
    assert np.isfinite(m['pm_deg'])
