import math

import numpy as np
import pytest

from vse.sensors import SensorConfig, SensorSuite
from vse.vehicle import Vehicle, VehicleParams, VehicleState, linear_lateral_ss


def steady_yaw_rate(v, delta, p):
    return v * delta / (p.L + p.understeer_gradient() * v * v)


@pytest.mark.parametrize('v', [6.0, 10.0, 14.0])
def test_dynamic_steady_state_yaw_rate_matches_bicycle_gain(v):
    p = VehicleParams()
    veh = Vehicle(p, VehicleState(vx=v, delta=0.02), dt=0.01)
    u = p.resistance(v) / p.F_max
    veh.s[7] = u * p.F_max
    veh._u_buf = [u] * len(veh._u_buf)
    for _ in range(1500):
        veh.step(u, 0.02)
    assert veh.s[5] == pytest.approx(steady_yaw_rate(veh.s[3], 0.02, p), rel=0.02)


def test_kinematic_model_has_no_slip():
    p = VehicleParams()
    veh = Vehicle(p, VehicleState(vx=8.0), model='kinematic', dt=0.01)
    for _ in range(500):
        veh.step(p.resistance(8.0) / p.F_max, 0.05)
    assert veh.s[5] == pytest.approx(veh.s[3] * math.tan(veh.s[6]) / p.L, rel=1e-6)


def test_steering_actuator_rate_limit():
    p = VehicleParams()
    veh = Vehicle(p, VehicleState(vx=8.0), dt=0.01)
    veh.step(0.3, 0.5)
    assert veh.s[6] == pytest.approx(p.steer_rate_max * 0.01)


def test_linear_lateral_model_is_stable_and_understeering():
    p = VehicleParams()
    A, _ = linear_lateral_ss(p, 10.0)
    assert np.all(np.linalg.eigvals(A).real < 0)
    assert p.understeer_gradient() > 0


def test_sensors_are_deterministic_per_seed():
    a = SensorSuite(SensorConfig(), 1000, seed=3)
    b = SensorSuite(SensorConfig(), 1000, seed=3)
    c = SensorSuite(SensorConfig(), 1000, seed=4)
    assert np.array_equal(a.gnss_white, b.gnss_white) and np.array_equal(a.bg, b.bg)
    assert not np.array_equal(a.gnss_white, c.gnss_white)


def test_gnss_outage_and_rates():
    s = SensorSuite(SensorConfig(outages=[(1.0, 2.0)]), 400, seed=0)
    due = [k for k in range(400) if s.gnss_due(k)]
    assert all(k % 10 == 0 for k in due)
    assert not any(100 <= k < 200 for k in due)
    assert 300 in due
    assert sum(s.odo_due(k) for k in range(400)) == 200


def test_gyro_noise_statistics():
    cfg = SensorConfig()
    s = SensorSuite(cfg, 200000, seed=1)
    assert np.std(s.gyro_noise) == pytest.approx(cfg.gyro_sigma, rel=0.02)
    assert np.std(s.gnss_white[:, 0]) == pytest.approx(cfg.gnss_sigma, rel=0.02)
