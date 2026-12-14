import math

import numpy as np
import pytest

from vse import metrics as M, sysid
from vse.vehicle import VehicleParams


def test_cep_of_circular_gaussian():
    rng = np.random.default_rng(0)
    s = 0.5
    e = np.hypot(*rng.normal(0, s, (2, 200000)))
    assert M.cep(e, 50) == pytest.approx(s * math.sqrt(2 * math.log(2)), rel=0.01)
    assert M.cep(e, 95) == pytest.approx(s * math.sqrt(-2 * math.log(0.05)), rel=0.01)


def test_lateral_error_sign_and_magnitude():
    truth = np.array([[0.0, 0.0, math.pi / 2, 0, 0, 0, 0]])
    est = np.array([[-0.3, 1.0, 0, 0, 0, 0, 0]])     # 0.3 m left of a north-heading vehicle
    assert M.lateral_error(est, truth)[0] == pytest.approx(0.3)


def test_nrmse_fit():
    y = np.sin(np.linspace(0, 10, 500))
    assert sysid.nrmse_fit(y, y) == pytest.approx(100.0)
    assert sysid.nrmse_fit(y, np.full_like(y, y.mean())) == pytest.approx(0.0)


@pytest.mark.req('SID-002')
def test_fopdt_fit_recovers_known_model():
    rng = np.random.default_rng(1)
    dt = 0.01
    n = 30000
    u = 0.4 + np.repeat(rng.choice([-0.04, 0.04], n // 1500 + 1), 1500)[:n]
    d = dict(dt=dt, u=u, v=np.zeros(n), u0=0.4, v0=10.0)
    d['v'] = sysid.sim_fopdt(30.0, 15.0, 0.5, d) + rng.normal(0, 0.02, n)
    fo = sysid.fit_fopdt(d)
    assert fo['K'] == pytest.approx(30.0, rel=0.03)
    assert fo['tau'] == pytest.approx(15.0, rel=0.05)
    assert fo['theta'] == pytest.approx(0.5, abs=0.06)


@pytest.mark.req('SID-001')
def test_bicycle_fit_recovers_cornering_stiffness_on_linear_data():
    p = VehicleParams()
    rng = np.random.default_rng(2)
    dt = 0.01
    t = np.arange(0, 60, dt)
    u = 0.03 * np.sign(np.sin(2 * math.pi * 0.3 * t + 2 * np.sin(0.7 * t)))
    d = dict(dt=dt, u=u, v=10.0)
    Y = sysid.sim_bicycle((1.5e6, 2.2e6, 0.3), d, p)
    d['r'] = Y[:, 0] + rng.normal(0, 1e-4, len(t))
    d['ay'] = Y[:, 1] + rng.normal(0, 1e-3, len(t))
    b = sysid.fit_bicycle(d, p)
    assert b['Cf'] == pytest.approx(1.5e6, rel=0.02)
    assert b['Cr'] == pytest.approx(2.2e6, rel=0.02)
    assert b['tau_steer'] == pytest.approx(0.3, rel=0.02)


def test_frequency_response_of_known_system():
    p = VehicleParams()
    rng = np.random.default_rng(3)
    dt = 0.01
    u = rng.normal(0, 0.03, 60000)
    d = dict(dt=dt, u=u, v=10.0)
    d['r'] = sysid.sim_bicycle((p.Cf, p.Cr, p.tau_steer), d, p)[:, 0]
    f, H, coh = sysid.freq_response(d)
    G = sysid.bicycle_freq((p.Cf, p.Cr, p.tau_steer), 10.0, f, p)
    band = (f > 0.05) & (f < 1.0)
    err = 20 * np.log10(np.abs(H[band]) / np.abs(G[band]))
    assert np.sqrt(np.mean(err ** 2)) < 0.5
