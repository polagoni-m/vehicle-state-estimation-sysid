import math

import numpy as np
import pytest

from vse.estimators import EKF, UKF, model as em
from vse import metrics as M

X0 = np.array([12.0, -3.0, 0.7, 9.5, 0.003, -0.02, 1.01])


def P0():
    return em.FilterParams().P0()


def test_jacobian_matches_finite_difference():
    dt, wz, ax = 0.01, 0.05, 0.3
    F = em.F_jacobian(X0, dt)
    h = 1e-6
    for j in range(em.N_STATE):
        xp, xm = X0.copy(), X0.copy()
        xp[j] += h
        xm[j] -= h
        d = (em.f(xp, wz, ax, dt) - em.f(xm, wz, ax, dt)) / (2 * h)
        assert np.allclose(F[:, j], d, atol=1e-7)


def test_batch_process_model_matches_single():
    X = np.column_stack([X0, X0 + 0.1])
    Y = em.f_batch(X, 0.05, 0.3, 0.01)
    assert np.allclose(Y[:, 0], em.f(X0, 0.05, 0.3, 0.01))


@pytest.mark.req('LOC-007')
@pytest.mark.parametrize('cls', [EKF, UKF])
def test_gate_rejects_multipath_jump(cls):
    f = cls(X0, P0())
    r = f.update_gnss(X0[:2] + np.array([4.0, 0.0]))
    assert not r['accepted'] and r['nis'] > em.CHI2_2DOF_99
    assert np.array_equal(f.x, X0)


@pytest.mark.parametrize('cls', [EKF, UKF])
def test_gate_accepts_consistent_fix_and_forces_after_ten(cls):
    f = cls(X0, P0())
    assert f.update_gnss(X0[:2] + 0.3)['accepted']
    g = cls(X0, P0())
    res = [g.update_gnss(X0[:2] + np.array([25.0, 0.0])) for _ in range(11)]
    assert [r['accepted'] for r in res] == [False] * 10 + [True]
    assert res[-1]['forced']


def test_ekf_and_ukf_agree_on_near_linear_problem():
    e, u = EKF(X0, P0()), UKF(X0, P0())
    rng = np.random.default_rng(0)
    for k in range(300):
        wz, ax = 0.02 + 0.002 * rng.standard_normal(), 0.1
        e.predict(wz, ax, 0.01)
        u.predict(wz, ax, 0.01)
        if k % 2 == 0:
            z = 9.6 + 0.05 * rng.standard_normal()
            e.update_odo(z)
            u.update_odo(z)
        if k % 10 == 0:
            z = e.x[:2] + 0.3 * rng.standard_normal(2)
            e.update_gnss(z)
            u.update_gnss(z)
    assert np.allclose(e.x, u.x, atol=2e-3)
    assert np.allclose(np.diag(e.P), np.diag(u.P), rtol=0.05)


def test_ukf_yaw_mean_across_wrap():
    x = X0.copy()
    x[em.YAW] = math.pi - 0.01
    u = UKF(x, P0())
    u.predict(0.0, 0.0, 0.01)
    expected = em.f(x, 0.0, 0.0, 0.01)[em.YAW]      # same mean as the EKF prediction
    assert abs(em.wrap(u.x[em.YAW] - expected)) < 1e-9


def test_covariance_symmetric_positive_definite_after_many_steps():
    f = EKF(X0, P0())
    for k in range(2000):
        f.predict(0.02, 0.1, 0.01)
        if k % 2 == 0:
            f.update_odo(9.6)
        if k % 10 == 0:
            f.update_gnss(f.x[:2] + 0.2)
    assert np.allclose(f.P, f.P.T, atol=1e-12)
    assert np.all(np.linalg.eigvalsh(f.P) > 0)


def test_nees_of_correct_covariance_averages_state_dimension():
    rng = np.random.default_rng(5)
    P = P0()
    e = rng.multivariate_normal(np.zeros(7), P, 20000)
    nees = np.array([M.nees(x, P) for x in e])
    assert nees.mean() == pytest.approx(7.0, rel=0.03)
    lo, hi = M.chi2_bounds(7, 25)
    assert lo < 7.0 < hi
