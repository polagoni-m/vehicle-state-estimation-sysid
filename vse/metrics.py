"""Accuracy and consistency metrics: RMSE, CEP, lateral error, NEES/NIS."""

import numpy as np
from scipy import stats

from vse.estimators import model as em


def pos_error(x_est, truth):
    return np.hypot(x_est[:, 0] - truth[:, 0], x_est[:, 1] - truth[:, 1])


def lateral_error(x_est, truth):
    """Position error component perpendicular to the true heading (left positive)."""
    dx = x_est[:, 0] - truth[:, 0]
    dy = x_est[:, 1] - truth[:, 1]
    psi = truth[:, 2]
    return -np.sin(psi) * dx + np.cos(psi) * dy


def yaw_error(x_est, truth):
    return em.wrap(x_est[:, 2] - truth[:, 2])


def rmse(e):
    e = np.asarray(e)
    return float(np.sqrt(np.mean(e ** 2))) if e.size else float('nan')


def cep(err, p):
    """Circular error probable: radius containing p percent of horizontal errors."""
    err = np.asarray(err)
    return float(np.percentile(err, p)) if err.size else float('nan')


def state_error(x_est, x_true):
    e = x_est - x_true
    e[..., em.YAW] = em.wrap(e[..., em.YAW])
    return e


def nees(e, P):
    return float(e @ np.linalg.solve(P, e))


def chi2_bounds(dof, n_runs, conf=0.95):
    """Two-sided bounds of the n_runs-average of a chi-square(dof) statistic."""
    a = (1 - conf) / 2
    return (stats.chi2.ppf(a, dof * n_runs) / n_runs, stats.chi2.ppf(1 - a, dof * n_runs) / n_runs)


def outage_mask(t, outages):
    m = np.zeros(len(t), bool)
    for t0, t1 in outages:
        m |= (t >= t0) & (t < t1)
    return m
