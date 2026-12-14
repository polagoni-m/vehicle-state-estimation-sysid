"""State estimators (own implementations; no estimator library code)."""

from vse.estimators.dead_reckoning import DeadReckoning
from vse.estimators.ekf import EKF
from vse.estimators.ukf import UKF

ESTIMATORS = {'ekf': EKF, 'ukf': UKF, 'dr': DeadReckoning}


def make(name, x0, P0=None, params=None):
    return ESTIMATORS[name](x0, P0, params)
