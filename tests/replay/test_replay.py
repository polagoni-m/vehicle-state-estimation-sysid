"""Log-replay level: estimators re-run on recorded sensor logs (data/logs)."""

import json
import os
import subprocess
import sys

import numpy as np
import pytest

from conftest import ROOT, load_result
from vse import sim
from vse.logio import load_log
from vse.replay import run_estimator

LOGS = os.path.join(ROOT, 'data', 'logs')
CPP = os.path.join(ROOT, 'build', 'cpp', 'ekf_replay')


def data_log(name):
    path = os.path.join(LOGS, name + '.npz')
    if not os.path.exists(path):
        pytest.skip(f'{path} missing (run scripts/run_localization.py)')
    return load_log(path)


@pytest.mark.req('LOC-014')
@pytest.mark.parametrize('est', ['ekf', 'ukf', 'dr'])
def test_replay_is_bit_identical(est, check_req):
    log = data_log('haul_outage_s0')
    a = run_estimator(est, log, keep_P_every=0)
    b = run_estimator(est, log, keep_P_every=0)
    diff = float(np.max(np.abs(a['x'] - b['x'])))
    check_req('LOC-014', diff, f'data/logs/haul_outage_s0.npz ({est})')


@pytest.mark.req('LOC-014')
def test_replay_reproduces_closed_loop_ekf(tmp_path):
    path = tmp_path / 'lc.npz'
    live = sim.run_closed_loop('lane_change', 'stanley', 'ekf', seed=7, log_path=str(path))
    rep = run_estimator('ekf', load_log(str(path)), keep_P_every=0)
    assert np.array_equal(rep['x'], live['est'])


def test_replay_cli_json():
    out = subprocess.run([sys.executable, '-m', 'vse.replay', os.path.join(LOGS, 'haul_nominal_s0.npz'),
                          '--estimator', 'ekf', 'dr', '--json'], cwd=ROOT, capture_output=True,
                         text=True, check=True)
    s = json.loads(out.stdout)
    assert s['ekf']['pos_rmse'] < s['dr']['pos_rmse']


@pytest.mark.req('LOC-012')
def test_cpp_ekf_matches_python_on_full_log(tmp_path, check_req):
    if not os.path.exists(CPP):
        pytest.skip('build/cpp/ekf_replay not built')
    sys.path.insert(0, os.path.join(ROOT, 'scripts'))
    from export_replay_csv import export
    log = data_log('haul_nominal_s0')
    inp, outp = tmp_path / 'in.csv', tmp_path / 'out.csv'
    export(log, str(inp))
    subprocess.run([CPP, str(inp), str(outp), '1'], check=True, capture_output=True)
    xc = np.loadtxt(outp, delimiter=',', skiprows=1)[:, 1:]
    xp = run_estimator('ekf', log, keep_P_every=0)['x']
    d = np.abs(xc - xp)
    d[:, 2] = np.abs((xc[:, 2] - xp[:, 2] + np.pi) % (2 * np.pi) - np.pi)
    check_req('LOC-012', float(d.max()), 'data/logs/haul_nominal_s0.npz, C++ vs Python')


@pytest.mark.req('LOC-013')
def test_cpp_runtime(check_req):
    rt = load_result('runtime.json')
    check_req('LOC-013', rt['cpp_ekf_step_us_mean'], 'results/runtime.json')
