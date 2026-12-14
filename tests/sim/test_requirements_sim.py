"""Sim-level verification: compare the Monte Carlo / closed-loop / identification
results in results/ with the frozen requirement limits."""

import pytest

from conftest import dig, load_result
from vnv import requirements as vreq

# requirement id -> (results file, key prefix inside the file)
SOURCES = {
    'LOC-001': ('localization.json', 'haul_nominal'),
    'LOC-002': ('localization.json', 'haul_nominal'),
    'LOC-003': ('localization.json', 'haul_nominal'),
    'LOC-004': ('localization.json', 'haul_outage'),
    'LOC-005': ('localization.json', 'haul_outage'),
    'LOC-006': ('localization.json', 'haul_nominal'),
    'LOC-007': ('localization.json', 'haul_nominal'),
    'LOC-008': ('localization.json', 'haul_nominal'),
    'LOC-009': ('localization.json', 'haul_nominal'),
    'LOC-010': ('localization.json', 'haul_nominal'),
    'LOC-011': ('localization.json', 'haul_outage'),
    'SID-001': ('sysid.json', ''),
    'SID-002': ('sysid.json', ''),
    'SID-003': ('sysid.json', ''),
    'SID-004': ('sysid.json', ''),
    'CTL-001': ('control.json', 'summary'),
    'CTL-002': ('control.json', 'summary'),
    'CTL-003': ('control.json', 'summary'),
    'CTL-004': ('control.json', ''),
    'CTL-005': ('margins.json', ''),
    'CTL-006': ('margins.json', ''),
    'CTL-007': ('control.json', ''),
}
REQS = vreq.by_id()
SIM_IDS = [rid for rid, r in REQS.items() if 'sim' in r['level']]


def test_every_sim_requirement_has_a_source():
    assert sorted(SIM_IDS) == sorted(SOURCES)


@pytest.mark.parametrize('rid', [pytest.param(r, marks=pytest.mark.req(r)) for r in SIM_IDS])
def test_sim_requirement(rid, check_req):
    fname, prefix = SOURCES[rid]
    data = load_result(fname)
    metric = REQS[rid]['metric']
    if metric.startswith('margins.'):
        metric = metric[len('margins.'):]
    node = dig(data, prefix) if prefix else data
    value = dig(node, metric)
    check_req(rid, value, f'results/{fname}' + (f' [{prefix}]' if prefix else ''))
