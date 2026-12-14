import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from vnv import requirements as vreq  # noqa: E402

RESULTS = os.path.join(ROOT, 'results')


def load_result(name):
    path = os.path.join(RESULTS, name)
    if not os.path.exists(path):
        pytest.skip(f'results/{name} missing (run scripts/ci_local.sh)')
    with open(path) as f:
        return json.load(f)


def dig(d, dotted):
    for part in dotted.split('.'):
        d = d[part]
    return d


@pytest.fixture
def check_req(evidence):
    """Compare a measured value with the requirement's frozen limit, record evidence, assert."""
    reqs = vreq.by_id()

    def run(rid, value, source):
        r = reqs[rid]
        ok = vreq.check(value, r['limit'])
        evidence(rid, r['metric'], value, vreq.describe(r['limit']), ok, source)
        assert ok, f'{rid}: {r["metric"]} = {value!r} violates {vreq.describe(r["limit"])}'
    return run
