"""Tooling tests for the requirements / matrix code."""

from vnv import matrix, requirements as vreq


def test_requirements_file_is_valid_and_sized():
    doc = vreq.load()
    assert 15 <= len(doc['requirements']) <= 25


def test_check_ops():
    assert vreq.check(0.4, {'op': '<=', 'value': 0.5})
    assert not vreq.check(float('nan'), {'op': '<=', 'value': 0.5})
    assert vreq.check(2.0, {'op': 'between', 'value': [1.5, 2.5]})
    assert not vreq.check(None, {'op': '>=', 'value': 1})


def test_matrix_verdicts():
    doc = {'requirements': [
        {'id': 'A', 'text': 'a', 'level': ['unit', 'sim'], 'limit': {'op': '<=', 'value': 1},
         'set_on': 'x', 'set_at_commit': 'y'},
        {'id': 'B', 'text': 'b', 'level': ['sim'], 'limit': {'op': '<=', 'value': 1},
         'set_on': 'x', 'set_at_commit': 'y'},
        {'id': 'C', 'text': 'c', 'level': ['sim'], 'limit': {'op': '<=', 'value': 1},
         'set_on': 'x', 'set_at_commit': 'y'},
    ]}
    recs = [
        {'nodeid': 't::a1', 'reqs': ['A'], 'level': 'unit', 'outcome': 'passed', 'message': '', 'evidence': []},
        {'nodeid': 't::a2', 'reqs': ['A'], 'level': 'sim', 'outcome': 'passed', 'message': '', 'evidence': []},
        {'nodeid': 't::b', 'reqs': ['B'], 'level': 'sim', 'outcome': 'failed', 'message': 'E x', 'evidence': []},
        {'nodeid': 't::c', 'reqs': ['C'], 'level': 'sim', 'outcome': 'skipped', 'message': 'no file', 'evidence': []},
    ]
    rows = {r['id']: r['verdict'] for r in matrix.build(doc, recs, [], {}, [])}
    assert rows == {'A': 'PASS', 'B': 'FAIL', 'C': 'NOT TESTED'}
