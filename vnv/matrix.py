"""Build the requirements traceability matrix.

Inputs
  requirements/vehicle_se.yaml       requirements, levels, acceptance limits
  pytest JSON report                 from vnv.pytest_plugin (unit / sim / replay tests)
  gtest XML files                    C++ GoogleTest results (count as unit level)
  requirements/gtest_map.yaml        requirement id -> gtest name patterns
  requirements/problem_reports.yaml  root-cause notes linked to failing requirements
Outputs (in --out)
  traceability_matrix.csv / .md / .html

Verdict per requirement
  FAIL        any linked test failed
  PASS        every level the requirement names has at least one executed,
              passing test, and nothing failed
  NOT TESTED  no linked test, or a required level has only skipped / missing tests
"""

import argparse
import csv
import datetime
import fnmatch
import glob
import html
import json
import os
import subprocess
from typing import Dict, List
import xml.etree.ElementTree as ET

import yaml

from vnv import GTEST_MAP_FILE, LEVELS, PROBLEM_REPORTS_FILE, REPO_ROOT, REQUIREMENTS_FILE
from vnv import requirements as vreq

PASS, FAIL, NOT_TESTED = 'PASS', 'FAIL', 'NOT TESTED'


def load_gtest_results(paths: List[str]) -> List[Dict]:
    files = []
    for p in paths:
        if os.path.isdir(p):
            files += sorted(glob.glob(os.path.join(p, '*.xml')))
        elif os.path.isfile(p):
            files.append(p)
    out = []
    for f in files:
        root = ET.parse(f).getroot()
        for tc in root.iter('testcase'):
            name = f'{tc.get("classname")}.{tc.get("name")}'
            if tc.find('failure') is not None or tc.find('error') is not None:
                outcome = 'failed'
            elif tc.get('result') == 'skipped' or tc.find('skipped') is not None:
                outcome = 'skipped'
            elif tc.get('status') == 'notrun':
                outcome = 'skipped'
            else:
                outcome = 'passed'
            msg = ''
            fl = tc.find('failure')
            if fl is not None:
                msg = (fl.get('message') or fl.text or '')[:500]
            out.append({'name': name, 'outcome': outcome, 'message': msg, 'level': 'unit',
                        'file': os.path.basename(f)})
    return out


def load_pytest_records(path: str) -> List[Dict]:
    if not path or not os.path.isfile(path):
        return []
    with open(path) as f:
        return json.load(f)['records']


def load_gtest_map(path: str = GTEST_MAP_FILE) -> Dict[str, List[str]]:
    with open(path) as f:
        return yaml.safe_load(f)['map'] or {}


def load_problem_reports(path: str = PROBLEM_REPORTS_FILE) -> List[Dict]:
    if not path or not os.path.isfile(path):
        return []
    with open(path) as f:
        return yaml.safe_load(f).get('reports', []) or []


def _fmt_value(v):
    if v is None:
        return 'n/a'
    if isinstance(v, bool):
        return str(int(v))
    if isinstance(v, float):
        return f'{v:.4g}'
    return str(v)


def build(req_doc: Dict, pytest_records: List[Dict], gtests: List[Dict],
          gtest_map: Dict[str, List[str]], problem_reports: List[Dict] = ()) -> List[Dict]:
    rows = []
    for r in req_doc['requirements']:
        rid = r['id']
        levels = list(r['level'])
        py = [x for x in pytest_records if rid in x['reqs']]
        patterns = gtest_map.get(rid, []) or []
        gt = [g for g in gtests if any(fnmatch.fnmatch(g['name'], p) for p in patterns)]
        unmatched = [p for p in patterns if not any(fnmatch.fnmatch(g['name'], p) for g in gtests)]
        tests_all = py + gt
        names = [x['nodeid'].split('::')[-1] for x in py] + [g['name'] for g in gt]
        failed = [x for x in tests_all if x['outcome'] == 'failed']
        missing = [lv for lv in levels
                   if not any(x['outcome'] == 'passed' and x['level'] == lv for x in tests_all)]
        notes = []
        if not tests_all:
            verdict = NOT_TESTED
            notes.append('no test linked')
        elif failed:
            verdict = FAIL
        elif missing:
            verdict = NOT_TESTED
            for lv in missing:
                skips = [x['message'] for x in tests_all
                         if x['level'] == lv and x['outcome'] == 'skipped']
                notes.append(f'no executed {lv} test' + (f': {skips[0]}' if skips else ''))
        else:
            verdict = PASS
        if unmatched:
            notes.append('gtest pattern(s) matched nothing: ' + ', '.join(unmatched))

        ev_text = []
        for lv in LEVELS:
            items = [x for x in tests_all if x['level'] == lv]
            if not items:
                continue
            npass = sum(x['outcome'] == 'passed' for x in items)
            ev_text.append(f'{lv}: {npass}/{len(items)} passed')
        ev = [e for x in py for e in x['evidence'] if e['req'] == rid]
        for e in ev:
            ev_text.append(f'{e["metric"]} = {_fmt_value(e["value"])} (limit {e["limit"]}; '
                           f'{e["source"]})')
        prs = [p for p in problem_reports if rid in p.get('requirements', [])]
        if verdict == FAIL:
            for p in prs:
                notes.append(f'{p["id"]} ({p.get("status", "open")}): '
                             + ' '.join(str(p.get('summary', '')).split()))
            if not prs:
                notes.append('no problem report yet')
        for x in failed:
            if x.get('message'):
                notes.append(x['message'].replace('\n', ' ')[:300])
        rows.append({
            'id': rid, 'category': r.get('category', ''),
            'requirement': ' '.join(r['text'].split()),
            'level': '/'.join(levels), 'limit': vreq.describe(r['limit']),
            'tests': '; '.join(names), 'verdict': verdict,
            'evidence': ' | '.join(ev_text), 'notes': ' | '.join(notes),
            'set_on': r['set_on'], 'set_at_commit': r['set_at_commit'],
        })
    return rows


def summary(rows: List[Dict]) -> Dict[str, int]:
    n = len(rows)
    npass = sum(r['verdict'] == PASS for r in rows)
    nfail = sum(r['verdict'] == FAIL for r in rows)
    return {'requirements': n, 'verified': npass + nfail, 'pass': npass, 'fail': nfail,
            'not_tested': n - npass - nfail}


def by_category(rows: List[Dict]) -> List[Dict]:
    cats: Dict[str, Dict] = {}
    for r in rows:
        c = cats.setdefault(r['category'], {'category': r['category'], 'requirements': 0,
                                            PASS: 0, FAIL: 0, NOT_TESTED: 0})
        c['requirements'] += 1
        c[r['verdict']] += 1
    return list(cats.values())


def _git_head():
    try:
        return subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=REPO_ROOT,
                              capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return 'unknown'


def write(rows: List[Dict], out_dir: str, req_doc: Dict, provenance: str = ''):
    os.makedirs(out_dir, exist_ok=True)
    cols = ['id', 'category', 'requirement', 'level', 'limit', 'tests', 'verdict', 'evidence',
            'notes', 'set_on', 'set_at_commit']
    with open(os.path.join(out_dir, 'traceability_matrix.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    s = summary(rows)
    with open(os.path.join(out_dir, 'matrix_summary.json'), 'w') as f:
        json.dump(s, f, indent=1)
    meta = req_doc.get('meta', {})
    when = datetime.datetime.now().isoformat(timespec='seconds')
    head = (f'Generated {when} at commit {_git_head()}. Limits frozen on '
            f'{meta.get("thresholds_frozen_on")} at commit {meta.get("baseline_commit")}. '
            f'{provenance}').strip()
    md = ['# Requirements traceability matrix', '', head, '',
          f'**{s["requirements"]} requirements, {s["verified"]} verified '
          f'({s["pass"]} PASS, {s["fail"]} FAIL), {s["not_tested"]} NOT TESTED.**', '',
          '| Category | Requirements | PASS | FAIL | NOT TESTED |', '|---|---|---|---|---|']
    md += [f'| {c["category"]} | {c["requirements"]} | {c[PASS]} | {c[FAIL]} | {c[NOT_TESTED]} |'
           for c in by_category(rows)]
    md += ['', '| ID | Requirement | Level | Limit | Tests | Verdict | Evidence | Notes |',
           '|---|---|---|---|---|---|---|---|']

    def cell(x):
        return str(x).replace('|', '\\|').replace('\n', ' ')
    for r in rows:
        md.append('| ' + ' | '.join(cell(r[c]) for c in ('id', 'requirement', 'level', 'limit', 'tests')) +
                  f' | **{r["verdict"]}** | {cell(r["evidence"])} | {cell(r["notes"])} |')
    with open(os.path.join(out_dir, 'traceability_matrix.md'), 'w') as f:
        f.write('\n'.join(md) + '\n')

    color = {PASS: '#1a7f37', FAIL: '#cf222e', NOT_TESTED: '#9a6700'}
    trs = []
    for r in rows:
        trs.append('<tr>' + ''.join(f'<td>{html.escape(str(r[c]))}</td>' for c in (
            'id', 'requirement', 'level', 'limit', 'tests')) +
            f'<td style="color:{color[r["verdict"]]};font-weight:bold">{r["verdict"]}</td>' +
            ''.join(f'<td>{html.escape(str(r[c]))}</td>' for c in ('evidence', 'notes')) + '</tr>')
    cat = ''.join(f'<tr><td>{html.escape(c["category"])}</td><td>{c["requirements"]}</td>'
                  f'<td>{c[PASS]}</td><td>{c[FAIL]}</td><td>{c[NOT_TESTED]}</td></tr>'
                  for c in by_category(rows))
    page = f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<title>Traceability matrix</title><style>
body{{font-family:system-ui,sans-serif;margin:1em;font-size:12px}}
table{{border-collapse:collapse}}td,th{{border:1px solid #ccc;padding:3px 5px;vertical-align:top}}
th{{background:#f6f8fa}}</style></head><body>
<h2>Requirements traceability matrix</h2><p>{html.escape(head)}</p>
<p><b>{s["requirements"]} requirements, {s["verified"]} verified ({s["pass"]} PASS,
{s["fail"]} FAIL), {s["not_tested"]} NOT TESTED.</b></p>
<table><tr><th>Category</th><th>Requirements</th><th>PASS</th><th>FAIL</th>
<th>NOT TESTED</th></tr>{cat}</table><br>
<table><tr><th>ID</th><th>Requirement</th><th>Level</th><th>Limit</th><th>Tests</th>
<th>Verdict</th><th>Evidence</th><th>Notes</th></tr>{''.join(trs)}</table></body></html>"""
    with open(os.path.join(out_dir, 'traceability_matrix.html'), 'w') as f:
        f.write(page)
    return s


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--pytest', nargs='*', default=[], help='pytest JSON reports')
    p.add_argument('--gtest', nargs='*', default=[], help='gtest XML files or directories')
    p.add_argument('--out', required=True)
    p.add_argument('--requirements', default=REQUIREMENTS_FILE)
    p.add_argument('--problem-reports', default=PROBLEM_REPORTS_FILE)
    p.add_argument('--provenance', default='')
    args = p.parse_args(argv)
    doc = vreq.load(args.requirements)
    records = [r for path in args.pytest for r in load_pytest_records(path)]
    rows = build(doc, records, load_gtest_results(args.gtest), load_gtest_map(),
                 load_problem_reports(args.problem_reports))
    s = write(rows, args.out, doc, args.provenance)
    print(f'{s["requirements"]} requirements, {s["verified"]} verified '
          f'({s["pass"]} PASS, {s["fail"]} FAIL), {s["not_tested"]} NOT TESTED')
    for r in rows:
        print(f'  {r["id"]:<8} {r["verdict"]:<10} {r["evidence"][:110]}')
    return 0
