"""Requirements traceability for vehicle-state-estimation-sysid.

Adapted from the V&V tooling of the px4-offboard-autonomy project
(requirements YAML, pytest evidence plugin, matrix generator): the levels
here are unit / sim / replay instead of unit / SITL.
"""

import os

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REQUIREMENTS_FILE = os.path.join(REPO_ROOT, 'requirements', 'vehicle_se.yaml')
GTEST_MAP_FILE = os.path.join(REPO_ROOT, 'requirements', 'gtest_map.yaml')
PROBLEM_REPORTS_FILE = os.path.join(REPO_ROOT, 'requirements', 'problem_reports.yaml')
LEVELS = ('unit', 'sim', 'replay')
