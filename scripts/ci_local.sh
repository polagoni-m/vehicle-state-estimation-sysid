#!/usr/bin/env bash
# Run the full pipeline locally (same steps as .github/workflows/ci.yml) and log
# to results/ci_local.log.
#   scripts/ci_local.sh            full run (25 Monte Carlo seeds, robot_localization if installed)
#   SEEDS=5 SKIP_RL=1 scripts/ci_local.sh   quicker run
set -uo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
cd "$REPO"
mkdir -p results/tests results/vnv
LOG=results/ci_local.log
: > "$LOG"
SEEDS=${SEEDS:-25}
JOBS=${JOBS:-4}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=${PY:-$REPO/.venv/bin/python}
[ -x "$PY" ] || PY=python3
NICE="nice -n 10"
FAILED_STEPS=()

step() {
  local name=$1; shift
  echo "=== [$(date +%H:%M:%S)] $name" | tee -a "$LOG"
  if "$@" >> "$LOG" 2>&1; then
    echo "    ok" | tee -a "$LOG"
  else
    echo "    FAILED (exit $?)" | tee -a "$LOG"
    FAILED_STEPS+=("$name")
  fi
}

step "build C++ (cmake)" bash -c "cmake -S cpp -B build/cpp -DCMAKE_BUILD_TYPE=Release && $NICE cmake --build build/cpp -j2"
step "gtest" ./build/cpp/test_ekf --gtest_output=xml:results/tests/gtest.xml
step "system identification" $NICE "$PY" scripts/run_sysid.py
step "localization Monte Carlo ($SEEDS seeds)" $NICE "$PY" scripts/run_localization.py --seeds "$SEEDS" --jobs "$JOBS"
step "closed-loop control + margins" $NICE "$PY" scripts/run_control.py --jobs "$JOBS"
step "C++ vs Python + runtime" $NICE "$PY" scripts/run_cpp_compare.py
if [ -z "${SKIP_RL:-}" ] && [ -x /opt/ros/jazzy/lib/robot_localization/ekf_node ]; then
  step "robot_localization haul_outage_s0" $NICE ros_compare/run_rl.sh data/logs/haul_outage_s0.npz 4
  step "robot_localization haul_nominal_s0" $NICE ros_compare/run_rl.sh data/logs/haul_nominal_s0.npz 4
  step "robot_localization compare" "$PY" ros_compare/compare.py haul_outage_s0 haul_nominal_s0
else
  echo "=== robot_localization comparison skipped" | tee -a "$LOG"
fi
# pytest exits 1 when a requirement fails; that is reported, not fatal. Any other
# non-zero exit (2 interrupted, 3 internal error, 4 usage, 5 no tests) means no
# valid evidence, so the step fails and the old evidence file is not reused.
# Plugin autoload is off so that pytest plugins of a sourced ROS environment
# (launch_testing) cannot break the run; the project plugin is loaded by pytest.ini.
echo "=== [$(date +%H:%M:%S)] pytest (unit / sim / replay)" | tee -a "$LOG"
rm -f results/vnv/pytest.json results/tests/pytest.xml
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 $NICE "$PY" -m pytest -q --junitxml=results/tests/pytest.xml \
  --vnv-report results/vnv/pytest.json >> "$LOG" 2>&1
rc=$?
echo "    pytest exit $rc" | tee -a "$LOG"
if [ $rc -gt 1 ] || [ ! -s results/vnv/pytest.json ]; then
  echo "    FAILED (no valid pytest evidence)" | tee -a "$LOG"
  FAILED_STEPS+=("pytest")
fi
step "traceability matrix" "$PY" -m vnv matrix --pytest results/vnv/pytest.json \
  --gtest results/tests/gtest.xml --out results/vnv
step "report + plots" "$PY" scripts/make_report.py
echo "=== done; failed steps: ${FAILED_STEPS[*]:-none}" | tee -a "$LOG"
[ ${#FAILED_STEPS[@]} -eq 0 ]
