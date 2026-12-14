#!/usr/bin/env bash
# Run the robot_localization ekf_node on a bag written from a simulator log.
#   ros_compare/run_rl.sh data/logs/haul_outage_s0.npz [rate]
# Output: ros_compare/work/<name>/rl_odom.csv (deleted bag afterwards).
# Uses ROS_DOMAIN_ID=78 and only stops the processes it started.
set -euo pipefail
LOG=$1
RATE=${2:-4}
REPO=$(cd "$(dirname "$0")/.." && pwd)
NAME=$(basename "$LOG" .npz)
WORK=$REPO/ros_compare/work/$NAME
export ROS_DOMAIN_ID=78
set +u
source /opt/ros/jazzy/setup.bash
set -u
rm -rf "$WORK"
mkdir -p "$WORK"
/usr/bin/python3 "$REPO/ros_compare/write_bag.py" "$REPO/$LOG" "$WORK/bag"

# initial state / covariance from the log (same start as the project's filters)
read -r INIT COV < <(/usr/bin/python3 - "$REPO/$LOG" <<'EOF'
import json, sys, numpy as np
z = np.load(sys.argv[1], allow_pickle=False)
m = json.loads(str(z['meta']))
x = m['x0_est']; p = m['P0']
s = [0.0] * 15
s[0], s[1], s[5], s[6] = x[0], x[1], x[2], x[3]
c = [1e-9] * 15
c[0], c[1], c[5], c[6], c[7], c[11], c[12] = p[0], p[1], p[2], p[3], 0.01, 0.01, 0.01
cov = [0.0] * 225
for i in range(15):
    cov[i * 16] = c[i]
print('[' + ','.join(repr(float(v)) for v in s) + ']', '[' + ','.join(repr(float(v)) for v in cov) + ']')
EOF
)
sed -e "s/INITIAL_STATE/$INIT/" -e "s/INITIAL_COV/$COV/" "$REPO/ros_compare/ekf_template.yaml" > "$WORK/ekf.yaml"

/usr/bin/python3 "$REPO/ros_compare/record_odom.py" "$WORK/rl_odom.csv" > "$WORK/recorder.log" 2>&1 &
REC=$!
/opt/ros/jazzy/lib/robot_localization/ekf_node --ros-args --params-file "$WORK/ekf.yaml" \
    -r __node:=ekf_filter_node > "$WORK/ekf_node.log" 2>&1 &
EKF=$!
cleanup() { kill "$EKF" "$REC" 2>/dev/null || true; }
trap cleanup EXIT
sleep 4
ros2 bag play "$WORK/bag" --clock 200 -r "$RATE" > "$WORK/play.log" 2>&1
sleep 2
kill -INT "$EKF" 2>/dev/null || true
kill -TERM "$REC" 2>/dev/null || true
wait "$REC" 2>/dev/null || true
wait "$EKF" 2>/dev/null || true
trap - EXIT
rm -rf "$WORK/bag"
wc -l "$WORK/rl_odom.csv"
