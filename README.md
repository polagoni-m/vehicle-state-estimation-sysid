# vehicle-state-estimation-sysid

![EKF vs dead reckoning through a simulated GNSS outage](docs/media/demo.gif)

*Simulation log replay: the repo's NumPy EKF (GNSS + IMU + wheel speed) and dead-reckoning baseline re-run on the committed simulated haul-truck log `data/logs/haul_outage_s0.npz`, t = 140 to 196 s around the 150-180 s GNSS outage: top-down view vs ground truth and position error on a log scale; 6x speed*

State estimation, system identification and path-tracking control for a
**simulated** Ackermann vehicle: a 60 t haul-truck-like dynamic bicycle model
with GNSS, IMU and wheel-speed sensor models. All work here is simulation and
deterministic log replay. Requirements with numeric limits were committed
before any estimator code (commit 058ef5f). Tests at unit, simulation and
log-replay level are linked to them. The traceability matrix reports
PASS / FAIL per requirement, and each failure has a problem report. No limit
was changed to make a test pass.

What is in it:

- **Estimation**: 7-state EKF and UKF (NumPy) fusing 10 Hz GNSS, 100 Hz IMU
  and 50 Hz wheel speed, with a chi-square NIS gate for GNSS multipath. A
  dead-reckoning baseline. A C++17/Eigen port of the EKF that matches Python
  to 2.84e-14. A comparison with `robot_localization` `ekf_node` (ROS 2 Jazzy)
  on the same logs replayed as rosbag2.
- **System identification**: dynamic bicycle (Cf, Cr, steering lag) by
  output-error least squares, kinematic bicycle, ARX(2,2), FOPDT
  throttle-to-speed, and a Welch frequency-response check.
- **Control**: Stanley, Pure Pursuit and linear MPC (OSQP) lateral
  controllers, and a PI speed controller with FOPDT feed-forward. Stability
  margins of the linearized lateral loops (python-control).
- **V&V**: 25 requirements (`requirements/vehicle_se.yaml`), a traceability
  matrix (`results/vnv/`), problem reports
  (`requirements/problem_reports.yaml`) and an accuracy-qualification report
  (`results/accuracy_qualification.md`).

## Architecture

```
vse/vehicle.py        dynamic + kinematic bicycle, steering actuator (lag, rate/angle limits),
                      drive-force lag + transport delay, rolling/driveline/aero resistance
vse/sensors.py        GNSS (white + Gauss-Markov + multipath + outages), IMU (bias random walk),
                      wheel speed (scale error, noise); all seeded
vse/paths.py          figure8, lane change, haul loop (speed profile from lateral/longitudinal limits)
vse/sim.py            closed/open-loop simulator with logging (.npz logs)
vse/estimators/       model.py (shared process/measurement models), ekf.py, ukf.py, dead_reckoning.py
vse/replay.py         deterministic log replay CLI  (python -m vse.replay LOG.npz --estimator ekf ukf dr)
vse/sysid.py          bicycle OE least squares, kinematic fit, ARX, FOPDT, Welch FRF
vse/control/          lateral.py (Stanley, Pure Pursuit, MPC), longitudinal.py (PI + FF), margins.py
vse/metrics.py        RMSE, CEP, lateral error, NEES/NIS, chi-square bounds
cpp/                  C++17/Eigen EKF, ekf_replay tool, GoogleTest suite
ros_compare/          rosbag2 writer, robot_localization ekf_node config/runner, comparison
vnv/                  requirements loader, pytest plugin (evidence capture), traceability matrix
scripts/              run_sysid / run_localization / run_control / run_cpp_compare, make_report, ci_local.sh
tests/unit|sim|replay pytest suites; each test is tagged with the requirement ids it verifies
```

Data flow: the simulator writes sensor logs, the estimators run on them
(online, or offline by replay), the run_* scripts write JSON/CSV to
`results/`, pytest compares those metrics against the frozen limits and records
evidence, `python -m vnv matrix` builds the matrix, and
`scripts/make_report.py` writes `results/summary.md`, the qualification report
and the plots.

## Key equations

**Vehicle (truth).** Dynamic bicycle at the CG with linear tires
(`F_y = C alpha`, friction-capped), first-order steering actuator
`delta' = (delta_cmd - delta) / tau_steer` with rate and angle limits, and drive
force with lag and transport delay. The kinematic bicycle is kept for low speed
and comparison.

**Filter state** (rear-axle reference): `x = [px, py, psi, v, bg, ba, s]`.
Process model driven by the IMU, step `dt`:

```
px+  = px + v cos(psi) dt          psi+ = psi + (wz - bg) dt
py+  = py + v sin(psi) dt          v+   = v + (ax - ba) dt
bg, ba, s: random walks (through Q)
```

Measurements: GNSS `z = [px, py] + n`, `R = sigma_gnss^2 I` (sigma_gnss = 0.5 m in
the filter); wheel speed `z = s v + n`.

**EKF**: `P- = F P F^T + Q`, `S = H P- H^T + R`, `K = P- H^T S^-1`, Joseph-form
update `P+ = (I - K H) P- (I - K H)^T + K R K^T`.
**UKF**: scaled sigma points (alpha = 1, beta = 2, kappa = 0, 15 points), with yaw
residuals wrapped.

**Gating and consistency**: `NIS = y^T S^-1 y` with GNSS rejected if
NIS > chi2_2(0.99) = 9.21. After 10 consecutive rejections the next fix is
accepted anyway, so the filter cannot lock itself out after an outage.
`NEES = e^T P^-1 e`, and its average over N Monte Carlo runs is checked
against two-sided 95 % chi-square bounds `chi2_{N n}(0.025, 0.975) / N`.

**System identification**: fit `= 100 (1 - ||y - yhat|| / ||y - mean(y)||)` %.
The bicycle model (Cf, Cr, tau) is fitted by output-error nonlinear least
squares on gyro yaw rate and lateral acceleration (chirp for training, PRBS
held out). FOPDT `tau v' = -(v - v0) + K (u(t - theta) - u0)`. The
non-parametric FRF is `H = P_xy / P_xx`, using frequencies with coherence >= 0.9.

**Controllers**:
Stanley `delta = -e_psi - atan(k e_f / (v + k_soft)) + K_us v^2 kappa`;
Pure Pursuit `delta = atan(2 L sin(alpha) / l_d)` with `l_d = clip(k_ld v, l_min, l_max)`;
MPC on `e_y' = v e_psi`, `e_psi' = v delta / (L + K_us v^2) - v kappa`,
`delta' = (u - delta) / tau`, with cost
`sum q_y e_y^2 + q_psi e_psi^2 + r u^2 + r_d du^2` and steering angle/rate
constraints, solved by OSQP;
speed `u = u0 + (v_ref - v0)/K + (tau/K) a_ref + PI`, IMC gains
`Kp = tau / (K (tau_c + theta))`, `Ki = Kp / tau`.

**Margins**: `L(s) = K (sI - A)^-1 B D(s)` on states `[vy, r, delta, e_psi, e_y]`,
with the loop broken at the steering command and `D(s)` a 2nd-order Pade
approximation of a 50 ms delay. The MPC is not a static gain: its first move
is `u = -k_y e_y - k_psi e_psi - k_d delta_hat + a u_prev`, where `delta_hat`
is the controller's own actuator model and `a u_prev` comes from the rate
penalty. Both stay inside the controller,
`C(s) = 1 / (1 + k_d / (tau s + 1) - a D_T(s))`, and the MPC loop is
`[k_psi, k_y] (sI - A)^-1 B D(s) C(s)`.

## Results

All numbers below are copied from `results/summary.md` and
`results/accuracy_qualification.md`, generated by `scripts/make_report.py` from
the JSON/CSV files in `results/`. Simulation only: 25 Monte Carlo seeds per
scenario, first 10 s excluded.

### Localization (`results/localization.json`)

| Scenario | Estimator | pos RMSE mean (m) | yaw RMSE (deg) | speed RMSE (m/s) | RMSE in outage (m) | NEES mean | NEES in 95 % bounds | GNSS NIS mean |
|---|---|---|---|---|---|---|---|---|
| haul_nominal | ekf | 0.253 | 0.290 | 0.023 | n/a | 8.36 | 0.478 | 1.26 |
| haul_nominal | ukf | 0.253 | 0.290 | 0.023 | n/a | 8.37 | 0.478 | 1.26 |
| haul_nominal | dr | 85.625 | 30.362 | 0.174 | n/a | n/a | n/a | n/a |
| haul_outage | ekf | 0.460 | 0.318 | 0.023 | 0.929 | 7.72 | 0.453 | 1.26 |
| haul_outage | ukf | 0.460 | 0.318 | 0.023 | 0.928 | 7.73 | 0.445 | 1.26 |
| haul_outage | dr | 85.625 | 30.362 | 0.174 | 86.660 | n/a | n/a | n/a |

The dead-reckoning rows (dr) never use GNSS, so they include the drift built up since t = 0, not only the drift inside the outage.

EKF outlier rejection (haul_nominal): 1557/1557 multipath epochs rejected (1.000), with simulated jumps of 4 to 15 m; clean fixes rejected: 0.0008; forced accepts: 0.

Accuracy qualification (`results/accuracy_qualification.md`):

| Estimator | Condition | CEP50 (m) | CEP95 (m) | lateral p95 (m) | lateral p99 (m) | RMSE (m) |
|---|---|---|---|---|---|---|
| EKF | no outage (haul_nominal) | 0.213 | 0.438 | 0.379 | 0.497 | 0.253 |
| EKF | inside outage windows | 0.630 | 1.768 | 1.573 | 2.273 | 0.929 |
| UKF | no outage (haul_nominal) | 0.213 | 0.438 | 0.379 | 0.497 | 0.253 |
| UKF | inside outage windows | 0.630 | 1.766 | 1.573 | 2.273 | 0.928 |
| Dead reckoning (IMU + odometry), uncalibrated, running from t = 0 | inside outage windows | 49.982 | 173.395 | 127.640 | 226.766 | 86.660 |

robot_localization `ekf_node` on the same logs, seed 0 only
(`results/robot_localization_compare.json`):

| Log | Estimator | CEP50 (m) | CEP95 (m) | lateral p99 (m) | RMSE (m) | RMSE in outage (m) |
|---|---|---|---|---|---|---|
| haul_nominal_s0 | robot_localization | 0.340 | 0.577 | 0.447 | 0.366 | n/a |
| haul_nominal_s0 | ekf | 0.188 | 0.402 | 0.381 | 0.224 | n/a |
| haul_outage_s0 | robot_localization | 0.468 | 10.062 | 13.260 | 4.119 | 3.772 |
| haul_outage_s0 | ekf | 0.201 | 0.812 | 0.993 | 0.344 | 0.645 |

![Monte Carlo NEES](results/plots/nees.png)

### System identification (`results/sysid.json`)

| Model | fit train (%) | fit held-out (%) |
|---|---|---|
| steer -> yaw rate, dynamic bicycle (Cf, Cr, tau) | 93.9 | 94.7 |
| steer -> yaw rate, kinematic bicycle + lag | 86.5 | 84.9 |
| steer -> yaw rate, ARX(2,2) 20 Hz | 93.5 | 86.0 |
| throttle -> speed, FOPDT | 90.5 | 92.6 |

Cf = 1.672e+06 N/rad (sim 1.8e+06, error 7.1 %), Cr = 1.921e+06 N/rad (sim 2e+06, error 3.9 %), tau_steer = 0.221 s (sim 0.25).
FOPDT: K = 34.01 m/s per unit throttle, tau = 23.47 s, dead time = 0.75 s (simulator linearized at v0: K = 34.55, tau = 23.03).
Frequency response: magnitude RMS error 0.34 dB, phase RMS error 1.42 deg over 38 frequencies with coherence >= 0.9.

![Steer to yaw-rate frequency response](results/plots/steer_yaw_bode.png)

### Control (`results/control.json`, `results/control_runs.csv`)

xte = cross-track error of the true rear axle. EKF rows: worst of seeds 0-4
on haul_* (heading: mean of the seeds), seed 0 elsewhere. Selected rows; the full table is in
`results/summary.md`.

| Controller | Feedback | Scenario | xte RMS (m) | xte max (m) | heading RMS (deg) | speed RMS (m/s) | xte max in outage (m) |
|---|---|---|---|---|---|---|---|
| stanley | ekf | haul_nominal | 0.224 | 1.084 | 0.75 | 0.206 | n/a |
| stanley | ekf | haul_outage | 0.468 | 1.550 | 0.82 | 0.205 | 1.533 |
| stanley | truth | haul_outage | 0.083 | 0.289 | 0.65 | 0.207 | 0.281 |
| pure_pursuit | ekf | haul_nominal | 0.310 | 1.420 | 0.99 | 0.208 | n/a |
| pure_pursuit | ekf | haul_outage | 0.531 | 1.552 | 1.06 | 0.206 | 1.528 |
| pure_pursuit | truth | haul_outage | 0.172 | 0.716 | 0.80 | 0.204 | 0.643 |
| mpc | ekf | haul_nominal | 0.228 | 0.956 | 0.90 | 0.206 | n/a |
| mpc | ekf | haul_outage | 0.479 | 1.533 | 1.02 | 0.203 | 1.516 |
| mpc | truth | haul_outage | 0.066 | 0.367 | 0.68 | 0.207 | 0.272 |
| stanley | ekf | figure8 | 0.369 | 0.726 | 1.33 | 0.057 | n/a |
| mpc | ekf | figure8 | 0.238 | 0.563 | 1.38 | 0.057 | n/a |
| mpc | ekf | lane_change | 0.256 | 0.772 | 1.49 | 0.039 | n/a |

MPC solve time (OSQP, haul_nominal): mean 1.11 ms, p99 2.67 ms.

### Stability margins (`results/margins.json`)

Linearized lateral loop at 10 m/s on the identified model, 50 ms delay (Pade 2).

| Controller | GM (dB) | PM (deg) | GM true plant (dB) | PM true plant (deg) |
|---|---|---|---|---|
| stanley | 7.9 | 26.8 | 7.5 | 24.9 |
| pure_pursuit | 13.7 | 29.9 | 13.3 | 28.6 |
| mpc | 7.0 | 16.8 | 6.5 | 14.9 |

Stanley gain sweep (analysis only): k=0.2: GM 10.6 dB / PM 43.1 deg, k=0.4: GM 9.6 dB / PM 36.7 deg, k=0.6: GM 8.7 dB / PM 31.4 deg, k=0.8: GM 7.9 dB / PM 26.8 deg, k=1.0: GM 7.1 dB / PM 22.9 deg, k=1.5: GM 5.2 dB / PM 15.2 deg

### C++ port and runtime (`results/cpp_vs_python.json`, `results/runtime.json`)

Max |C++ - Python| over all states and samples: 2.84e-14.
Mean time per 100 Hz step: C++ EKF 0.258 us, Python EKF 23.2 us, Python UKF
56.5 us (WSL2 on a Ryzen 5 8645HS laptop with other simulation jobs running,
so timings are indicative only).

### Tests (`results/test_counts.json`)

| Suite | Tests | Passed | Failed |
|---|---|---|---|
| pytest unit | 40 | 40 | 0 |
| pytest sim | 23 | 17 | 6 |
| pytest replay | 7 | 7 | 0 |
| GoogleTest (C++) | 7 | 7 | 0 |

The 6 failing pytest cases are the requirement checks of the 6 failing
requirements below. Each test fails because a measured metric is outside its
limit, not because of an error in the test code.

## Traceability matrix (`results/vnv/traceability_matrix.md`)

25 requirements, all evaluated: **19 PASS, 6 FAIL, 0 NOT TESTED**.

| Category | Requirements | PASS | FAIL |
|---|---|---|---|
| localization | 8 | 7 | 1 |
| consistency | 3 | 0 | 3 |
| implementation | 3 | 3 | 0 |
| system_identification | 4 | 4 | 0 |
| control | 7 | 5 | 2 |

Failing requirements and their problem reports (`requirements/problem_reports.yaml`):

| Req | Metric = measured (limit) | Report | Root cause (short) |
|---|---|---|---|
| LOC-010 | ekf.gnss_nis_mean = 1.261 (1.5..2.5) | PR-001 | Filter R (0.50 m) is inflated over the simulated GNSS error (0.40 m white + 0.15 m Gauss-Markov); the slowly varying part is followed by the state and the 99 % gate cuts the tail, so innovations look small. |
| LOC-008, LOC-009 | nees_in_bounds = 0.478 EKF and UKF (>= 0.9) | PR-002 | The correlated GNSS error (tau 30 s) is treated as white, so P shrinks as if it averaged out. The filter is over-confident in position (position NEES mean 3.76 vs 2). With the Gauss-Markov error removed from the logs, position NEES drops to 0.99 but the 7-state NEES is still in the band only 0.344 of the time (speed/scale under-confident, accelerometer bias over-confident; `results/consistency/gnss_noise_model_check.json`). |
| LOC-005 | ekf.lat_p99_outage = 2.273 m (<= 1.5 m) | PR-003 | During the 30 s outage, the heading error at outage start (yaw RMSE 0.32 deg) integrates into lateral drift at haul speed. Heading has no direct measurement. |
| CTL-007 | xte max in outage = 1.533 m (<= 1.5 m) | PR-003 | Same estimator drift. With truth feedback, xte in outage is 0.27-0.64 m, so the control loop itself is not the cause. |
| CTL-006 | Stanley PM = 26.8 deg (>= 45 deg) | PR-004 | The Stanley heading term has fixed unity gain. The crossover at 2.03 rad/s, near the steering-actuator pole, plus the 50 ms delay, removes the phase. Even k = 0.2 only reaches 43.1 deg. |

The limits were frozen at commit 058ef5f. They remain as committed, and the
failures stay visible in the matrix next to their problem reports.

## How to run

Requirements: Ubuntu 24.04, Python 3.12, CMake, g++, Eigen 3, GoogleTest.
ROS 2 Jazzy with `robot_localization` is needed only for the optional
comparison.

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
scripts/ci_local.sh                     # full pipeline, ~8 min (25 seeds + robot_localization)
SEEDS=5 SKIP_RL=1 scripts/ci_local.sh   # quick run, no ROS
```

Individual steps:

```bash
cmake -S cpp -B build/cpp -DCMAKE_BUILD_TYPE=Release && cmake --build build/cpp -j2
./build/cpp/test_ekf
.venv/bin/python scripts/run_sysid.py
.venv/bin/python scripts/run_localization.py --seeds 25 --jobs 4
.venv/bin/python scripts/run_control.py --jobs 4
.venv/bin/python scripts/run_cpp_compare.py
.venv/bin/python -m vse.replay data/logs/haul_outage_s0.npz --estimator ekf ukf dr
.venv/bin/python -m pytest -q --vnv-report results/vnv/pytest.json
.venv/bin/python -m vnv matrix --pytest results/vnv/pytest.json --gtest results/tests/gtest.xml --out results/vnv
.venv/bin/python scripts/make_report.py
```

`ros_compare/run_rl.sh LOG.npz RATE` writes a rosbag2 from a log, runs
`ekf_node` and records its odometry (it uses `ROS_DOMAIN_ID=78`).
`.github/workflows/ci.yml` defines the same pipeline (5 seeds, no ROS) on
`ubuntu-24.04` and runs on GitHub Actions on every push and pull request.

## Limitations

- Everything is simulated: vehicle, tires, sensors and noise are models
  written for this project, and the estimators are tested against the same
  family of models. The numbers say nothing about performance outside
  simulation.
- Linear tire model with a friction cap; flat 2-D world; no pitch/roll, no
  terrain, no load transfer.
- GNSS errors are modelled in a local ENU frame (no satellite geometry, no
  RTK states). The filter does not model the correlated error, which is the
  cause of PR-001/PR-002.
- No heading sensor; this limits accuracy during outages (PR-003).
- System identification uses designed excitation (chirp, PRBS, steps) on the
  simulator with known mass and geometry. Only Cf, Cr, tau and the FOPDT
  parameters are estimated.
- Margins come from a linearization on a straight path at 10 m/s. Closed-loop
  results cover four scenarios and at most 5 seeds per haul scenario.
- The robot_localization comparison uses one seed per scenario and one
  configuration (`ros_compare/ekf_template.yaml`), so it is a baseline, not
  a tuned comparison.
- Runtime numbers come from a shared laptop under WSL2 and are indicative only.

## Docs

- [Design notes](docs/DESIGN_NOTES.md): pipeline, key equations, design choices and where each result comes from.
