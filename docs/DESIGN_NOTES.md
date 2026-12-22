# Design notes

These notes summarise the pipeline, the formulas the code implements (with the function that implements each),
the main design choices and where each headline number comes from. Full result tables, the failing requirements
and their problem reports are in the [README](../README.md) and [`results/summary.md`](../results/summary.md).

## What it does

A simulated Ackermann vehicle (a 60 t haul-truck-like dynamic bicycle model) with GNSS, IMU and wheel-speed sensor
models feeds three pieces of work: state estimation (7-state EKF and UKF, a dead-reckoning baseline, a C++17/Eigen
EKF port, and a comparison with `robot_localization`), system identification of the steering and speed dynamics,
and path-tracking control (Stanley, Pure Pursuit, linear MPC, PI speed control) with stability-margin analysis.
25 requirements with numeric limits were committed before the estimator code and are traced to unit, simulation and
log-replay tests. Everything is simulation or deterministic replay of simulated logs; there is no recorded vehicle
data.

## How it works

```mermaid
flowchart LR
    VEH[vse/vehicle.py<br/>dynamic bicycle + actuators] --> SIM[vse/sim.py<br/>closed/open-loop sim]
    SEN[vse/sensors.py<br/>GNSS, IMU, wheel speed] --> SIM
    PTH[vse/paths.py<br/>figure8, lane change, haul loop] --> SIM
    SIM --> LOG[.npz logs<br/>data/logs/]
    LOG --> EST[vse/estimators/<br/>EKF, UKF, dead reckoning]
    LOG --> REP[vse/replay.py]
    LOG --> CPP[cpp/ ekf_replay<br/>C++17/Eigen EKF]
    LOG --> RL[ros_compare/<br/>rosbag2 + ekf_node]
    SIM --> SID[vse/sysid.py]
    SID --> CTL[vse/control/<br/>lateral, longitudinal, margins]
    EST --> CTL
    EST --> RUN[scripts/run_*.py]
    SID --> RUN
    CTL --> RUN
    CPP --> RUN
    RL --> RUN
    RUN --> RES[results/*.json, *.csv]
    RES --> PYT[pytest + vnv plugin<br/>limits from requirements/]
    PYT --> MAT[python -m vnv matrix<br/>results/vnv/]
    RES --> REPORT[scripts/make_report.py<br/>summary.md, qualification report, plots]
```

Stages:

1. **Truth model and sensors.** [`vse/vehicle.py`](../vse/vehicle.py) integrates the dynamic bicycle
   (`dynamic_derivatives`, `tire_forces`) with steering lag and rate/angle limits and a lagged, delayed drive force.
   [`vse/sensors.py`](../vse/sensors.py) (`SensorSuite`) produces seeded GNSS (white + Gauss-Markov + multipath +
   outages), IMU with bias random walk, and wheel speed with scale error. [`vse/sim.py`](../vse/sim.py) runs the
   scenarios from [`vse/paths.py`](../vse/paths.py) and writes logs through [`vse/logio.py`](../vse/logio.py).
2. **Estimation.** [`vse/estimators/model.py`](../vse/estimators/model.py) holds the shared process and measurement
   models; [`ekf.py`](../vse/estimators/ekf.py), [`ukf.py`](../vse/estimators/ukf.py) and
   [`dead_reckoning.py`](../vse/estimators/dead_reckoning.py) implement the filters.
   [`vse/replay.py`](../vse/replay.py) re-runs them offline on any log.
3. **C++ port and ROS baseline.** [`cpp/src/ekf.cpp`](../cpp/src/ekf.cpp) mirrors the Python EKF;
   [`cpp/tools/ekf_replay.cpp`](../cpp/tools/ekf_replay.cpp) replays CSV exports from
   [`scripts/export_replay_csv.py`](../scripts/export_replay_csv.py). [`ros_compare/run_rl.sh`](../ros_compare/run_rl.sh)
   writes a rosbag2, runs `ekf_node` and records its odometry for [`ros_compare/compare.py`](../ros_compare/compare.py).
4. **Identification and control.** [`vse/sysid.py`](../vse/sysid.py) fits the bicycle, kinematic, ARX and FOPDT
   models and the Welch FRF; [`vse/control/lateral.py`](../vse/control/lateral.py),
   [`longitudinal.py`](../vse/control/longitudinal.py) and [`margins.py`](../vse/control/margins.py) build the
   controllers and their loop analysis.
5. **Experiments.** [`scripts/run_sysid.py`](../scripts/run_sysid.py),
   [`run_localization.py`](../scripts/run_localization.py), [`run_control.py`](../scripts/run_control.py) and
   [`run_cpp_compare.py`](../scripts/run_cpp_compare.py) write `results/`; [`scripts/ci_local.sh`](../scripts/ci_local.sh)
   runs the whole chain.
6. **V&V.** [`vnv/requirements.py`](../vnv/requirements.py) loads
   [`requirements/vehicle_se.yaml`](../requirements/vehicle_se.yaml); the pytest plugin
   [`vnv/pytest_plugin.py`](../vnv/pytest_plugin.py) records evidence per requirement id; [`vnv/matrix.py`](../vnv/matrix.py)
   builds the traceability matrix; [`scripts/make_report.py`](../scripts/make_report.py) writes the summary and the
   accuracy-qualification report.

## Key equations

**Process model** (`f` and `F_jacobian` in [`vse/estimators/model.py`](../vse/estimators/model.py)), state
$x = [p_x, p_y, \psi, v, b_g, b_a, s]$ at the rear axle, driven by IMU yaw rate $\omega_z$ and longitudinal
acceleration $a_x$:

$$p_x^+ = p_x + v\cos\psi\,\Delta t,\quad p_y^+ = p_y + v\sin\psi\,\Delta t,\quad \psi^+ = \psi + (\omega_z - b_g)\Delta t,\quad v^+ = v + (a_x - b_a)\Delta t$$

$b_g$, $b_a$ (gyro and accelerometer bias) and $s$ (wheel-speed scale) are random walks through $Q$. Measurements:
GNSS $z = [p_x, p_y] + n$ with $R = \sigma^2 I$ ($\sigma$ = 0.5 m in the filter); wheel speed $z = s\,v + n$ (`h_odo`).

**EKF update with Joseph form** (`EKF.predict`, `EKF._update` in [`ekf.py`](../vse/estimators/ekf.py)):

$$P^- = F P F^T + Q,\quad S = H P^- H^T + R,\quad K = P^- H^T S^{-1},\quad P^+ = (I - KH)P^-(I - KH)^T + K R K^T$$

**UKF weights** (`UKF.__init__`, `_sigma` in [`ukf.py`](../vse/estimators/ukf.py)): $\lambda = \alpha^2(n+\kappa) - n$
with $\alpha = 1$, $\beta = 2$, $\kappa = 0$, $n = 7$, giving $2n+1 = 15$ sigma points from the Cholesky factor of
$(n+\lambda)P$; yaw residuals are wrapped (`_resid`).

**NIS gate** (`EKF.update_gnss`): $\text{NIS} = y^T S^{-1} y$; a GNSS fix is rejected when NIS > 9.21
($\chi^2_2(0.99)$), and after 10 consecutive rejections the next fix is accepted anyway.

**NEES consistency** (`nees`, `chi2_bounds` in [`vse/metrics.py`](../vse/metrics.py)):

$$\text{NEES} = e^T P^{-1} e,\qquad \overline{\text{NEES}}_N \in \left[\tfrac{1}{N}\chi^2_{Nn}(0.025),\ \tfrac{1}{N}\chi^2_{Nn}(0.975)\right]$$

averaged over $N$ Monte Carlo runs with $n$ state dimensions.

**Identification fit** (`nrmse_fit` in [`vse/sysid.py`](../vse/sysid.py)):
$\text{fit} = 100\left(1 - \lVert y - \hat y\rVert / \lVert y - \bar y\rVert\right)$ %; the FRF (`freq_response`) is
$H = P_{xy}/P_{xx}$, used where coherence ≥ 0.9.

**FOPDT speed model and IMC PI gains** (`sim_fopdt`, `fit_fopdt` in `sysid.py`; `SpeedPID` in
[`longitudinal.py`](../vse/control/longitudinal.py)):

$$\tau \dot v = -(v - v_0) + K\big(u(t-\theta) - u_0\big),\qquad K_p = \frac{\tau}{K(\tau_c + \theta)},\quad K_i = \frac{K_p}{\tau}$$

with feed-forward $u_{ff} = u_0 + (v_{ref} - v_0)/K + (\tau/K)\,a_{ref}$ (`SpeedPID.feedforward`).

**Lateral controllers** ([`lateral.py`](../vse/control/lateral.py)): Stanley
$\delta = -e_\psi - \arctan\!\big(k e_f/(v + k_{soft})\big) + K_{us} v^2 \kappa$; Pure Pursuit
$\delta = \arctan(2L\sin\alpha / l_d)$ with $l_d = \text{clip}(k_{ld} v, l_{min}, l_{max})$; `LinearMPC` minimises
$\sum q_y e_y^2 + q_\psi e_\psi^2 + r u^2 + r_d \Delta u^2$ under steering angle and rate limits with OSQP.

## Design choices

- **Requirements and limits committed before the estimator code** (commit 058ef5f), with failures kept
  visible and explained in problem reports, rather than tuning limits until tests pass.
- **Joseph-form covariance update rather than $(I - KH)P$**, so $P$ stays symmetric positive semi-definite under
  rounding and with the gating logic.
- **Both EKF and UKF on the same model** to check whether linearisation error matters here; on these logs they agree
  (0.253 m position RMSE each on haul_nominal), so the cheaper EKF is the one ported to C++.
- **Chi-square NIS gate with a forced accept after 10 rejections**, rather than a pure gate, so the filter cannot
  lock itself out after an outage while still rejecting all 1557 multipath epochs on haul_nominal.
- **Output-error least squares for the bicycle model rather than ARX alone**, because the physical parameters
  (Cf, Cr, steering lag) are directly usable by the controllers and the held-out fit is higher (94.7 % vs 86.0 %).
- **Chirp for training, PRBS held out**, so identification fit is reported on data the fit did not see.
- **Margins computed with the MPC's internal dynamics** (its actuator model and rate-penalty term) rather than
  treating the MPC first move as a static gain (`controller_dynamics` in [`margins.py`](../vse/control/margins.py)).
- **C++ port checked sample-by-sample against Python** on whole logs (max difference 2.84e-14), instead of only on
  unit fixtures, so the port is a drop-in for the Python reference.

## Limits and assumptions

- **Simulation only.** The vehicle, tires, sensors and noise are models written for this project, and the estimators
  are tested against the same family of models; the numbers say nothing about performance outside simulation.
- **Model scope.** Linear tires with a friction cap; flat 2-D world; no pitch/roll, terrain or load transfer; GNSS
  errors in a local ENU frame with no satellite geometry or RTK states.
- **Known filter mismatch.** The correlated (Gauss-Markov) GNSS error is treated as white, which explains the low
  NIS (PR-001) and NEES out of bounds (PR-002). No heading sensor, so lateral drift in outages exceeds its limit
  (PR-003). Stanley's phase margin is below its 45 deg limit (PR-004).
- **Sample sizes.** 25 Monte Carlo seeds per localization scenario (first 10 s excluded); control results use at
  most 5 seeds per haul scenario; the `robot_localization` comparison uses one seed and one untuned configuration.
- **Linearisation.** Margins come from one operating point: a straight path at 10 m/s with a 50 ms delay (Padé 2).
- **Timing.** Runtime figures come from a shared WSL2 laptop with other jobs running and are indicative only.

## Where the numbers come from

| Result | Producing script | Output file |
|---|---|---|
| EKF/UKF position RMSE 0.253 m (haul_nominal), 0.929 / 0.928 m inside outages; dead reckoning 86.660 m | [`scripts/run_localization.py`](../scripts/run_localization.py) | [`results/localization.json`](../results/localization.json), [`localization_runs.csv`](../results/localization_runs.csv) |
| CEP50 0.213 m, CEP95 0.438 m, lateral p99 in outage 2.273 m | [`scripts/make_report.py`](../scripts/make_report.py) | [`results/accuracy_qualification.md`](../results/accuracy_qualification.md) |
| NEES in bounds 0.478; GNSS noise-model check | `run_localization.py`, [`scripts/check_gnss_noise_model.py`](../scripts/check_gnss_noise_model.py) | [`results/consistency/`](../results/consistency/) |
| `robot_localization` vs EKF, seed 0 (RMSE 0.366 vs 0.224 m nominal) | [`ros_compare/compare.py`](../ros_compare/compare.py) | [`results/robot_localization_compare.json`](../results/robot_localization_compare.json) |
| Bicycle fit 93.9 / 94.7 %, Cf 1.672e+06 N/rad, Cr 1.921e+06 N/rad, tau 0.221 s; FRF 0.34 dB / 1.42 deg RMS | [`scripts/run_sysid.py`](../scripts/run_sysid.py) | [`results/sysid.json`](../results/sysid.json), [`sysid_freq_response.csv`](../results/sysid_freq_response.csv) |
| Cross-track error per controller; MPC solve mean 1.11 ms, p99 2.67 ms | [`scripts/run_control.py`](../scripts/run_control.py) | [`results/control.json`](../results/control.json), [`control_runs.csv`](../results/control_runs.csv) |
| Margins: Stanley 7.9 dB / 26.8 deg, Pure Pursuit 13.7 dB / 29.9 deg, MPC 7.0 dB / 16.8 deg | `run_control.py` via [`margins.py`](../vse/control/margins.py) | [`results/margins.json`](../results/margins.json) |
| C++ vs Python max difference 2.84e-14; step time C++ 0.258 us, Python EKF 23.2 us, UKF 56.5 us | [`scripts/run_cpp_compare.py`](../scripts/run_cpp_compare.py) | [`results/cpp_vs_python.json`](../results/cpp_vs_python.json), [`runtime.json`](../results/runtime.json) |
| 25 requirements: 19 PASS, 6 FAIL, 0 not tested | `pytest` + [`vnv/matrix.py`](../vnv/matrix.py) | [`results/vnv/matrix_summary.json`](../results/vnv/matrix_summary.json), [`traceability_matrix.md`](../results/vnv/traceability_matrix.md) |
| Test counts (unit 40/40, sim 17/23, replay 7/7, GoogleTest 7/7) | [`scripts/ci_local.sh`](../scripts/ci_local.sh) | [`results/test_counts.json`](../results/test_counts.json) |
