# Results summary

All numbers come from the files named in each section (simulation only).

## Localization (results/localization.json)

25 seeds per scenario; first 10 s excluded.

| Scenario | Estimator | pos RMSE mean (m) | yaw RMSE (deg) | speed RMSE (m/s) | RMSE in outage (m) | NEES mean | NEES in 95 % bounds | GNSS NIS mean |
|---|---|---|---|---|---|---|---|---|
| haul_nominal | ekf | 0.253 | 0.290 | 0.023 | n/a | 8.36 | 0.478 | 1.26 |
| haul_nominal | ukf | 0.253 | 0.290 | 0.023 | n/a | 8.37 | 0.478 | 1.26 |
| haul_nominal | dr | 85.625 | 30.362 | 0.174 | n/a | n/a | n/a | n/a |
| haul_outage | ekf | 0.460 | 0.318 | 0.023 | 0.929 | 7.72 | 0.453 | 1.26 |
| haul_outage | ukf | 0.460 | 0.318 | 0.023 | 0.928 | 7.73 | 0.445 | 1.26 |
| haul_outage | dr | 85.625 | 30.362 | 0.174 | 86.660 | n/a | n/a | n/a |

EKF outlier rejection (haul_nominal): 1557/1557 multipath epochs rejected (1.000); clean fixes rejected: 0.0008; forced accepts: 0.

## System identification (results/sysid.json)

| Model | fit train (%) | fit held-out (%) |
|---|---|---|
| steer -> yaw rate, dynamic bicycle (Cf, Cr, tau) | 93.9 | 94.7 |
| steer -> yaw rate, kinematic bicycle + lag | 86.5 | 84.9 |
| steer -> yaw rate, ARX(2,2) 20 Hz | 93.5 | 86.0 |
| throttle -> speed, FOPDT | 90.5 | 92.6 |

Cf = 1.672e+06 N/rad (sim 1.8e+06, error 7.1 %), Cr = 1.921e+06 N/rad (sim 2e+06, error 3.9 %), tau_steer = 0.221 s (sim 0.25).
FOPDT: K = 34.01 m/s per unit throttle, tau = 23.47 s, dead time = 0.75 s (simulator linearized at v0: K = 34.55, tau = 23.03).
Frequency response: magnitude RMS error 0.34 dB, phase RMS error 1.42 deg over 38 frequencies with coherence >= 0.9.

## Control (results/control.json, results/control_runs.csv)

xte = cross-track error of the true rear axle; EKF rows: worst of seeds 0-4 on haul_*, seed 0 elsewhere.

| Controller | Feedback | Scenario | xte RMS (m) | xte max (m) | heading RMS (deg) | speed RMS (m/s) | xte max in outage (m) |
|---|---|---|---|---|---|---|---|
| stanley | ekf | figure8 | 0.369 | 0.726 | 1.33 | 0.057 | n/a |
| stanley | ekf | lane_change | 0.221 | 0.636 | 0.99 | 0.053 | n/a |
| stanley | ekf | haul_nominal | 0.224 | 1.084 | 0.75 | 0.206 | n/a |
| stanley | ekf | haul_outage | 0.468 | 1.550 | 0.82 | 0.205 | 1.533 |
| stanley | truth | figure8 | 0.030 | 0.120 | 1.04 | 0.058 | n/a |
| stanley | truth | lane_change | 0.086 | 0.229 | 0.58 | 0.023 | n/a |
| stanley | truth | haul_nominal | 0.083 | 0.289 | 0.65 | 0.207 | n/a |
| stanley | truth | haul_outage | 0.083 | 0.289 | 0.65 | 0.207 | 0.281 |
| pure_pursuit | ekf | figure8 | 0.307 | 0.722 | 1.39 | 0.057 | n/a |
| pure_pursuit | ekf | lane_change | 0.316 | 0.711 | 1.29 | 0.062 | n/a |
| pure_pursuit | ekf | haul_nominal | 0.310 | 1.420 | 0.99 | 0.208 | n/a |
| pure_pursuit | ekf | haul_outage | 0.531 | 1.552 | 1.06 | 0.206 | 1.528 |
| pure_pursuit | truth | figure8 | 0.313 | 0.477 | 1.11 | 0.058 | n/a |
| pure_pursuit | truth | lane_change | 0.211 | 0.503 | 0.92 | 0.022 | n/a |
| pure_pursuit | truth | haul_nominal | 0.172 | 0.716 | 0.80 | 0.204 | n/a |
| pure_pursuit | truth | haul_outage | 0.172 | 0.716 | 0.80 | 0.204 | 0.643 |
| mpc | ekf | figure8 | 0.238 | 0.563 | 1.38 | 0.057 | n/a |
| mpc | ekf | lane_change | 0.256 | 0.772 | 1.49 | 0.039 | n/a |
| mpc | ekf | haul_nominal | 0.228 | 0.956 | 0.90 | 0.206 | n/a |
| mpc | ekf | haul_outage | 0.479 | 1.533 | 1.02 | 0.203 | 1.516 |
| mpc | truth | figure8 | 0.107 | 0.209 | 1.05 | 0.058 | n/a |
| mpc | truth | lane_change | 0.096 | 0.266 | 0.79 | 0.023 | n/a |
| mpc | truth | haul_nominal | 0.066 | 0.367 | 0.68 | 0.207 | n/a |
| mpc | truth | haul_outage | 0.066 | 0.367 | 0.68 | 0.207 | 0.272 |

MPC solve time (OSQP, haul_nominal): mean 1.48 ms, p99 7.68 ms.

## Stability margins (results/margins.json)

Linearized lateral loop at 10 m/s on the identified model, 50 ms delay (Pade 2).

| Controller | GM (dB) | PM (deg) | GM true plant (dB) | PM true plant (deg) |
|---|---|---|---|---|
| stanley | 7.9 | 26.8 | 7.5 | 24.9 |
| pure_pursuit | 13.7 | 29.9 | 13.3 | 28.6 |
| mpc | 28.7 | 25.0 | 29.8 | 23.5 |

Stanley gain sweep (analysis only): k=0.2: GM 10.6 dB / PM 43.1 deg, k=0.4: GM 9.6 dB / PM 36.7 deg, k=0.6: GM 8.7 dB / PM 31.4 deg, k=0.8: GM 7.9 dB / PM 26.8 deg, k=1.0: GM 7.1 dB / PM 22.9 deg, k=1.5: GM 5.2 dB / PM 15.2 deg

## C++ port and runtime (results/cpp_vs_python.json, results/runtime.json)

Max |C++ - Python| over all states and samples: 2.84e-14.
Mean time per 100 Hz step: C++ EKF 0.258 us, Python EKF 23.2 us, Python UKF 56.5 us (AMD Ryzen 5 8645HS w/ Radeon 760M Graphics; WSL2 on a laptop (Ryzen 5 8645HS); other simulation jobs were running on the same machine, so timings are indicative only).

## robot_localization (results/robot_localization_compare.json)

See results/accuracy_qualification.md (seed 0 only).

## Tests (results/test_counts.json)

```
{
 "pytest": {
  "tests": 68,
  "failures": 6,
  "errors": 0,
  "skipped": 0,
  "passed": 62
 },
 "gtest": {
  "tests": 7,
  "failures": 0,
  "errors": 0,
  "skipped": 0,
  "passed": 7
 },
 "pytest_by_level": {
  "replay": {
   "passed": 7,
   "failed": 0,
   "skipped": 0
  },
  "sim": {
   "passed": 17,
   "failed": 6,
   "skipped": 0
  },
  "unit": {
   "passed": 38,
   "failed": 0,
   "skipped": 0
  }
 }
}
```

## Requirements (results/vnv/traceability_matrix.md)

25 requirements: 19 PASS, 6 FAIL, 0 NOT TESTED.

## Machine

Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.39 / Python 3.12.3; WSL2 on a Ryzen 5 8645HS laptop with other simulation jobs running at the same time.

