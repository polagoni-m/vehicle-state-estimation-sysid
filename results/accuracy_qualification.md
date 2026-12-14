# Accuracy qualification (simulation)

Simulated vehicle and sensors only. Horizontal error = rear-axle position error; 25 Monte Carlo seeds per scenario, first 10 s excluded. Outage = samples inside the two GNSS outage windows of haul_outage.

| Estimator | Condition | CEP50 (m) | CEP95 (m) | lateral p95 (m) | lateral p99 (m) | RMSE (m) |
|---|---|---|---|---|---|---|
| EKF | no outage (haul_nominal) | 0.213 | 0.438 | 0.379 | 0.497 | 0.253 |
| EKF | inside outage windows | 0.630 | 1.768 | 1.573 | 2.273 | 0.929 |
| EKF | haul_outage, whole run | 0.232 | 1.050 | 0.856 | 1.580 | 0.460 |
| UKF | no outage (haul_nominal) | 0.213 | 0.438 | 0.379 | 0.497 | 0.253 |
| UKF | inside outage windows | 0.630 | 1.766 | 1.573 | 2.273 | 0.928 |
| UKF | haul_outage, whole run | 0.232 | 1.049 | 0.856 | 1.580 | 0.460 |
| Dead reckoning (IMU + odometry) | no outage (haul_nominal) | 52.812 | 217.751 | 152.477 | 268.902 | 85.625 |
| Dead reckoning (IMU + odometry) | inside outage windows | 49.982 | 173.395 | 127.640 | 226.766 | 86.660 |
| Dead reckoning (IMU + odometry) | haul_outage, whole run | 52.812 | 217.751 | 152.477 | 268.902 | 85.625 |

## robot_localization comparison (seed 0 only)

| Log | Estimator | CEP50 (m) | CEP95 (m) | lateral p99 (m) | RMSE (m) | RMSE in outage (m) |
|---|---|---|---|---|---|---|
| haul_nominal_s0 | robot_localization | 0.340 | 0.577 | 0.447 | 0.366 | n/a |
| haul_nominal_s0 | ekf | 0.188 | 0.402 | 0.381 | 0.224 | n/a |
| haul_nominal_s0 | ukf | 0.188 | 0.402 | 0.381 | 0.224 | n/a |
| haul_nominal_s0 | dr | 33.597 | 62.754 | 48.924 | 36.660 | n/a |
| haul_outage_s0 | robot_localization | 0.468 | 10.062 | 13.260 | 4.119 | 3.772 |
| haul_outage_s0 | ekf | 0.201 | 0.812 | 0.993 | 0.344 | 0.645 |
| haul_outage_s0 | ukf | 0.201 | 0.812 | 0.993 | 0.344 | 0.645 |
| haul_outage_s0 | dr | 33.597 | 62.754 | 48.924 | 36.661 | 29.798 |
