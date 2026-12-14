// C++/Eigen port of vse/estimators/ekf.py (same state, models, gating, Joseph update).
//
// State x = [px, py, psi, v, bg, ba, s]  (rear axle, local ENU)
#pragma once

#include <Eigen/Dense>

namespace vse {

constexpr int kN = 7;
enum Idx { PX = 0, PY, YAW, V, BG, BA, S };
using Vec = Eigen::Matrix<double, kN, 1>;
using Mat = Eigen::Matrix<double, kN, kN>;

double wrap(double a);

struct FilterParams {
  double gnss_sigma = 0.5;
  double odo_sigma = 0.06;
  double gyro_sigma = 0.002;
  double accel_sigma = 0.05;
  double q_pos = 0.01;
  double q_yaw = 1.0e-6;
  double q_v = 0.02;
  double bg_rw = 2.0e-5;
  double ba_rw = 2.0e-4;
  double s_rw = 1.0e-5;
  double gate = 9.210340371976182;  // chi2(0.99, 2 dof)
  int max_consecutive_rejects = 10;

  Mat Q(double dt) const;
};

struct GnssResult {
  double nis;
  bool accepted;
  bool forced;
};

// Process model and its Jacobian (exposed for unit tests).
Vec processModel(const Vec& x, double wz, double ax, double dt);
Mat processJacobian(const Vec& x, double dt);

class Ekf {
 public:
  Ekf(const Vec& x0, const Mat& P0, const FilterParams& p = FilterParams());

  void predict(double wz, double ax, double dt);
  double updateOdo(double z);                 // returns NIS
  GnssResult updateGnss(double zx, double zy);

  const Vec& x() const { return x_; }
  const Mat& P() const { return P_; }

 private:
  template <int M>
  void update(const Eigen::Matrix<double, M, 1>& y, const Eigen::Matrix<double, M, kN>& H,
              const Eigen::Matrix<double, M, M>& R);

  FilterParams p_;
  Vec x_;
  Mat P_;
  int consecutive_rejects_ = 0;
  double q_dt_ = -1.0;
  Mat Q_;
};

}  // namespace vse
