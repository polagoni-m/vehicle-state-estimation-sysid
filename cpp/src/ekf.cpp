#include "vse/ekf.hpp"

#include <cmath>

namespace vse {

double wrap(double a) {
  // Same as Python (a + pi) % (2 pi) - pi with floor-modulo semantics.
  const double two_pi = 2.0 * M_PI;
  double b = a + M_PI;
  b = b - two_pi * std::floor(b / two_pi);
  return b - M_PI;
}

Mat FilterParams::Q(double dt) const {
  Vec d;
  d << q_pos * dt, q_pos * dt, (gyro_sigma * dt) * (gyro_sigma * dt) + q_yaw * dt,
      (accel_sigma * dt) * (accel_sigma * dt) + q_v * dt, bg_rw * bg_rw * dt,
      ba_rw * ba_rw * dt, s_rw * s_rw * dt;
  return d.asDiagonal();
}

Vec processModel(const Vec& x, double wz, double ax, double dt) {
  Vec y = x;
  y(PX) = x(PX) + x(V) * std::cos(x(YAW)) * dt;
  y(PY) = x(PY) + x(V) * std::sin(x(YAW)) * dt;
  y(YAW) = wrap(x(YAW) + (wz - x(BG)) * dt);
  y(V) = x(V) + (ax - x(BA)) * dt;
  return y;
}

Mat processJacobian(const Vec& x, double dt) {
  Mat F = Mat::Identity();
  const double psi = x(YAW), v = x(V);
  F(PX, YAW) = -v * std::sin(psi) * dt;
  F(PX, V) = std::cos(psi) * dt;
  F(PY, YAW) = v * std::cos(psi) * dt;
  F(PY, V) = std::sin(psi) * dt;
  F(YAW, BG) = -dt;
  F(V, BA) = -dt;
  return F;
}

Ekf::Ekf(const Vec& x0, const Mat& P0, const FilterParams& p) : p_(p), x_(x0), P_(P0) {}

void Ekf::predict(double wz, double ax, double dt) {
  if (dt != q_dt_) {
    Q_ = p_.Q(dt);
    q_dt_ = dt;
  }
  const Mat F = processJacobian(x_, dt);
  x_ = processModel(x_, wz, ax, dt);
  P_ = F * P_ * F.transpose() + Q_;
}

template <int M>
void Ekf::update(const Eigen::Matrix<double, M, 1>& y, const Eigen::Matrix<double, M, kN>& H,
                 const Eigen::Matrix<double, M, M>& R) {
  const Eigen::Matrix<double, M, M> S = H * P_ * H.transpose() + R;
  const Eigen::Matrix<double, kN, M> K =
      S.partialPivLu().solve(H * P_).transpose();  // P H^T S^-1
  x_ = x_ + K * y;
  x_(YAW) = wrap(x_(YAW));
  const Mat IKH = Mat::Identity() - K * H;
  P_ = IKH * P_ * IKH.transpose() + K * R * K.transpose();
}

double Ekf::updateOdo(double z) {
  Eigen::Matrix<double, 1, kN> H = Eigen::Matrix<double, 1, kN>::Zero();
  H(0, V) = x_(S);
  H(0, S) = x_(V);
  Eigen::Matrix<double, 1, 1> y;
  y(0) = z - x_(S) * x_(V);
  Eigen::Matrix<double, 1, 1> R;
  R(0, 0) = p_.odo_sigma * p_.odo_sigma;
  const double s = (H * P_ * H.transpose())(0, 0) + R(0, 0);
  update<1>(y, H, R);
  return y(0) * y(0) / s;
}

GnssResult Ekf::updateGnss(double zx, double zy) {
  Eigen::Matrix<double, 2, kN> H = Eigen::Matrix<double, 2, kN>::Zero();
  H(0, PX) = 1.0;
  H(1, PY) = 1.0;
  Eigen::Vector2d y(zx - x_(PX), zy - x_(PY));
  const Eigen::Matrix2d R = Eigen::Matrix2d::Identity() * p_.gnss_sigma * p_.gnss_sigma;
  const Eigen::Matrix2d S = P_.topLeftCorner<2, 2>() + R;
  const double nis = y.dot(S.partialPivLu().solve(y));
  bool forced = false;
  if (nis > p_.gate) {
    if (consecutive_rejects_ < p_.max_consecutive_rejects) {
      ++consecutive_rejects_;
      return {nis, false, false};
    }
    forced = true;
  }
  consecutive_rejects_ = 0;
  update<2>(y, H, R);
  return {nis, true, forced};
}

}  // namespace vse
