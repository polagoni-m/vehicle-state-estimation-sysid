#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "vse/ekf.hpp"
#include "vse/replay_io.hpp"

using vse::Ekf;
using vse::Mat;
using vse::Vec;

namespace {
Vec sampleState() {
  Vec x;
  x << 12.0, -3.0, 0.7, 9.5, 0.003, -0.02, 1.01;
  return x;
}
Mat sampleP() {
  Vec d;
  d << 0.25, 0.25, 0.0012, 0.04, 2.5e-5, 2.5e-3, 4e-4;
  return d.asDiagonal();
}
}  // namespace

TEST(EkfModel, WrapMatchesFloorModulo) {
  EXPECT_NEAR(vse::wrap(M_PI + 0.1), -M_PI + 0.1, 1e-12);
  EXPECT_NEAR(vse::wrap(-M_PI - 0.1), M_PI - 0.1, 1e-12);
  EXPECT_NEAR(vse::wrap(0.3), 0.3, 1e-15);
}

TEST(EkfModel, JacobianMatchesFiniteDifference) {
  const Vec x = sampleState();
  const double dt = 0.01, wz = 0.05, ax = 0.3;
  const Mat F = vse::processJacobian(x, dt);
  for (int j = 0; j < vse::kN; ++j) {
    Vec xp = x, xm = x;
    const double h = 1e-6;
    xp(j) += h;
    xm(j) -= h;
    const Vec d = (vse::processModel(xp, wz, ax, dt) - vse::processModel(xm, wz, ax, dt)) / (2 * h);
    for (int i = 0; i < vse::kN; ++i) EXPECT_NEAR(F(i, j), d(i), 1e-7) << i << "," << j;
  }
}

TEST(EkfModel, CovarianceStaysSymmetricPositiveDefinite) {
  Ekf ekf(sampleState(), sampleP());
  for (int k = 0; k < 2000; ++k) {
    ekf.predict(0.02, 0.1, 0.01);
    if (k % 2 == 0) ekf.updateOdo(9.6);
    if (k % 10 == 0) ekf.updateGnss(ekf.x()(0) + 0.3, ekf.x()(1) - 0.2);
  }
  const Mat P = ekf.P();
  EXPECT_LT((P - P.transpose()).cwiseAbs().maxCoeff(), 1e-12);
  Eigen::SelfAdjointEigenSolver<Mat> es(P);
  EXPECT_GT(es.eigenvalues().minCoeff(), 0.0);
}

TEST(EkfGating, RejectsMultipathJump) {
  Ekf ekf(sampleState(), sampleP());
  const auto r = ekf.updateGnss(sampleState()(0) + 6.0, sampleState()(1));
  EXPECT_FALSE(r.accepted);
  EXPECT_GT(r.nis, 9.21);
  EXPECT_NEAR(ekf.x()(0), sampleState()(0), 0.0);  // state untouched
}

TEST(EkfGating, AcceptsConsistentFix) {
  Ekf ekf(sampleState(), sampleP());
  const auto r = ekf.updateGnss(sampleState()(0) + 0.4, sampleState()(1) - 0.3);
  EXPECT_TRUE(r.accepted);
  EXPECT_FALSE(r.forced);
}

TEST(EkfGating, ForcesAcceptAfterConsecutiveRejects) {
  Ekf ekf(sampleState(), sampleP());
  int rejected = 0;
  vse::GnssResult r{};
  for (int i = 0; i < 11; ++i) {
    r = ekf.updateGnss(sampleState()(0) + 20.0, sampleState()(1));
    if (!r.accepted) ++rejected;
  }
  EXPECT_EQ(rejected, 10);
  EXPECT_TRUE(r.accepted);
  EXPECT_TRUE(r.forced);
}

// Python EKF outputs for the same inputs (scripts/export_replay_csv.py).
TEST(EkfMatchesPython, FixtureWithinTolerance) {
  vse::ReplayInput in;
  std::string err;
  ASSERT_TRUE(vse::loadReplayInput(VSE_FIXTURE_DIR "/fixture_inputs.csv", &in, &err)) << err;
  const auto xs = vse::runReplay(in);
  std::ifstream f(VSE_FIXTURE_DIR "/fixture_expected.csv");
  ASSERT_TRUE(f.good());
  std::string line;
  std::getline(f, line);  // header
  double max_diff = 0.0;
  int rows = 0;
  while (std::getline(f, line)) {
    std::stringstream ss(line);
    std::string tok;
    std::getline(ss, tok, ',');
    const size_t k = std::stoul(tok);
    ASSERT_LT(k, xs.size());
    for (int i = 0; i < vse::kN; ++i) {
      std::getline(ss, tok, ',');
      max_diff = std::max(max_diff, std::abs(std::stod(tok) - xs[k](i)));
    }
    ++rows;
  }
  EXPECT_GT(rows, 100);
  RecordProperty("max_abs_diff", std::to_string(max_diff));
  EXPECT_LE(max_diff, 1e-6);
}
