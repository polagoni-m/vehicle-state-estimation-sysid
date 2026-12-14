// Replay input format shared by the replay tool and the tests.
//
// CSV written by scripts/export_replay_csv.py:
//   # dt=<dt>
//   # x0=<7 comma-separated values>
//   # P0diag=<7 comma-separated values>
//   k,wz,ax,odo_v,gnss_x,gnss_y      (nan where no sample)
#pragma once

#include <string>
#include <vector>

#include "vse/ekf.hpp"

namespace vse {

struct ReplayInput {
  double dt = 0.01;
  Vec x0 = Vec::Zero();
  Mat P0 = Mat::Identity();
  std::vector<double> wz, ax, odo, gx, gy;
};

bool loadReplayInput(const std::string& path, ReplayInput* out, std::string* err);

// Runs the EKF with the same per-sample order as vse/replay.py; returns the
// posterior state at every sample (n x 7, row-major) and the mean step time (us).
std::vector<Vec> runReplay(const ReplayInput& in, double* us_per_step = nullptr);

}  // namespace vse
