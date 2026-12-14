#include "vse/replay_io.hpp"

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <sstream>

namespace vse {

namespace {
std::vector<double> splitDoubles(const std::string& s) {
  std::vector<double> v;
  std::stringstream ss(s);
  std::string tok;
  while (std::getline(ss, tok, ',')) v.push_back(std::strtod(tok.c_str(), nullptr));
  return v;
}
}  // namespace

bool loadReplayInput(const std::string& path, ReplayInput* out, std::string* err) {
  std::ifstream f(path);
  if (!f) {
    if (err) *err = "cannot open " + path;
    return false;
  }
  std::string line;
  bool header_seen = false;
  while (std::getline(f, line)) {
    if (line.empty()) continue;
    if (line[0] == '#') {
      const auto eq = line.find('=');
      const std::string key = line.substr(2, eq - 2);
      const auto vals = splitDoubles(line.substr(eq + 1));
      if (key == "dt") out->dt = vals.at(0);
      if (key == "x0")
        for (int i = 0; i < kN; ++i) out->x0(i) = vals.at(i);
      if (key == "P0diag") {
        out->P0.setZero();
        for (int i = 0; i < kN; ++i) out->P0(i, i) = vals.at(i);
      }
      continue;
    }
    if (!header_seen) {  // column names
      header_seen = true;
      continue;
    }
    const auto v = splitDoubles(line);  // strtod parses "nan"
    if (v.size() < 6) {
      if (err) *err = "bad row: " + line;
      return false;
    }
    out->wz.push_back(v[1]);
    out->ax.push_back(v[2]);
    out->odo.push_back(v[3]);
    out->gx.push_back(v[4]);
    out->gy.push_back(v[5]);
  }
  return true;
}

std::vector<Vec> runReplay(const ReplayInput& in, double* us_per_step) {
  Ekf ekf(in.x0, in.P0);
  const size_t n = in.wz.size();
  std::vector<Vec> xs(n);
  const auto t0 = std::chrono::steady_clock::now();
  for (size_t k = 0; k < n; ++k) {
    if (std::isfinite(in.odo[k])) ekf.updateOdo(in.odo[k]);
    if (std::isfinite(in.gx[k])) ekf.updateGnss(in.gx[k], in.gy[k]);
    xs[k] = ekf.x();
    if (k + 1 < n && std::isfinite(in.wz[k])) ekf.predict(in.wz[k], in.ax[k], in.dt);
  }
  const auto t1 = std::chrono::steady_clock::now();
  if (us_per_step)
    *us_per_step = std::chrono::duration<double, std::micro>(t1 - t0).count() / double(n);
  return xs;
}

}  // namespace vse
