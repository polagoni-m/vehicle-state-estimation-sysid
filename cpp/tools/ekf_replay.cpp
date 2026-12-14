// ekf_replay INPUT.csv OUTPUT.csv [repeats]
// Replays a sensor log through the C++ EKF and writes the posterior states.
// Prints the mean time per IMU step (best of `repeats` passes).
#include <cstdio>
#include <cstdlib>
#include <string>

#include "vse/replay_io.hpp"

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s INPUT.csv OUTPUT.csv [repeats]\n", argv[0]);
    return 2;
  }
  vse::ReplayInput in;
  std::string err;
  if (!vse::loadReplayInput(argv[1], &in, &err)) {
    std::fprintf(stderr, "%s\n", err.c_str());
    return 1;
  }
  const int repeats = argc > 3 ? std::atoi(argv[3]) : 5;
  double best = 1e30, us = 0.0;
  std::vector<vse::Vec> xs;
  for (int r = 0; r < repeats; ++r) {
    xs = vse::runReplay(in, &us);
    if (us < best) best = us;
  }
  FILE* f = std::fopen(argv[2], "w");
  if (!f) return 1;
  std::fprintf(f, "k,px,py,psi,v,bg,ba,s\n");
  for (size_t k = 0; k < xs.size(); ++k) {
    std::fprintf(f, "%zu", k);
    for (int i = 0; i < vse::kN; ++i) std::fprintf(f, ",%.17g", xs[k](i));
    std::fprintf(f, "\n");
  }
  std::fclose(f);
  std::printf("{\"steps\": %zu, \"us_per_step_best\": %.4f, \"repeats\": %d}\n", xs.size(), best,
              repeats);
  return 0;
}
