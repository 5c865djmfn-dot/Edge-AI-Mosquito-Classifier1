#include <cstdio>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif
#include "main/audio_features.h"

int main() {
#ifdef _WIN32
  if (_setmode(_fileno(stdin), _O_BINARY) < 0 ||
      _setmode(_fileno(stdout), _O_BINARY) < 0) return 1;
#endif
  float scale;
  int32_t zero;
  static int32_t pcm[audio::kCaptureSamples];
  static float samples[audio::kSamples];
  static int8_t features[audio::kFeatureCount];
  if (std::fread(&scale, sizeof(scale), 1, stdin) != 1 ||
      std::fread(&zero, sizeof(zero), 1, stdin) != 1 ||
      std::fread(pcm, sizeof(pcm), 1, stdin) != 1 ||
      !(scale > 0)) return 2;
  audio::decimate(pcm, samples);
  audio::features(samples, features, scale, zero);
  return std::fwrite(features, sizeof(features), 1, stdout) == 1 ? 0 : 3;
}
