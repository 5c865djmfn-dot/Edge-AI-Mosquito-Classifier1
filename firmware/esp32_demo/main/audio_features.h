#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include "feature_tables.h"

namespace audio {
constexpr int kCaptureSamples = 16000;
constexpr int kSamples = 4000;
constexpr int kFrame = 128;
constexpr int kHop = 64;
constexpr int kFrames = 61;
constexpr int kMels = 32;
constexpr int kFeatureCount = kFrames * kMels;

inline void decimate(const int32_t* pcm, float* samples) {
  for (int i = 0; i < kSamples; ++i) {
    float value = 0;
    for (int tap = 0; tap < 81; ++tap) {
      const int source = 4 * i + tap - 40;
      if (source >= 0 && source < kCaptureSamples) {
        // The INMP441 drives the top 24 bits of the 32-bit I2S slot.
        value += static_cast<float>(pcm[source] >> 8) * (1.0f / 8388608) * kFir[tap];
      }
    }
    samples[i] = value;
  }
}

inline void spectrum(const float* samples, float* power) {
  float real[kFrame], imag[kFrame]{};
  for (int i = 0, reversed = 0; i < kFrame; ++i) {
    real[reversed] = samples[i] * kWindow[i];
    int bit = kFrame >> 1;
    while (bit && (reversed & bit)) {
      reversed ^= bit;
      bit >>= 1;
    }
    reversed ^= bit;
  }
  for (int width = 2; width <= kFrame; width *= 2) {
    const int half = width / 2;
    for (int start = 0; start < kFrame; start += width) {
      for (int offset = 0; offset < half; ++offset) {
        const int a = start + offset, b = a + half;
        const int twiddle = offset * kFrame / width;
        const float r = real[b] * kCos[twiddle] - imag[b] * kSin[twiddle];
        const float j = real[b] * kSin[twiddle] + imag[b] * kCos[twiddle];
        real[b] = real[a] - r;
        imag[b] = imag[a] - j;
        real[a] += r;
        imag[a] += j;
      }
    }
  }
  for (int i = 0; i <= kFrame / 2; ++i) {
    power[i] = real[i] * real[i] + imag[i] * imag[i];
  }
}

inline void features(const float* samples, int8_t* output, float scale, int zero_point) {
  for (int frame = 0; frame < kFrames; ++frame) {
    float power[kFrame / 2 + 1];
    spectrum(samples + frame * kHop, power);
    for (int band = 0; band < kMels; ++band) {
      float energy = 0;
      for (int bin = 0; bin <= kFrame / 2; ++bin) {
        energy += power[bin] * kMel[bin * kMels + band];
      }
      const float normalized = (std::log(std::max(energy, kLogFloor)) - kTrainMean) / kTrainStd;
      const float quantized = std::nearbyint(normalized / scale + zero_point);
      output[frame * kMels + band] =
          static_cast<int8_t>(std::min(127.0f, std::max(-128.0f, quantized)));
    }
  }
}
}  // namespace audio
