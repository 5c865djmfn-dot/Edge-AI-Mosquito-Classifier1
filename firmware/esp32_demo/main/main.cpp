#include <cstdio>
#include <cstring>
#include <memory>
#include <new>

#include "esp_timer.h"
#include "model_vectors.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/system_setup.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "sdkconfig.h"

#ifdef CONFIG_MOSQUITO_LIVE_MIC
#include "audio_features.h"
#include "driver/i2s_std.h"
#include "esp_err.h"
#endif

namespace {
alignas(16) uint8_t arena[96 * 1024];

#ifdef CONFIG_MOSQUITO_LIVE_MIC
float decimated[audio::kSamples];
int32_t stereo[256 * 2];

void RunMicrophone(tflite::MicroInterpreter& runner, TfLiteTensor* input,
                   TfLiteTensor* output) {
  std::unique_ptr<int32_t[]> pcm(new (std::nothrow) int32_t[audio::kCaptureSamples]);
  if (!pcm) {
    std::puts("Failed to allocate microphone sample buffer");
    return;
  }
  i2s_chan_handle_t mic = nullptr;
  i2s_chan_config_t channel = I2S_CHANNEL_DEFAULT_CONFIG(I2S_NUM_AUTO, I2S_ROLE_MASTER);
  ESP_ERROR_CHECK(i2s_new_channel(&channel, nullptr, &mic));
  i2s_std_config_t config{};
  config.clk_cfg = I2S_STD_CLK_DEFAULT_CONFIG(16000);
  config.slot_cfg = I2S_STD_PHILIPS_SLOT_DEFAULT_CONFIG(
      I2S_DATA_BIT_WIDTH_32BIT, I2S_SLOT_MODE_STEREO);
  config.gpio_cfg.mclk = I2S_GPIO_UNUSED;
  config.gpio_cfg.bclk = GPIO_NUM_26;
  config.gpio_cfg.ws = GPIO_NUM_25;
  config.gpio_cfg.dout = I2S_GPIO_UNUSED;
  config.gpio_cfg.din = GPIO_NUM_33;
  ESP_ERROR_CHECK(i2s_channel_init_std_mode(mic, &config));
  std::puts("INMP441 live mode: 16 kHz capture, 4 kHz inference, discrete 1-second windows");

  while (true) {
    ESP_ERROR_CHECK(i2s_channel_enable(mic));
    // Allow the microphone to settle after the I2S clock restarts.
    for (int chunk = 0; chunk < 17; ++chunk) {
      size_t received = 0;
      ESP_ERROR_CHECK(i2s_channel_read(mic, stereo, sizeof(stereo), &received, 500));
    }
    for (int offset = 0; offset < audio::kCaptureSamples;) {
      const int count = std::min(256, audio::kCaptureSamples - offset);
      size_t received = 0;
      const size_t expected = count * 2 * sizeof(int32_t);
      ESP_ERROR_CHECK(i2s_channel_read(mic, stereo, expected, &received, 500));
      if (received != expected) {
        ESP_ERROR_CHECK(ESP_ERR_INVALID_SIZE);
      }
      for (int i = 0; i < count; ++i) {
        pcm[offset + i] = stereo[2 * i];  // L/R wired to GND selects left.
      }
      offset += count;
    }
    ESP_ERROR_CHECK(i2s_channel_disable(mic));
    audio::decimate(pcm.get(), decimated);
    audio::features(decimated, input->data.int8, input->params.scale, input->params.zero_point);
    const auto start = esp_timer_get_time();
    if (runner.Invoke() != kTfLiteOk) {
      std::puts("Live inference failed");
      break;
    }
    const float score = (output->data.int8[0] - output->params.zero_point) * output->params.scale;
    std::printf("live=%s score=%.4f invoke_us=%lld\n",
                score >= 0.5f ? "mosquito" : "background", static_cast<double>(score),
                static_cast<long long>(esp_timer_get_time() - start));
  }
  ESP_ERROR_CHECK(i2s_del_channel(mic));
}
#endif
}

extern "C" void app_main() {
  const auto* model = tflite::GetModel(kModel);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    std::puts("Model schema mismatch");
    return;
  }
  tflite::MicroMutableOpResolver<6> resolver;
  if (resolver.AddConv2D() != kTfLiteOk ||
      resolver.AddMaxPool2D() != kTfLiteOk ||
      resolver.AddMean() != kTfLiteOk ||
      resolver.AddFullyConnected() != kTfLiteOk ||
      resolver.AddLogistic() != kTfLiteOk ||
      resolver.AddReshape() != kTfLiteOk) {
    std::puts("Operator registration failed");
    return;
  }
  tflite::MicroInterpreter runner(model, resolver, arena, sizeof(arena));
  if (runner.AllocateTensors() != kTfLiteOk) {
    std::puts("Tensor allocation failed");
    return;
  }
  TfLiteTensor* input = runner.input(0);
  TfLiteTensor* output = runner.output(0);
  static_assert(sizeof(kBackground) == sizeof(kMosquito));
  if (input->type != kTfLiteInt8 || input->bytes != sizeof(kBackground) ||
      output->type != kTfLiteInt8 || output->bytes != 1) {
    std::puts("Unexpected tensor layout");
    return;
  }
  std::printf("Held-out, precomputed log-mel feature vectors | arena used=%u bytes\n",
              static_cast<unsigned>(runner.arena_used_bytes()));
  struct Sample {
    const char* label;
    const int8_t* data;
    int desktop_score;
    bool mosquito;
  };
  const Sample examples[] = {
      {"background", kBackground, kBackgroundDesktopScore, false},
      {"mosquito", kMosquito, kMosquitoDesktopScore, true},
  };
  bool self_test_passed = true;
  for (const auto& example : examples) {
    std::memcpy(input->data.int8, example.data, input->bytes);
    const auto start = esp_timer_get_time();
    if (runner.Invoke() != kTfLiteOk) {
      std::puts("MOSQUITO_SELF_TEST_FAIL: Invoke");
      return;
    }
    const auto elapsed = esp_timer_get_time() - start;
    const int q = output->data.int8[0];
    const float score = (q - output->params.zero_point) * output->params.scale;
    self_test_passed &= (score >= 0.5f) == example.mosquito;
    std::printf("actual=%s predicted=%s score=%.4f q=%d desktop_q=%d invoke_us=%lld\n",
                example.label, score >= 0.5f ? "mosquito" : "background",
                static_cast<double>(score), q, example.desktop_score,
                static_cast<long long>(elapsed));
  }
  if (!self_test_passed) {
    std::puts("MOSQUITO_SELF_TEST_FAIL: wrong class");
    return;
  }
  std::puts("MOSQUITO_SELF_TEST_PASS");
#ifdef CONFIG_MOSQUITO_LIVE_MIC
  static_assert(sizeof(kBackground) == audio::kFeatureCount);
  RunMicrophone(runner, input, output);
#endif
}
