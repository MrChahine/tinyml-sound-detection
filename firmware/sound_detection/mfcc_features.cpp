#include "mfcc_features.h"

#include <arm_math.h>
#include <math.h>

static arm_rfft_fast_instance_f32 fft_instance;
static float hamming_window[kFftSize];
static float hz_points[kNumMelBins + 2];
static float dct_matrix[kNumMfcc][kNumMelBins];
static float mel_db[kNumFrames][kNumMelBins];

// Slaney mel scale (librosa default): linear below 1 kHz, logarithmic above.
static const float kMelHzStep  = 200.0f / 3.0f;
static const float kMelBreakHz = 1000.0f;
static const float kMelBreak   = 15.0f;
static const float kMelLogStep = 0.068751777f;  // ln(6.4) / 27

static float hzToMel(float hz) {
  if (hz < kMelBreakHz) return hz / kMelHzStep;
  return kMelBreak + logf(hz / kMelBreakHz) / kMelLogStep;
}

static float melToHz(float mel) {
  if (mel < kMelBreak) return mel * kMelHzStep;
  return kMelBreakHz * expf(kMelLogStep * (mel - kMelBreak));
}

void initFeatureExtraction() {
  const float kPi = 3.14159265358979f;

  // Periodic Hamming window
  for (int i = 0; i < kFftSize; i++) {
    hamming_window[i] = 0.54f - 0.46f * cosf(2.0f * kPi * i / kFftSize);
  }

  arm_rfft_fast_init_f32(&fft_instance, kFftSize);

  const float mel_max = hzToMel(kAudioSampleRate / 2.0f);
  for (int i = 0; i < kNumMelBins + 2; i++) {
    hz_points[i] = melToHz(mel_max * i / (kNumMelBins + 1));
  }

  // Orthonormal DCT-II
  for (int i = 0; i < kNumMfcc; i++) {
    const float norm = sqrtf((i == 0 ? 1.0f : 2.0f) / kNumMelBins);
    for (int j = 0; j < kNumMelBins; j++) {
      dct_matrix[i][j] = norm * cosf(kPi / kNumMelBins * i * (j + 0.5f));
    }
  }
}

// Triangular filter on the exact bin frequencies, with Slaney area normalization.
static float melEnergy(const float* power_spec, int m) {
  const float bin_hz = (float)kAudioSampleRate / kFftSize;
  const float lo = hz_points[m];
  const float center = hz_points[m + 1];
  const float hi = hz_points[m + 2];

  float energy = 0.0f;
  for (int k = (int)ceilf(lo / bin_hz); k < kNumFftBins && k * bin_hz < hi; k++) {
    const float hz = k * bin_hz;
    const float w = (hz <= center) ? (hz - lo) / (center - lo)
                                   : (hi - hz) / (hi - center);
    energy += power_spec[k] * w;
  }
  return energy * 2.0f / (hi - lo);
}

void computeFeatures(const int16_t* audio, float* features) {
  static float frame[kFftSize];
  static float fft_out[kFftSize];
  static float power_spec[kNumFftBins];

  float max_db = -1e30f;

  // 1) Log-mel spectrogram
  for (int f = 0; f < kNumFrames; f++) {
    const int16_t* start = audio + f * kHopSize;
    for (int i = 0; i < kFftSize; i++) {
      frame[i] = (start[i] / 32768.0f) * hamming_window[i];
    }

    arm_rfft_fast_f32(&fft_instance, frame, fft_out, 0);

    // CMSIS packs the DC and Nyquist bins into the first two values.
    power_spec[0] = fft_out[0] * fft_out[0];
    power_spec[kNumFftBins - 1] = fft_out[1] * fft_out[1];
    for (int k = 1; k < kNumFftBins - 1; k++) {
      const float re = fft_out[2 * k];
      const float im = fft_out[2 * k + 1];
      power_spec[k] = re * re + im * im;
    }

    for (int m = 0; m < kNumMelBins; m++) {
      const float db = 10.0f * log10f(fmaxf(melEnergy(power_spec, m), 1e-10f));
      mel_db[f][m] = db;
      if (db > max_db) max_db = db;
    }
  }

  // 2) Clamp to 80 dB below the loudest value of the whole second, then DCT
  const float floor_db = max_db - 80.0f;
  for (int c = 0; c < kNumMfcc; c++) {
    float mfcc[kNumFrames];
    float sum = 0.0f;
    for (int f = 0; f < kNumFrames; f++) {
      float acc = 0.0f;
      for (int m = 0; m < kNumMelBins; m++) {
        acc += dct_matrix[c][m] * fmaxf(mel_db[f][m], floor_db);
      }
      mfcc[f] = acc;
      sum += acc;
    }

    // 3) Mean and standard deviation over time
    const float mean = sum / kNumFrames;
    float var = 0.0f;
    for (int f = 0; f < kNumFrames; f++) {
      var += (mfcc[f] - mean) * (mfcc[f] - mean);
    }
    features[c] = mean;
    features[c + kNumMfcc] = sqrtf(var / kNumFrames);
  }
}
