#ifndef MFCC_FEATURES_H_
#define MFCC_FEATURES_H_

#include <cstdint>

// These values must match the training notebook (librosa.feature.mfcc call).
constexpr int kAudioSampleRate = 16000;
constexpr int kAudioBufferSize = 16000;  // 1 second
constexpr int kFftSize         = 512;
constexpr int kHopSize         = 409;    // int(512 * 0.8)
constexpr int kNumFftBins      = kFftSize / 2 + 1;
constexpr int kNumMelBins      = 128;
constexpr int kNumMfcc         = 13;
constexpr int kNumFrames       = (kAudioBufferSize - kFftSize) / kHopSize + 1;

// Precomputes the window, mel filter edges and DCT matrix. Call once.
void initFeatureExtraction();

// Writes kNumMfcc means followed by kNumMfcc standard deviations.
void computeFeatures(const int16_t* audio, float* features);

#endif  // MFCC_FEATURES_H_
