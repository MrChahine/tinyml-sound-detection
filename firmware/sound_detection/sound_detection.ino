/*
  Sound event detection on the Arduino Nano 33 BLE Sense.

  1 s of audio from the onboard PDM microphone (16 kHz)
    -> 13 MFCCs per frame, mean + standard deviation = 26 features
    -> normalization with the training scaler
    -> small neural network (TensorFlow Lite Micro), 4 classes
*/

#include <Arduino.h>
#include <PDM.h>

// TFLite Micro
#include <Chirale_TensorFlowLite.h>
#include "model_data.h"
#include "scaler_params.h"
#include "mfcc_features.h"
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"

// Model expects 26 features
static_assert(kNumMfcc * 2 == kFeatureSize, "kFeatureSize must be 2 * kNumMfcc");

// -------------------- TENSOR ARENA & TFLM --------------------

constexpr int kTensorArenaSize = 96 * 1024;
alignas(16) static uint8_t tensor_arena[kTensorArenaSize];

const tflite::Model* model            = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* input                   = nullptr;
TfLiteTensor* output                  = nullptr;

// -------------------- AUDIO BUFFERS & FLAGS --------------------

static int16_t audio_buffer[kAudioBufferSize];

constexpr int kPdmBufferSamples = 512;
static int16_t pdm_buffer[kPdmBufferSamples];

volatile int  isr_calls         = 0;
volatile int  samplesRead       = 0;
volatile bool newPdmData        = false;
volatile int  samples_collected = 0;
volatile bool buffer_ready      = false;

// -------------------- CLASS NAMES --------------------
// Same order as the LabelEncoder used in training (alphabetical).
const char* kClassNames[4] = {
  "clapping",
  "door_wood_knock",
  "glass_breaking",
  "unknown"
};

// -------------------- DEBUG AUDIO --------------------

static void debugAudioStats() {
  int16_t min_v = 32767;
  int16_t max_v = -32768;
  long    sum   = 0;

  for (int i = 0; i < kAudioBufferSize; i++) {
    int16_t s = audio_buffer[i];
    if (s < min_v) min_v = s;
    if (s > max_v) max_v = s;
    sum += s;
  }

  float mean = (float)sum / (float)kAudioBufferSize;

  double energy = 0.0;
  for (int i = 0; i < kAudioBufferSize; i++) {
    float fs = (float)audio_buffer[i] / 32768.0f;
    energy += (double)fs * (double)fs;
  }
  energy /= (double)kAudioBufferSize;
  float rms = sqrt(energy);

  Serial.print("Audio stats -> min: ");
  Serial.print(min_v);
  Serial.print(" | max: ");
  Serial.print(max_v);
  Serial.print(" | mean: ");
  Serial.print(mean, 2);
  Serial.print(" | RMS: ");
  Serial.println(rms, 4);
}

static void sanityCheckModel() {
  // Fill input with zeros
  for (int i = 0; i < kFeatureSize; i++) input->data.f[i] = 0.0f;

  if (interpreter->Invoke() != kTfLiteOk) {
    Serial.println("Sanity Invoke failed!");
    while (true) {}
  }

  Serial.print("Sanity output: ");
  for (int i = 0; i < 4; i++) {
    Serial.print(output->data.f[i], 8);
    Serial.print(" ");
  }
  Serial.println();
}

// -------------------- ISR PDM --------------------

static void onPDMdata() {
  int bytesAvailable = PDM.available();
  if (bytesAvailable <= 0) return;

  if (bytesAvailable > (int)(kPdmBufferSamples * sizeof(int16_t))) {
    bytesAvailable = kPdmBufferSamples * sizeof(int16_t);
  }

  PDM.read(pdm_buffer, bytesAvailable);

  samplesRead = bytesAvailable / 2;
  newPdmData  = true;
  isr_calls++;
}

// -------------------- MICRO SETUP --------------------

static void setupMic() {
  samples_collected = 0;
  samplesRead       = 0;
  newPdmData        = false;
  buffer_ready      = false;
  isr_calls         = 0;

  PDM.onReceive(onPDMdata);

  if (!PDM.begin(1, kAudioSampleRate)) {
    Serial.println("Failed to start PDM!");
    while (true) {}
  }

  PDM.setGain(30);
}

// -------------------- MODEL SETUP --------------------

static void setupModel() {
  model = tflite::GetModel(g_mlp_model);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    Serial.println("Model schema mismatch!");
    while (true) {}
  }

  static tflite::AllOpsResolver resolver;
  static tflite::MicroInterpreter static_interpreter(
      model, resolver, tensor_arena, kTensorArenaSize);

  interpreter = &static_interpreter;

  if (interpreter->AllocateTensors() != kTfLiteOk) {
    Serial.println("AllocateTensors() failed!");
    while (true) {}
  }

  input  = interpreter->input(0);
  output = interpreter->output(0);

  // The model has float32 weights, inputs and outputs. A model with int8 weights
  // but float inputs (dynamic range quantization) is not supported by TFLite Micro.
  if (input->type != kTfLiteFloat32 || output->type != kTfLiteFloat32 ||
      input->bytes != kFeatureSize * sizeof(float) ||
      output->bytes != 4 * sizeof(float)) {
    Serial.println("Unexpected model input or output!");
    while (true) {}
  }

  Serial.print("Input dims: ");
  for (int i = 0; i < input->dims->size; i++) {
    Serial.print(input->dims->data[i]);
    Serial.print(" ");
  }
  Serial.println();
  sanityCheckModel();
}

// -------------------- CLASSIFICATION --------------------

static void printRange(const char* name, const float* x, int n) {
  float mn = x[0], mx = x[0];
  int bad = 0;
  for (int i = 0; i < n; i++) {
    if (!isfinite(x[i])) bad++;
    if (x[i] < mn) mn = x[i];
    if (x[i] > mx) mx = x[i];
  }
  Serial.print(name);
  Serial.print(" min="); Serial.print(mn, 6);
  Serial.print(" max="); Serial.print(mx, 6);
  Serial.print(" nonfinite="); Serial.println(bad);
}

static int classifySound(const float* features) {
  static float norm_vec[kFeatureSize];

  for (int i = 0; i < kFeatureSize; i++) {
    float denom = SCALER_SCALE[i];
    if (!isfinite(denom) || fabsf(denom) < 1e-12f) denom = 1.0f;

    float norm = (features[i] - SCALER_MEAN[i]) / denom;
    if (!isfinite(norm)) norm = 0.0f;

    // Limit the effect of values far outside the training range
    if (norm > 10.0f) norm = 10.0f;
    if (norm < -10.0f) norm = -10.0f;

    norm_vec[i] = norm;

    input->data.f[i] = norm;
  }

  printRange("norm", norm_vec, kFeatureSize);

  if (interpreter->Invoke() != kTfLiteOk) {
    Serial.println("Invoke failed!");
    return -1;
  }

  const float* scores = output->data.f;
  int best_idx = 0;
  float best_val = scores[0];
  Serial.print("Scores: ");
  for (int i = 0; i < 4; i++) {
    Serial.print(kClassNames[i]); Serial.print("=");
    Serial.print(scores[i], 6); Serial.print("  ");
    if (scores[i] > best_val) { best_val = scores[i]; best_idx = i; }
  }
  Serial.println();

  Serial.print("Pred: "); Serial.print(best_idx);
  Serial.print(" ("); Serial.print(kClassNames[best_idx]); Serial.println(")");
  return best_idx;
}

// -------------------- SETUP & LOOP --------------------

void setup() {
  Serial.begin(115200);
  while (!Serial) {}

  Serial.println("Sound Impulse Detection (MFCC 26 features)");

  initFeatureExtraction();
  setupModel();
  setupMic();
}

void loop() {
  // 1) copy PDM chunks into audio_buffer
  if (!buffer_ready && newPdmData) {
    noInterrupts();
    int local_samples = samplesRead;
    newPdmData = false;
    interrupts();

    if (local_samples > 0) {
      int space_left = kAudioBufferSize - samples_collected;
      int to_copy = local_samples;
      if (to_copy > space_left) to_copy = space_left;

      memcpy(&audio_buffer[samples_collected], pdm_buffer, to_copy * sizeof(int16_t));
      samples_collected += to_copy;

      if (samples_collected >= kAudioBufferSize) {
        buffer_ready = true;
        PDM.end();
      }
    }
  }

  // 2) when we have 1s audio -> features + inference
  if (buffer_ready) {
    Serial.println("\nBuffer captured.");

    debugAudioStats();

    float features[kFeatureSize];
    computeFeatures(audio_buffer, features);
    printRange("features", features, kFeatureSize);
    classifySound(features);

    // reset capture
    samples_collected = 0;
    samplesRead = 0;
    newPdmData = false;
    buffer_ready = false;
    isr_calls = 0;

    Serial.println("Restarting microphone capture...");
    setupMic();
  }

  delay(5);
}
