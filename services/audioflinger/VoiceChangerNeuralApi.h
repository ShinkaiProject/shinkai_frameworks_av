/*
 * Copyright (C) 2026 The Android Open Source Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * C ABI for pluggable Neural Voice Conversion backends (e.g. ONNX Runtime / TFLite).
 * Loaded dynamically by AudioFlinger's VoiceChangerNeuralBridge via dlopen()
 * so libaudioflinger has zero link-time dependency on ML runtimes.
 */
#define VC_NEURAL_ABI_VERSION 1

typedef struct VcNeuralContext VcNeuralContext;

typedef struct VcNeuralConfig {
    uint32_t sampleRate;       // Model native sample rate (e.g. 16000 or 24000)
    uint32_t chunkSamples;     // Core chunk size per inference (e.g. 2560 @ 16kHz = 160 ms)
    uint32_t contextSamples;   // Left-context samples prepended for smooth streaming
    uint32_t crossfadeSamples; // Overlap-add crossfade length between consecutive chunks
} VcNeuralConfig;

typedef uint32_t (*vc_neural_abi_version_fn)(void);
typedef VcNeuralContext* (*vc_neural_create_fn)(void);
typedef void (*vc_neural_destroy_fn)(VcNeuralContext* ctx);

/**
 * Load a target speaker ONNX/TFLite model (e.g. af_heart.onnx or jf_alpha.onnx)
 * and populate outConfig with the model's streaming parameters.
 * Returns 0 on success, non-zero error code on failure.
 */
typedef int32_t (*vc_neural_load_model_fn)(VcNeuralContext* ctx,
                                           const char* modelPath,
                                           VcNeuralConfig* outConfig);

/**
 * Run streaming voice conversion on one frame window.
 * inSamples has length (contextSamples + chunkSamples).
 * outSamples must be written with length (chunkSamples) corresponding to the
 * newest chunkSamples of converted speech.
 * Returns 0 on success, non-zero on error.
 */
typedef int32_t (*vc_neural_process_fn)(VcNeuralContext* ctx,
                                        const float* inSamples,
                                        size_t inCount,
                                        float* outSamples,
                                        size_t outCount);

typedef void (*vc_neural_reset_fn)(VcNeuralContext* ctx);

#ifdef __cplusplus
}
#endif
