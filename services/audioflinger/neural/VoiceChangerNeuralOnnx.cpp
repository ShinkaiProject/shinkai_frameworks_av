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

#include "../VoiceChangerNeuralApi.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <string>
#include <vector>

#if defined(__ANDROID__)
#include <android/log.h>
#define VC_LOGI(...) __android_log_print(ANDROID_LOG_INFO, "VoiceChangerNeural", __VA_ARGS__)
#define VC_LOGW(...) __android_log_print(ANDROID_LOG_WARN, "VoiceChangerNeural", __VA_ARGS__)
#define VC_LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "VoiceChangerNeural", __VA_ARGS__)
#else
#define VC_LOGI(...) do { fprintf(stderr, "[VCNeural I] " __VA_ARGS__); fprintf(stderr, "\n"); } while (0)
#define VC_LOGW(...) do { fprintf(stderr, "[VCNeural W] " __VA_ARGS__); fprintf(stderr, "\n"); } while (0)
#define VC_LOGE(...) do { fprintf(stderr, "[VCNeural E] " __VA_ARGS__); fprintf(stderr, "\n"); } while (0)
#endif

#if __has_include(<onnxruntime_c_api.h>)
#include <onnxruntime_c_api.h>
#define VC_HAS_ORT_HEADER 1
#elif __has_include("onnxruntime_c_api.h")
#include "onnxruntime_c_api.h"
#define VC_HAS_ORT_HEADER 1
#else
#define VC_HAS_ORT_HEADER 0
#endif

#define VC_EXPORT __attribute__((visibility("default")))

namespace {

struct ModelSidecarConfig {
    uint32_t sampleRate = 16000;
    uint32_t chunkMs = 160;
    uint32_t contextMs = 80;
    uint32_t crossfadeMs = 20;
    int32_t numThreads = 2;
    std::string inputName = "audio_in";
    std::string outputName = "audio_out";
};

std::string trim(const std::string& s) {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return s.substr(b, e - b);
}

void loadSidecarConfig(const std::string& modelPath, ModelSidecarConfig& cfg) {
    // Replace .onnx suffix with .conf if present.
    std::string confPath = modelPath;
    const size_t dot = confPath.rfind('.');
    if (dot != std::string::npos) {
        confPath = confPath.substr(0, dot) + ".conf";
    } else {
        confPath += ".conf";
    }
    std::ifstream ifs(confPath);
    if (!ifs) {
        return;
    }
    std::string line;
    while (std::getline(ifs, line)) {
        const size_t eq = line.find('=');
        if (eq == std::string::npos) continue;
        const std::string key = trim(line.substr(0, eq));
        const std::string val = trim(line.substr(eq + 1));
        if (key.empty() || key[0] == '#') continue;

        if (key == "sample_rate") {
            cfg.sampleRate = static_cast<uint32_t>(std::strtoul(val.c_str(), nullptr, 10));
        } else if (key == "chunk_ms") {
            cfg.chunkMs = static_cast<uint32_t>(std::strtoul(val.c_str(), nullptr, 10));
        } else if (key == "context_ms") {
            cfg.contextMs = static_cast<uint32_t>(std::strtoul(val.c_str(), nullptr, 10));
        } else if (key == "crossfade_ms") {
            cfg.crossfadeMs = static_cast<uint32_t>(std::strtoul(val.c_str(), nullptr, 10));
        } else if (key == "num_threads") {
            cfg.numThreads = static_cast<int32_t>(std::strtol(val.c_str(), nullptr, 10));
        } else if (key == "input_name" && !val.empty()) {
            cfg.inputName = val;
        } else if (key == "output_name" && !val.empty()) {
            cfg.outputName = val;
        }
    }
}

}  // namespace

struct VcNeuralContext {
    ModelSidecarConfig sidecar{};
#if VC_HAS_ORT_HEADER
    void* ortLib = nullptr;
    const OrtApi* api = nullptr;
    OrtEnv* env = nullptr;
    OrtSessionOptions* opts = nullptr;
    OrtSession* session = nullptr;
    OrtMemoryInfo* memInfo = nullptr;
#endif
};

#if VC_HAS_ORT_HEADER
namespace {

bool ensureOrtLoaded(VcNeuralContext* ctx) {
    if (ctx->api != nullptr) return true;
    const char* kOrtPaths[] = {
        "/system_ext/lib64/libonnxruntime.so",
        "/vendor/lib64/libonnxruntime.so",
        "/system/lib64/libonnxruntime.so",
        "libonnxruntime.so",
    };
    for (const char* path : kOrtPaths) {
        ctx->ortLib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
        if (ctx->ortLib != nullptr) break;
    }
    if (ctx->ortLib == nullptr) {
        VC_LOGW("libonnxruntime.so not found; neural voice conversion unavailable");
        return false;
    }
    using GetApiBaseFn = const OrtApiBase* (*)(void);
    auto getBase = reinterpret_cast<GetApiBaseFn>(dlsym(ctx->ortLib, "OrtGetApiBase"));
    if (getBase == nullptr) {
        VC_LOGE("OrtGetApiBase symbol missing in libonnxruntime.so");
        return false;
    }
    ctx->api = getBase()->GetApi(ORT_API_VERSION);
    if (ctx->api == nullptr) {
        VC_LOGE("Failed to acquire ONNX Runtime C API v%d", ORT_API_VERSION);
        return false;
    }
    OrtStatus* st = ctx->api->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "VoiceChangerNeural", &ctx->env);
    if (st != nullptr) {
        VC_LOGE("CreateEnv failed: %s", ctx->api->GetErrorMessage(st));
        ctx->api->ReleaseStatus(st);
        return false;
    }
    st = ctx->api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &ctx->memInfo);
    if (st != nullptr) {
        VC_LOGE("CreateCpuMemoryInfo failed: %s", ctx->api->GetErrorMessage(st));
        ctx->api->ReleaseStatus(st);
        return false;
    }
    return true;
}

void releaseSession(VcNeuralContext* ctx) {
    if (ctx->api == nullptr) return;
    if (ctx->session != nullptr) {
        ctx->api->ReleaseSession(ctx->session);
        ctx->session = nullptr;
    }
    if (ctx->opts != nullptr) {
        ctx->api->ReleaseSessionOptions(ctx->opts);
        ctx->opts = nullptr;
    }
}

}  // namespace
#endif

extern "C" {

VC_EXPORT uint32_t vc_neural_abi_version(void) {
    return VC_NEURAL_ABI_VERSION;
}

VC_EXPORT VcNeuralContext* vc_neural_create(void) {
    return new VcNeuralContext();
}

VC_EXPORT void vc_neural_destroy(VcNeuralContext* ctx) {
    if (ctx == nullptr) return;
#if VC_HAS_ORT_HEADER
    releaseSession(ctx);
    if (ctx->api != nullptr) {
        if (ctx->memInfo != nullptr) ctx->api->ReleaseMemoryInfo(ctx->memInfo);
        if (ctx->env != nullptr) ctx->api->ReleaseEnv(ctx->env);
    }
    if (ctx->ortLib != nullptr) {
        dlclose(ctx->ortLib);
    }
#endif
    delete ctx;
}

VC_EXPORT int32_t vc_neural_load_model(VcNeuralContext* ctx,
                                       const char* modelPath,
                                       VcNeuralConfig* outConfig) {
    if (ctx == nullptr || modelPath == nullptr || outConfig == nullptr) {
        return -1;
    }
    ctx->sidecar = ModelSidecarConfig{};
    loadSidecarConfig(modelPath, ctx->sidecar);

#if !VC_HAS_ORT_HEADER
    (void)modelPath;
    VC_LOGW("Built without onnxruntime_c_api.h; install ORT headers in neural/include/ to enable ONNX inference");
    return -2;
#else
    if (!ensureOrtLoaded(ctx)) {
        return -3;
    }
    releaseSession(ctx);

    OrtStatus* st = ctx->api->CreateSessionOptions(&ctx->opts);
    if (st != nullptr) {
        ctx->api->ReleaseStatus(st);
        return -4;
    }
    const int threads = std::clamp(ctx->sidecar.numThreads, 1, 4);
    (void)ctx->api->SetIntraOpNumThreads(ctx->opts, threads);
    (void)ctx->api->SetInterOpNumThreads(ctx->opts, 1);
    (void)ctx->api->SetSessionGraphOptimizationLevel(ctx->opts, ORT_ENABLE_ALL);

    st = ctx->api->CreateSession(ctx->env, modelPath, ctx->opts, &ctx->session);
    if (st != nullptr) {
        VC_LOGE("Failed to load ONNX model %s: %s", modelPath, ctx->api->GetErrorMessage(st));
        ctx->api->ReleaseStatus(st);
        releaseSession(ctx);
        return -5;
    }

    const uint32_t sr = std::clamp<uint32_t>(ctx->sidecar.sampleRate, 16000, 48000);
    outConfig->sampleRate = sr;
    outConfig->chunkSamples = std::max<uint32_t>(256, (sr * ctx->sidecar.chunkMs) / 1000);
    outConfig->contextSamples = (sr * ctx->sidecar.contextMs) / 1000;
    outConfig->crossfadeSamples = std::min<uint32_t>(
            outConfig->chunkSamples / 2, (sr * ctx->sidecar.crossfadeMs) / 1000);

    VC_LOGI("Loaded ONNX VC model %s (sr=%u chunk=%u ctx=%u xfade=%u threads=%d)",
            modelPath, outConfig->sampleRate, outConfig->chunkSamples,
            outConfig->contextSamples, outConfig->crossfadeSamples, threads);
    return 0;
#endif
}

VC_EXPORT int32_t vc_neural_process(VcNeuralContext* ctx,
                                    const float* inSamples,
                                    size_t inCount,
                                    float* outSamples,
                                    size_t outCount) {
#if !VC_HAS_ORT_HEADER
    (void)ctx;
    (void)inSamples;
    (void)inCount;
    (void)outSamples;
    (void)outCount;
    return -2;
#else
    if (ctx == nullptr || ctx->session == nullptr || inSamples == nullptr || outSamples == nullptr) {
        return -1;
    }

    const int64_t inputShape[2] = {1, static_cast<int64_t>(inCount)};
    OrtValue* inputTensor = nullptr;
    OrtStatus* st = ctx->api->CreateTensorWithDataAsOrtValue(
            ctx->memInfo,
            const_cast<float*>(inSamples),
            inCount * sizeof(float),
            inputShape,
            2,
            ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
            &inputTensor);
    if (st != nullptr) {
        ctx->api->ReleaseStatus(st);
        return -2;
    }

    const char* inputNames[1] = {ctx->sidecar.inputName.c_str()};
    const char* outputNames[1] = {ctx->sidecar.outputName.c_str()};
    OrtValue* outputTensor = nullptr;

    st = ctx->api->Run(ctx->session,
                       nullptr,
                       inputNames,
                       &inputTensor,
                       1,
                       outputNames,
                       1,
                       &outputTensor);
    ctx->api->ReleaseValue(inputTensor);
    if (st != nullptr || outputTensor == nullptr) {
        if (st != nullptr) ctx->api->ReleaseStatus(st);
        return -3;
    }

    float* outPtr = nullptr;
    st = ctx->api->GetTensorMutableData(outputTensor, reinterpret_cast<void**>(&outPtr));
    OrtTensorTypeAndShapeInfo* info = nullptr;
    size_t totalOut = 0;
    if (st == nullptr &&
        ctx->api->GetTensorTypeAndShape(outputTensor, &info) == nullptr && info != nullptr) {
        (void)ctx->api->GetTensorShapeElementCount(info, &totalOut);
        ctx->api->ReleaseTensorTypeAndShapeInfo(info);
    }

    int32_t rc = -4;
    if (st == nullptr && outPtr != nullptr && totalOut >= outCount) {
        // Copy the newest outCount samples (tail of [context + chunk] output).
        const size_t offset = totalOut - outCount;
        for (size_t i = 0; i < outCount; ++i) {
            outSamples[i] = std::clamp(outPtr[offset + i], -1.0f, 1.0f);
        }
        rc = 0;
    } else if (st != nullptr) {
        ctx->api->ReleaseStatus(st);
    }

    ctx->api->ReleaseValue(outputTensor);
    return rc;
#endif
}

VC_EXPORT void vc_neural_reset(VcNeuralContext* ctx) {
    (void)ctx;
}

}  // extern "C"
