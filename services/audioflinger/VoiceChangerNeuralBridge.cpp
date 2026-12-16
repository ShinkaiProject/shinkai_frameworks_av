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

#include "VoiceChangerNeuralBridge.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <unistd.h>

namespace android {

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr int32_t kModeGirl = 1;
constexpr int32_t kModeWoman = 2;

const char* gCustomPluginPath = nullptr;
const char* gCustomModelDir = nullptr;

const char* kDefaultPluginPaths[] = {
    "/system_ext/lib64/libvoicechanger_neural.so",
    "/vendor/lib64/libvoicechanger_neural.so",
    "/system/lib64/libvoicechanger_neural.so",
    "/system_ext/lib/libvoicechanger_neural.so",
    "/vendor/lib/libvoicechanger_neural.so",
    "libvoicechanger_neural.so",
};

const char* kDefaultModelDirs[] = {
    "/system_ext/etc/voicechanger",
    "/vendor/etc/voicechanger",
    "/data/misc/audioserver/voicechanger",
};

std::string resolveModelPath(int32_t mode) {
    const char* filename = nullptr;
    if (mode == kModeWoman) {
        filename = "af_heart.onnx";
    } else if (mode == kModeGirl) {
        filename = "jf_alpha.onnx";
    } else {
        return {};
    }

    if (gCustomModelDir != nullptr && gCustomModelDir[0] != '\0') {
        std::string candidate = std::string(gCustomModelDir) + "/" + filename;
        if (access(candidate.c_str(), R_OK) == 0) {
            return candidate;
        }
    }
    for (const char* dir : kDefaultModelDirs) {
        std::string candidate = std::string(dir) + "/" + filename;
        if (access(candidate.c_str(), R_OK) == 0) {
            return candidate;
        }
    }
    return {};
}

bool isNeuralSupportedMode(int32_t mode) noexcept {
    return mode == kModeGirl || mode == kModeWoman;
}

}  // namespace

void VoiceChangerNeuralBridge::setSearchPaths(const char* pluginPath,
                                              const char* modelDir) noexcept {
    gCustomPluginPath = pluginPath;
    gCustomModelDir = modelDir;
}

VoiceChangerNeuralBridge::VoiceChangerNeuralBridge() noexcept = default;

VoiceChangerNeuralBridge::~VoiceChangerNeuralBridge() {
    stop();
}

void VoiceChangerNeuralBridge::configure(int32_t mode,
                                         uint32_t streamSampleRate,
                                         bool enabled) noexcept {
    const bool wantNeural = enabled && isNeuralSupportedMode(mode);
    const int32_t prevMode = mRequestedMode.load(std::memory_order_relaxed);
    const uint32_t prevSr = mStreamSampleRate.load(std::memory_order_relaxed);
    const bool prevEnabled = mEnabled.load(std::memory_order_relaxed);

    mStreamSampleRate.store(streamSampleRate, std::memory_order_relaxed);
    mRequestedMode.store(mode, std::memory_order_relaxed);
    mEnabled.store(wantNeural, std::memory_order_release);

    if (wantNeural != prevEnabled || mode != prevMode || streamSampleRate != prevSr) {
        mInRing.clear();
        mOutRing.clear();
        mDownPhase = 0.0f;
        mDownPrev = 0.0f;
        mUpPhase = 0.0f;
        mUpPrev = 0.0f;
        mUpCurr = 0.0f;
        mUpHasCurr = false;
        mPrimed = false;
        mBlendGain = 0.0f;
        if (mode != prevMode || !wantNeural) {
            mModelReady.store(false, std::memory_order_release);
        }
        mConfigEpoch.fetch_add(1, std::memory_order_release);
    }

    if (wantNeural) {
        ensureWorkerStarted();
    }
}

void VoiceChangerNeuralBridge::ensureWorkerStarted() noexcept {
    bool expected = false;
    if (mWorkerStarted.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
        mStopWorker.store(false, std::memory_order_release);
        mWorkerThread = std::thread(&VoiceChangerNeuralBridge::workerLoop, this);
    }
}

void VoiceChangerNeuralBridge::stop() noexcept {
    if (mWorkerStarted.exchange(false, std::memory_order_acq_rel)) {
        mStopWorker.store(true, std::memory_order_release);
        if (mWorkerThread.joinable()) {
            mWorkerThread.join();
        }
    }
    mModelReady.store(false, std::memory_order_release);
    mInRing.clear();
    mOutRing.clear();
    mPrimed = false;
    mBlendGain = 0.0f;
}

bool VoiceChangerNeuralBridge::loadPluginLocked() {
    if (mDlHandle != nullptr) {
        return true;
    }

    auto tryOpen = [&](const char* path) -> bool {
        if (path == nullptr || path[0] == '\0') return false;
        void* handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
        if (handle == nullptr) return false;

        auto fnAbi = reinterpret_cast<vc_neural_abi_version_fn>(
                dlsym(handle, "vc_neural_abi_version"));
        auto fnCreate = reinterpret_cast<vc_neural_create_fn>(
                dlsym(handle, "vc_neural_create"));
        auto fnDestroy = reinterpret_cast<vc_neural_destroy_fn>(
                dlsym(handle, "vc_neural_destroy"));
        auto fnLoad = reinterpret_cast<vc_neural_load_model_fn>(
                dlsym(handle, "vc_neural_load_model"));
        auto fnProcess = reinterpret_cast<vc_neural_process_fn>(
                dlsym(handle, "vc_neural_process"));
        auto fnReset = reinterpret_cast<vc_neural_reset_fn>(
                dlsym(handle, "vc_neural_reset"));

        if (fnAbi == nullptr || fnAbi() != VC_NEURAL_ABI_VERSION ||
            fnCreate == nullptr || fnDestroy == nullptr ||
            fnLoad == nullptr || fnProcess == nullptr) {
            dlclose(handle);
            return false;
        }

        mDlHandle = handle;
        mFnCreate = fnCreate;
        mFnDestroy = fnDestroy;
        mFnLoadModel = fnLoad;
        mFnProcess = fnProcess;
        mFnReset = fnReset;
        mNeuralCtx = mFnCreate();
        if (mNeuralCtx == nullptr) {
            unloadPluginLocked();
            return false;
        }
        return true;
    };

    if (gCustomPluginPath != nullptr && tryOpen(gCustomPluginPath)) {
        return true;
    }
    for (const char* path : kDefaultPluginPaths) {
        if (tryOpen(path)) {
            return true;
        }
    }
    return false;
}

void VoiceChangerNeuralBridge::unloadPluginLocked() {
    if (mNeuralCtx != nullptr && mFnDestroy != nullptr) {
        mFnDestroy(mNeuralCtx);
    }
    mNeuralCtx = nullptr;
    mFnCreate = nullptr;
    mFnDestroy = nullptr;
    mFnLoadModel = nullptr;
    mFnProcess = nullptr;
    mFnReset = nullptr;
    mLoadedMode = 0;
    if (mDlHandle != nullptr) {
        dlclose(mDlHandle);
        mDlHandle = nullptr;
    }
}

bool VoiceChangerNeuralBridge::loadModelForMode(int32_t mode) {
    if (!isNeuralSupportedMode(mode)) {
        return false;
    }
    if (!loadPluginLocked()) {
        return false;
    }
    const std::string modelPath = resolveModelPath(mode);
    if (modelPath.empty()) {
        return false;
    }
    VcNeuralConfig cfg{16000, 2560, 1280, 320};
    if (mFnLoadModel(mNeuralCtx, modelPath.c_str(), &cfg) != 0) {
        return false;
    }
    if (cfg.sampleRate < 8000 || cfg.sampleRate > 48000 ||
        cfg.chunkSamples == 0 || cfg.chunkSamples > 16384) {
        return false;
    }
    cfg.crossfadeSamples = std::min(cfg.crossfadeSamples, cfg.chunkSamples / 2);
    mNeuralConfig = cfg;
    mModelSampleRate.store(cfg.sampleRate, std::memory_order_release);
    mLoadedMode = mode;
    return true;
}

void VoiceChangerNeuralBridge::workerLoop() {
    uint32_t lastEpoch = UINT32_MAX;
    std::vector<float> contextBuf;
    std::vector<float> chunkIn;
    std::vector<float> modelIn;
    std::vector<float> modelOut;
    std::vector<float> prevTail;
    bool hasPrevTail = false;

    while (!mStopWorker.load(std::memory_order_acquire)) {
        const bool enabled = mEnabled.load(std::memory_order_acquire);
        const int32_t mode = mRequestedMode.load(std::memory_order_acquire);
        const uint32_t epoch = mConfigEpoch.load(std::memory_order_acquire);

        if (!enabled || !isNeuralSupportedMode(mode)) {
            mModelReady.store(false, std::memory_order_release);
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            continue;
        }

        if (epoch != lastEpoch || mLoadedMode != mode || !mModelReady.load(std::memory_order_relaxed)) {
            lastEpoch = epoch;
            hasPrevTail = false;
            if (mLoadedMode != mode) {
                const bool ok = loadModelForMode(mode);
                mModelReady.store(ok, std::memory_order_release);
                if (!ok) {
                    // Retry slowly if model/plugin is not installed yet.
                    std::this_thread::sleep_for(std::chrono::milliseconds(250));
                    continue;
                }
            } else {
                if (mFnReset != nullptr && mNeuralCtx != nullptr) {
                    mFnReset(mNeuralCtx);
                }
                mModelReady.store(true, std::memory_order_release);
            }
            contextBuf.assign(mNeuralConfig.contextSamples, 0.0f);
            chunkIn.assign(mNeuralConfig.chunkSamples, 0.0f);
            modelIn.assign(mNeuralConfig.contextSamples + mNeuralConfig.chunkSamples, 0.0f);
            modelOut.assign(mNeuralConfig.chunkSamples, 0.0f);
            prevTail.assign(mNeuralConfig.crossfadeSamples, 0.0f);
        }

        const size_t chunkN = mNeuralConfig.chunkSamples;
        if (mInRing.availableRead() < chunkN) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            continue;
        }

        // Keep latency bounded if producer got far ahead.
        const size_t maxBacklog = chunkN * 3;
        if (mInRing.availableRead() > maxBacklog) {
            mInRing.drop(mInRing.availableRead() - chunkN);
        }

        const size_t popped = mInRing.pop(chunkIn.data(), chunkN);
        if (popped < chunkN) {
            continue;
        }

        // Assemble [leftContext | newChunk]
        const size_t ctxN = mNeuralConfig.contextSamples;
        if (ctxN > 0) {
            std::memcpy(modelIn.data(), contextBuf.data(), ctxN * sizeof(float));
        }
        std::memcpy(modelIn.data() + ctxN, chunkIn.data(), chunkN * sizeof(float));

        // Update left context for next chunk
        if (ctxN > 0) {
            if (chunkN >= ctxN) {
                std::memcpy(contextBuf.data(), chunkIn.data() + (chunkN - ctxN),
                            ctxN * sizeof(float));
            } else {
                const size_t keep = ctxN - chunkN;
                std::memmove(contextBuf.data(), contextBuf.data() + chunkN, keep * sizeof(float));
                std::memcpy(contextBuf.data() + keep, chunkIn.data(), chunkN * sizeof(float));
            }
        }

        if (mFnProcess(mNeuralCtx, modelIn.data(), modelIn.size(),
                       modelOut.data(), modelOut.size()) != 0) {
            continue;
        }

        // Equal-power / Hann crossfade at chunk boundary to prevent boundary clicks.
        const size_t xfade = mNeuralConfig.crossfadeSamples;
        if (xfade > 0) {
            if (hasPrevTail) {
                for (size_t i = 0; i < xfade; ++i) {
                    const float w = 0.5f * (1.0f - std::cos(
                            kPi * static_cast<float>(i) / static_cast<float>(xfade)));
                    modelOut[i] = (prevTail[i] * (1.0f - w)) + (modelOut[i] * w);
                }
            }
            std::memcpy(prevTail.data(), modelOut.data() + (chunkN - xfade),
                        xfade * sizeof(float));
            hasPrevTail = true;
        }

        mOutRing.push(modelOut.data(), chunkN);
    }

    unloadPluginLocked();
}

bool VoiceChangerNeuralBridge::processBlock(const float* monoIn,
                                            float* monoOut,
                                            size_t frames) noexcept {
    if (!mEnabled.load(std::memory_order_acquire) ||
        !mModelReady.load(std::memory_order_acquire)) {
        return false;
    }

    const uint32_t streamSr = mStreamSampleRate.load(std::memory_order_relaxed);
    const uint32_t modelSr = mModelSampleRate.load(std::memory_order_acquire);
    if (streamSr == 0 || modelSr == 0) {
        return false;
    }

    // 1. Push input resampled from streamSr -> modelSr into mInRing (stack-buffered, lock-free).
    const float downStep = static_cast<float>(modelSr) / static_cast<float>(streamSr);
    std::array<float, 256> tmpDown{};
    size_t downCount = 0;
    for (size_t i = 0; i < frames; ++i) {
        const float curr = monoIn[i];
        mDownPhase += downStep;
        while (mDownPhase >= 1.0f) {
            mDownPhase -= 1.0f;
            const float frac = 1.0f - std::clamp(mDownPhase / downStep, 0.0f, 1.0f);
            tmpDown[downCount++] = mDownPrev + (curr - mDownPrev) * frac;
            if (downCount == tmpDown.size()) {
                mInRing.push(tmpDown.data(), downCount);
                downCount = 0;
            }
        }
        mDownPrev = curr;
    }
    if (downCount > 0) {
        mInRing.push(tmpDown.data(), downCount);
    }

    // 2. Check if neural worker has produced enough output frames.
    const float upStep = static_cast<float>(modelSr) / static_cast<float>(streamSr);
    const size_t neededModelSamples =
            static_cast<size_t>(std::ceil(static_cast<float>(frames) * upStep)) + 4;
    if (!mPrimed) {
        // Wait for at least one full block + jitter margin before switching from DSP to Neural.
        if (mOutRing.availableRead() < neededModelSamples * 2) {
            return false;
        }
        mPrimed = true;
    }
    if (mOutRing.availableRead() < neededModelSamples) {
        mPrimed = false;
        mBlendGain = 0.0f;
        return false;
    }

    // 3. Pop & linearly upsample modelSr -> streamSr into monoOut.
    if (!mUpHasCurr) {
        if (mOutRing.pop(&mUpCurr, 1) == 0) {
            return false;
        }
        mUpPrev = mUpCurr;
        mUpHasCurr = true;
    }

    const float blendStep = 1.0f / std::max(1.0f, static_cast<float>(streamSr) * 0.015f);
    for (size_t i = 0; i < frames; ++i) {
        mUpPhase += upStep;
        while (mUpPhase >= 1.0f) {
            mUpPhase -= 1.0f;
            mUpPrev = mUpCurr;
            float nextSample = mUpCurr;
            if (mOutRing.pop(&nextSample, 1) > 0) {
                mUpCurr = nextSample;
            }
        }
        const float interp = mUpPrev + (mUpCurr - mUpPrev) * mUpPhase;
        mBlendGain = std::min(1.0f, mBlendGain + blendStep);
        monoOut[i] = std::clamp(interp * mBlendGain, -1.0f, 1.0f);
    }
    return true;
}

}  // namespace android
