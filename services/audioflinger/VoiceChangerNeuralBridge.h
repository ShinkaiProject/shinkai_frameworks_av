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

#include "VoiceChangerNeuralApi.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <thread>
#include <vector>

namespace android {

/**
 * Lock-free Single-Producer Single-Consumer float ring buffer used between
 * AudioFlinger's real-time RecordThread and the background Neural VC worker.
 */
template <size_t CapacityPow2>
class SpscFloatRing {
    static_assert((CapacityPow2 & (CapacityPow2 - 1)) == 0, "Capacity must be power of 2");

public:
    void clear() noexcept {
        mRead.store(0, std::memory_order_relaxed);
        mWrite.store(0, std::memory_order_relaxed);
    }

    size_t availableRead() const noexcept {
        const size_t w = mWrite.load(std::memory_order_acquire);
        const size_t r = mRead.load(std::memory_order_relaxed);
        return (w - r) & kMask;
    }

    size_t availableWrite() const noexcept {
        return kMask - availableRead();
    }

    size_t push(const float* src, size_t count) noexcept {
        const size_t avail = availableWrite();
        const size_t n = (count < avail) ? count : avail;
        size_t w = mWrite.load(std::memory_order_relaxed);
        for (size_t i = 0; i < n; ++i) {
            mBuf[w] = src[i];
            w = (w + 1) & kMask;
        }
        mWrite.store(w, std::memory_order_release);
        return n;
    }

    size_t pop(float* dst, size_t count) noexcept {
        const size_t avail = availableRead();
        const size_t n = (count < avail) ? count : avail;
        size_t r = mRead.load(std::memory_order_relaxed);
        for (size_t i = 0; i < n; ++i) {
            dst[i] = mBuf[r];
            r = (r + 1) & kMask;
        }
        mRead.store(r, std::memory_order_release);
        return n;
    }

    void drop(size_t count) noexcept {
        const size_t avail = availableRead();
        const size_t n = (count < avail) ? count : avail;
        const size_t r = (mRead.load(std::memory_order_relaxed) + n) & kMask;
        mRead.store(r, std::memory_order_release);
    }

private:
    static constexpr size_t kMask = CapacityPow2 - 1;
    std::array<float, CapacityPow2> mBuf{};
    std::atomic<size_t> mRead{0};
    std::atomic<size_t> mWrite{0};
};

/**
 * Non-blocking bridge from RecordThread::threadLoop() to an optional dynamically
 * loaded Neural Voice Conversion plugin (libvoicechanger_neural.so).
 *
 * Real-time contract:
 * - processBlock() NEVER allocates, NEVER locks a mutex, and NEVER blocks on ML inference.
 * - If the plugin or target speaker model (af_heart.onnx / jf_alpha.onnx) is unavailable
 *   or if the worker has not yet produced enough converted frames, processBlock() returns
 *   false so VoiceChangerProcessor seamlessly uses the calibrated DSP fallback.
 */
class VoiceChangerNeuralBridge {
public:
    VoiceChangerNeuralBridge() noexcept;
    ~VoiceChangerNeuralBridge();

    VoiceChangerNeuralBridge(const VoiceChangerNeuralBridge&) = delete;
    VoiceChangerNeuralBridge& operator=(const VoiceChangerNeuralBridge&) = delete;

    /**
     * Request activation for a given mode (1 = GIRL/jf_alpha, 2 = WOMAN/af_heart)
     * and stream sample rate. Safe to call from RecordThread on mode change; actual
     * dlopen() / model loading happens asynchronously on the worker thread.
     */
    void configure(int32_t mode, uint32_t streamSampleRate, bool enabled) noexcept;

    /**
     * Stop worker and reset rings (called on reset / teardown).
     */
    void stop() noexcept;

    /**
     * Non-blocking real-time entry point called from VoiceChangerProcessor::process().
     * Feeds monoIn[frames] to the neural worker and, if converted audio is ready,
     * writes monoOut[frames] and returns true. Otherwise returns false (use DSP fallback).
     */
    bool processBlock(const float* monoIn, float* monoOut, size_t frames) noexcept;

    /**
     * Returns true once the neural plugin and target speaker model are loaded and ready.
     */
    bool isModelReady() const noexcept {
        return mModelReady.load(std::memory_order_acquire);
    }

    /**
     * Override plugin library path and model directory (useful for testing or custom ROM paths).
     */
    static void setSearchPaths(const char* pluginPath, const char* modelDir) noexcept;

private:
    static constexpr size_t kRingCapacity = 32768;  // ~2.0s @ 16 kHz

    void ensureWorkerStarted() noexcept;
    void workerLoop();
    bool loadPluginLocked();
    void unloadPluginLocked();
    bool loadModelForMode(int32_t mode);

    SpscFloatRing<kRingCapacity> mInRing;
    SpscFloatRing<kRingCapacity> mOutRing;

    std::atomic<bool> mEnabled{false};
    std::atomic<int32_t> mRequestedMode{0};
    std::atomic<uint32_t> mStreamSampleRate{48000};
    std::atomic<uint32_t> mModelSampleRate{16000};
    std::atomic<uint32_t> mConfigEpoch{0};
    std::atomic<bool> mModelReady{false};
    std::atomic<bool> mStopWorker{false};
    std::atomic<bool> mWorkerStarted{false};

    // Real-time thread resampler state (only touched by RecordThread).
    float mDownPhase = 0.0f;
    float mDownPrev = 0.0f;
    float mUpPhase = 0.0f;
    float mUpPrev = 0.0f;
    float mUpCurr = 0.0f;
    bool mUpHasCurr = false;
    bool mPrimed = false;
    float mBlendGain = 0.0f;

    // Worker-only plugin handles.
    void* mDlHandle = nullptr;
    vc_neural_create_fn mFnCreate = nullptr;
    vc_neural_destroy_fn mFnDestroy = nullptr;
    vc_neural_load_model_fn mFnLoadModel = nullptr;
    vc_neural_process_fn mFnProcess = nullptr;
    vc_neural_reset_fn mFnReset = nullptr;
    VcNeuralContext* mNeuralCtx = nullptr;
    VcNeuralConfig mNeuralConfig{16000, 2560, 1280, 320};
    int32_t mLoadedMode = 0;

    std::thread mWorkerThread;
};

}  // namespace android
