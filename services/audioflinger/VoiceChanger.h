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

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <sys/types.h>

#include <system/audio.h>

namespace android {

enum class VoiceChangerMode : int32_t {
    ORIGINAL = 0,
    GIRL = 1,
    WOMAN = 2,
    MAN = 3,
    ROBOT = 4,
    CARTOON = 5,
};

/**
 * Lock-free global state for GameSpace voice changer parameters, updated from
 * AudioFlinger::setParameters() and queried on RecordThread::threadLoop().
 */
class VoiceChangerManager {
public:
    static VoiceChangerManager& instance() noexcept;

    void setMode(int32_t mode) noexcept;
    int32_t getMode() const noexcept;

    /**
     * Maps MIUI Security / MiSound preset names ("original", "loli", "lady",
     * "men", "robot", "cartoon") to VoiceChangerMode integer IDs.
     * Returns -1 if the name is unrecognized.
     */
    static int32_t modeFromMiSoundName(const char* name) noexcept;

    void setTargetUid(uid_t uid) noexcept;
    uid_t getTargetUid() const noexcept;

    void setPreview(bool active, uid_t uid) noexcept;

    /**
     * Returns true if capture buffers for the given client UID and audio source
     * should be processed by the voice changer.
     */
    bool shouldProcess(uid_t clientUid, audio_source_t source) const noexcept;

private:
    VoiceChangerManager() = default;

    std::atomic<int32_t> mMode{0};
    std::atomic<uid_t> mTargetUid{0};
    std::atomic<bool> mPreviewActive{false};
    std::atomic<uid_t> mPreviewUid{0};
};

/**
 * Real-time, allocation-free voice changer DSP processor owned by each RecordThread.
 * Supports mono and stereo PCM_16_BIT and PCM_FLOAT streams.
 */
class VoiceChangerProcessor {
public:
    VoiceChangerProcessor() noexcept;

    void reset() noexcept;

    void process(void* buffer,
                 size_t frames,
                 audio_format_t format,
                 uint32_t channelCount,
                 uint32_t sampleRate,
                 int32_t mode) noexcept;

private:
    static constexpr size_t kMaxChannels = 2;
    static constexpr size_t kDelayBufferSize = 4096;
    static constexpr size_t kDelayBufferMask = kDelayBufferSize - 1;
    static constexpr size_t kCombBufferSize = 1024;
    static constexpr size_t kCombBufferMask = kCombBufferSize - 1;
    static constexpr size_t kPitchBufSize = 256;
    static constexpr size_t kPitchHopSize = 128;

    struct Biquad {
        float b0 = 1.0f;
        float b1 = 0.0f;
        float b2 = 0.0f;
        float a1 = 0.0f;
        float a2 = 0.0f;
        float z1 = 0.0f;
        float z2 = 0.0f;

        void reset() noexcept {
            z1 = 0.0f;
            z2 = 0.0f;
        }

        void setIdentity() noexcept {
            b0 = 1.0f;
            b1 = 0.0f;
            b2 = 0.0f;
            a1 = 0.0f;
            a2 = 0.0f;
        }

        inline float process(float x) noexcept {
            const float y = (b0 * x) + z1;
            z1 = (b1 * x) - (a1 * y) + z2;
            z2 = (b2 * x) - (a2 * y);
            return y;
        }
    };

    struct ChannelState {
        std::array<float, kDelayBufferSize> delayLine{};
        std::array<float, kCombBufferSize> combLine{};
        size_t writePos = 0;
        size_t combWritePos = 0;
        float phase = 0.0f;
        float ringPhase = 0.0f;
        Biquad preHp{};
        Biquad eq1{};
        Biquad eq2{};
        Biquad eq3{};
        Biquad eq4{};
        Biquad eq5{};
        Biquad eq6{};

        void clear() noexcept;
    };

    void configureFilters(VoiceChangerMode mode, uint32_t sampleRate) noexcept;
    void updateCachedParams(VoiceChangerMode mode, uint32_t sampleRate) noexcept;
    void updatePitchTracker(float monoSample, VoiceChangerMode mode, uint32_t sampleRate) noexcept;
    float targetPitchRatio(VoiceChangerMode mode) const noexcept;

    inline float processSample(ChannelState& ch,
                               float input,
                               VoiceChangerMode mode,
                               float phaseStep) noexcept;

    std::array<ChannelState, kMaxChannels> mChannels{};
    std::array<float, kPitchBufSize> mPitchBuf{};
    size_t mPitchWritePos = 0;
    size_t mPitchSamplesSinceUpdate = 0;
    uint32_t mDecim = 1;
    float mInvDecim = 1.0f;
    float mEffSr = 8000.0f;
    size_t mMinTau = 26;
    size_t mMaxTau = 94;
    uint32_t mDecimCounter = 0;
    float mDecimAccum = 0.0f;
    float mSpeakerF0Hz = 135.0f;
    float mTargetPitchRatio = 1.0f;
    float mSmoothedPitchRatio = 1.0f;
    float mPitchSmoothCoeff = 0.00035f;
    float mWindowLen = 1200.0f;
    float mInvWindowLen = 1.0f / 1200.0f;
    float mRingInc = 48.0f / 48000.0f;
    size_t mCombDelay = 504;
    int32_t mLastMode = 0;
    uint32_t mLastSampleRate = 0;
    size_t mFadeInSamples = 0;
    size_t mFadeInTotal = 0;
    float mInvFadeInTotal = 1.0f;
};

}  // namespace android
