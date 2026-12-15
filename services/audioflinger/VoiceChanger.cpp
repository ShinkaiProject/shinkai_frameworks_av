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

#include "VoiceChanger.h"

#include <algorithm>
#include <cmath>

namespace android {

namespace {

constexpr float kTwoPi = 6.28318530717958647692f;
constexpr float kInt16Scale = 32768.0f;
constexpr float kInvInt16Scale = 1.0f / 32768.0f;
constexpr int32_t kMinMode = static_cast<int32_t>(VoiceChangerMode::ORIGINAL);
constexpr int32_t kMaxMode = static_cast<int32_t>(VoiceChangerMode::CARTOON);

inline float softClip(float x) noexcept {
    if (x > 1.0f || x < -1.0f) {
        return std::tanh(x);
    }
    return x;
}

inline bool isCallAudioSource(audio_source_t source) noexcept {
    return source == AUDIO_SOURCE_VOICE_UPLINK ||
           source == AUDIO_SOURCE_VOICE_DOWNLINK ||
           source == AUDIO_SOURCE_VOICE_CALL;
}

template <typename BiquadT>
void makeHighPass(BiquadT& bq, float sampleRate, float freqHz, float q) noexcept {
    const float clampedFreq = std::clamp(freqHz, 20.0f, sampleRate * 0.45f);
    const float w0 = kTwoPi * clampedFreq / sampleRate;
    const float cosW0 = std::cos(w0);
    const float alpha = std::sin(w0) / (2.0f * q);
    const float a0 = 1.0f + alpha;
    bq.b0 = ((1.0f + cosW0) * 0.5f) / a0;
    bq.b1 = (-(1.0f + cosW0)) / a0;
    bq.b2 = ((1.0f + cosW0) * 0.5f) / a0;
    bq.a1 = (-2.0f * cosW0) / a0;
    bq.a2 = (1.0f - alpha) / a0;
}

template <typename BiquadT>
void makeLowPass(BiquadT& bq, float sampleRate, float freqHz, float q) noexcept {
    const float clampedFreq = std::clamp(freqHz, 20.0f, sampleRate * 0.45f);
    const float w0 = kTwoPi * clampedFreq / sampleRate;
    const float cosW0 = std::cos(w0);
    const float alpha = std::sin(w0) / (2.0f * q);
    const float a0 = 1.0f + alpha;
    bq.b0 = ((1.0f - cosW0) * 0.5f) / a0;
    bq.b1 = (1.0f - cosW0) / a0;
    bq.b2 = ((1.0f - cosW0) * 0.5f) / a0;
    bq.a1 = (-2.0f * cosW0) / a0;
    bq.a2 = (1.0f - alpha) / a0;
}

template <typename BiquadT>
void makePeaking(BiquadT& bq, float sampleRate, float freqHz, float q, float gainDb) noexcept {
    const float clampedFreq = std::clamp(freqHz, 20.0f, sampleRate * 0.45f);
    const float a = std::pow(10.0f, gainDb / 40.0f);
    const float w0 = kTwoPi * clampedFreq / sampleRate;
    const float cosW0 = std::cos(w0);
    const float alpha = std::sin(w0) / (2.0f * q);
    const float a0 = 1.0f + (alpha / a);
    bq.b0 = (1.0f + (alpha * a)) / a0;
    bq.b1 = (-2.0f * cosW0) / a0;
    bq.b2 = (1.0f - (alpha * a)) / a0;
    bq.a1 = (-2.0f * cosW0) / a0;
    bq.a2 = (1.0f - (alpha / a)) / a0;
}

}  // namespace

VoiceChangerManager& VoiceChangerManager::instance() noexcept {
    static VoiceChangerManager sInstance;
    return sInstance;
}

void VoiceChangerManager::setMode(int32_t mode) noexcept {
    const int32_t clamped = std::clamp(mode, kMinMode, kMaxMode);
    mMode.store(clamped, std::memory_order_relaxed);
}

int32_t VoiceChangerManager::getMode() const noexcept {
    return mMode.load(std::memory_order_relaxed);
}

void VoiceChangerManager::setTargetUid(uid_t uid) noexcept {
    mTargetUid.store(uid, std::memory_order_relaxed);
}

uid_t VoiceChangerManager::getTargetUid() const noexcept {
    return mTargetUid.load(std::memory_order_relaxed);
}

void VoiceChangerManager::setPreview(bool active, uid_t uid) noexcept {
    mPreviewUid.store(active ? uid : 0, std::memory_order_relaxed);
    mPreviewActive.store(active, std::memory_order_release);
}

bool VoiceChangerManager::shouldProcess(uid_t clientUid, audio_source_t source) const noexcept {
    if (isCallAudioSource(source)) {
        return false;
    }
    const int32_t mode = mMode.load(std::memory_order_relaxed);
    if (mode <= static_cast<int32_t>(VoiceChangerMode::ORIGINAL)) {
        return false;
    }
    if (mPreviewActive.load(std::memory_order_acquire)) {
        return clientUid == mPreviewUid.load(std::memory_order_relaxed);
    }
    const uid_t targetUid = mTargetUid.load(std::memory_order_relaxed);
    return targetUid != 0 && clientUid == targetUid;
}

VoiceChangerProcessor::VoiceChangerProcessor() noexcept {
    reset();
}

void VoiceChangerProcessor::ChannelState::clear() noexcept {
    delayLine.fill(0.0f);
    combLine.fill(0.0f);
    writePos = 0;
    combWritePos = 0;
    phase = 0.0f;
    lpState = 0.0f;
    hpInputPrev = 0.0f;
    hpOutputPrev = 0.0f;
    ringPhase = 0.0f;
    eq1.reset();
    eq2.reset();
    eq3.reset();
}

void VoiceChangerProcessor::reset() noexcept {
    for (auto& ch : mChannels) {
        ch.clear();
    }
}

void VoiceChangerProcessor::configureFilters(VoiceChangerMode mode,
                                             uint32_t sampleRate) noexcept {
    const float sr = static_cast<float>(sampleRate);
    for (auto& ch : mChannels) {
        ch.eq1.setIdentity();
        ch.eq2.setIdentity();
        ch.eq3.setIdentity();

        switch (mode) {
            case VoiceChangerMode::WOMAN:
                // Natural adult female contour:
                // 1) Remove male chest sub-bass (<155 Hz) while keeping female fundamental (~175-220 Hz).
                // 2) Warm feminine vocal-tract formant boost (~1150 Hz).
                // 3) Smooth upper sibilance (>4.8 kHz) so pitch-shifted speech stays natural.
                makeHighPass(ch.eq1, sr, 155.0f, 0.707f);
                makePeaking(ch.eq2, sr, 1150.0f, 1.1f, 3.5f);
                makeLowPass(ch.eq3, sr, 4800.0f, 0.707f);
                break;

            case VoiceChangerMode::GIRL:
                // Natural young female contour (warmer/fuller than Cartoon, clearer than Woman):
                // 1) Clean low chest boom (<185 Hz) while preserving natural voice body.
                // 2) Youthful formant presence (~1550 Hz).
                // 3) Gentle high-frequency smoothing (>5.5 kHz) to prevent thin/tinny harshness.
                makeHighPass(ch.eq1, sr, 185.0f, 0.707f);
                makePeaking(ch.eq2, sr, 1550.0f, 1.15f, 4.0f);
                makeLowPass(ch.eq3, sr, 5500.0f, 0.707f);
                break;

            case VoiceChangerMode::ROBOT:
                // Deep mechanical/cyborg contour:
                // 1) Boost deep chest/chassis body (~210 Hz).
                // 2) Metallic mid presence (~900 Hz) for intelligibility.
                // 3) Roll off harsh digital highs (>3.6 kHz).
                makePeaking(ch.eq1, sr, 210.0f, 0.9f, 5.5f);
                makePeaking(ch.eq2, sr, 900.0f, 1.2f, 2.5f);
                makeLowPass(ch.eq3, sr, 3600.0f, 0.707f);
                break;

            case VoiceChangerMode::MAN:
                makePeaking(ch.eq1, sr, 180.0f, 0.9f, 4.5f);
                makeLowPass(ch.eq2, sr, 3800.0f, 0.707f);
                break;

            case VoiceChangerMode::CARTOON:
                makeHighPass(ch.eq1, sr, 360.0f, 0.707f);
                makePeaking(ch.eq2, sr, 2200.0f, 1.0f, 3.0f);
                break;

            case VoiceChangerMode::ORIGINAL:
            default:
                break;
        }
    }
}

float VoiceChangerProcessor::processSample(ChannelState& ch,
                                           float input,
                                           VoiceChangerMode mode,
                                           uint32_t sampleRate) noexcept {
    ch.delayLine[ch.writePos] = input;

    float pitchRatio = 1.0f;
    float windowSec = 0.026f;
    switch (mode) {
        case VoiceChangerMode::GIRL:
            pitchRatio = 1.44f;
            windowSec = 0.026f;
            break;
        case VoiceChangerMode::WOMAN:
            pitchRatio = 1.30f;
            windowSec = 0.028f;
            break;
        case VoiceChangerMode::MAN:
            pitchRatio = 0.75f;
            windowSec = 0.030f;
            break;
        case VoiceChangerMode::ROBOT:
            pitchRatio = 0.82f;
            windowSec = 0.028f;
            break;
        case VoiceChangerMode::CARTOON:
            pitchRatio = 1.82f;
            windowSec = 0.022f;
            break;
        case VoiceChangerMode::ORIGINAL:
        default:
            pitchRatio = 1.0f;
            break;
    }

    // Dual-head rotating delay line pitch shifter with C1-smooth Hann crossfade window.
    // Note: Hann(phase) + Hann(phase + 0.5) == 1.0 everywhere, eliminating amplitude modulation
    // and reducing granular flutter compared to triangular windows.
    const float windowLen = std::clamp(
            static_cast<float>(sampleRate) * windowSec, 256.0f, 1800.0f);
    const float phaseStep = (1.0f - pitchRatio) / windowLen;
    ch.phase += phaseStep;
    if (ch.phase >= 1.0f) {
        ch.phase -= 1.0f;
    } else if (ch.phase < 0.0f) {
        ch.phase += 1.0f;
    }

    const float phaseA = ch.phase;
    float phaseB = phaseA + 0.5f;
    if (phaseB >= 1.0f) {
        phaseB -= 1.0f;
    }

    auto readInterp = [&](float delaySamples) noexcept -> float {
        const float fRead = static_cast<float>(ch.writePos) - delaySamples;
        float wrapped = fRead;
        while (wrapped < 0.0f) {
            wrapped += static_cast<float>(kDelayBufferSize);
        }
        const size_t idx0 = static_cast<size_t>(wrapped) & kDelayBufferMask;
        const size_t idx1 = (idx0 + 1) & kDelayBufferMask;
        const float frac = wrapped - std::floor(wrapped);
        return ch.delayLine[idx0] + (ch.delayLine[idx1] - ch.delayLine[idx0]) * frac;
    };

    const float sampleA = readInterp(phaseA * windowLen);
    const float sampleB = readInterp(phaseB * windowLen);
    const float weightA = 0.5f * (1.0f - std::cos(kTwoPi * phaseA));
    const float weightB = 1.0f - weightA;
    float output = (sampleA * weightA) + (sampleB * weightB);

    if (mode == VoiceChangerMode::ROBOT) {
        // Deep cyborg/robot modulation on top of the lowered 0.82x pitch:
        // 48 Hz + 96 Hz sub-harmonic carrier + 10.5 ms deep metallic comb resonator.
        const float ringInc = 48.0f / static_cast<float>(sampleRate);
        ch.ringPhase += ringInc;
        if (ch.ringPhase >= 1.0f) {
            ch.ringPhase -= 1.0f;
        }
        const float carrier = (0.72f * std::sin(kTwoPi * ch.ringPhase)) +
                              (0.28f * std::sin(2.0f * kTwoPi * ch.ringPhase));

        const size_t combDelay = std::clamp<size_t>(
                static_cast<size_t>(sampleRate * 0.0105f), 48, kDelayBufferSize - 2);
        const size_t readIdx = (ch.combWritePos + kDelayBufferSize - combDelay) & kDelayBufferMask;
        const float delayed = ch.combLine[readIdx];

        const float ringMod = (output * 0.22f) + (output * carrier * 1.05f);
        const float combOut = ringMod + (delayed * 0.68f);
        ch.combLine[ch.combWritePos] = std::clamp(ringMod + (delayed * 0.62f), -1.0f, 1.0f);
        ch.combWritePos = (ch.combWritePos + 1) & kDelayBufferMask;

        // Subtle quantization for synthetic texture, then deep body EQ.
        constexpr float kQuantLevels = 28.0f;
        const float quantized = std::round(combOut * kQuantLevels) / kQuantLevels;
        output = (combOut * 0.72f) + (quantized * 0.28f);
        output = ch.eq3.process(ch.eq2.process(ch.eq1.process(output))) * 0.92f;
    } else if (mode == VoiceChangerMode::WOMAN || mode == VoiceChangerMode::GIRL) {
        // Natural female vocal formant & warmth shaping.
        output = ch.eq3.process(ch.eq2.process(ch.eq1.process(output))) * 1.12f;
    } else if (mode == VoiceChangerMode::MAN) {
        output = ch.eq2.process(ch.eq1.process(output)) * 1.10f;
    } else if (mode == VoiceChangerMode::CARTOON) {
        output = ch.eq2.process(ch.eq1.process(output)) * 1.18f;
    }

    output = softClip(output);
    ch.writePos = (ch.writePos + 1) & kDelayBufferMask;
    return output;
}

void VoiceChangerProcessor::process(void* buffer,
                                    size_t frames,
                                    audio_format_t format,
                                    uint32_t channelCount,
                                    uint32_t sampleRate,
                                    int32_t mode) noexcept {
    if (buffer == nullptr || frames == 0 || channelCount == 0 || sampleRate == 0) {
        return;
    }
    if (mode <= static_cast<int32_t>(VoiceChangerMode::ORIGINAL) || mode > kMaxMode) {
        return;
    }
    if (channelCount > kMaxChannels) {
        return;
    }

    if (mode != mLastMode || sampleRate != mLastSampleRate) {
        reset();
        mLastMode = mode;
        mLastSampleRate = sampleRate;
        configureFilters(static_cast<VoiceChangerMode>(mode), sampleRate);
        // 8 ms fade-in ramp to eliminate clicks when switching presets mid-stream.
        mFadeInTotal = std::max<size_t>(1, sampleRate / 125);
        mFadeInSamples = 0;
    }

    const auto preset = static_cast<VoiceChangerMode>(mode);

    if (format == AUDIO_FORMAT_PCM_16_BIT) {
        auto* samples = static_cast<int16_t*>(buffer);
        for (size_t i = 0; i < frames; ++i) {
            float fadeGain = 1.0f;
            if (mFadeInSamples < mFadeInTotal) {
                fadeGain = static_cast<float>(mFadeInSamples) / static_cast<float>(mFadeInTotal);
                ++mFadeInSamples;
            }
            for (uint32_t c = 0; c < channelCount; ++c) {
                const size_t idx = (i * channelCount) + c;
                const float inSample = static_cast<float>(samples[idx]) * kInvInt16Scale;
                const float outSample =
                        processSample(mChannels[c], inSample, preset, sampleRate) * fadeGain;
                const float scaled = std::clamp(outSample * kInt16Scale, -32768.0f, 32767.0f);
                samples[idx] = static_cast<int16_t>(scaled);
            }
        }
    } else if (format == AUDIO_FORMAT_PCM_FLOAT) {
        auto* samples = static_cast<float*>(buffer);
        for (size_t i = 0; i < frames; ++i) {
            float fadeGain = 1.0f;
            if (mFadeInSamples < mFadeInTotal) {
                fadeGain = static_cast<float>(mFadeInSamples) / static_cast<float>(mFadeInTotal);
                ++mFadeInSamples;
            }
            for (uint32_t c = 0; c < channelCount; ++c) {
                const size_t idx = (i * channelCount) + c;
                samples[idx] =
                        processSample(mChannels[c], samples[idx], preset, sampleRate) * fadeGain;
            }
        }
    }
}

}  // namespace android
