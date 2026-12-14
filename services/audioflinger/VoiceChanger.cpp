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
    if (mPreviewActive.load(std::memory_order_acquire) &&
        clientUid == mPreviewUid.load(std::memory_order_relaxed)) {
        return true;
    }
    const uid_t targetUid = mTargetUid.load(std::memory_order_relaxed);
    return targetUid != 0 && clientUid == targetUid;
}

VoiceChangerProcessor::VoiceChangerProcessor() noexcept {
    reset();
}

void VoiceChangerProcessor::ChannelState::clear() noexcept {
    delayLine.fill(0.0f);
    writePos = 0;
    phase = 0.0f;
    lpState = 0.0f;
    hpInputPrev = 0.0f;
    hpOutputPrev = 0.0f;
    ringPhase = 0.0f;
    combState = 0.0f;
}

void VoiceChangerProcessor::reset() noexcept {
    for (auto& ch : mChannels) {
        ch.clear();
    }
}

float VoiceChangerProcessor::processSample(ChannelState& ch,
                                           float input,
                                           VoiceChangerMode mode,
                                           uint32_t sampleRate) noexcept {
    ch.delayLine[ch.writePos] = input;

    float output = input;

    if (mode == VoiceChangerMode::ROBOT) {
        // Classic robotic/cyborg voice: wet dual-harmonic ring modulation +
        // strong metallic comb resonator (~7.5 ms) + light bit quantization.
        const float ringInc = 68.0f / static_cast<float>(sampleRate);
        ch.ringPhase += ringInc;
        if (ch.ringPhase >= 1.0f) {
            ch.ringPhase -= 1.0f;
        }
        const float carrier = (0.70f * std::sin(kTwoPi * ch.ringPhase)) +
                              (0.30f * std::sin(2.0f * kTwoPi * ch.ringPhase));

        const size_t combDelay = std::clamp<size_t>(
                static_cast<size_t>(sampleRate * 0.0075f), 32, kDelayBufferSize - 2);
        const size_t readIdx = (ch.writePos + kDelayBufferSize - combDelay) & kDelayBufferMask;
        const float delayed = ch.delayLine[readIdx];

        // High-pass slightly to keep robotic consonants crisp.
        const float hpAlpha = 1.0f / (1.0f + (kTwoPi * 180.0f / static_cast<float>(sampleRate)));
        const float hpIn = hpAlpha * (ch.hpOutputPrev + input - ch.hpInputPrev);
        ch.hpInputPrev = input;
        ch.hpOutputPrev = hpIn;

        const float ringMod = (hpIn * 0.12f) + (hpIn * carrier * 1.15f);
        const float combOut = ringMod + (delayed * 0.72f);
        ch.delayLine[ch.writePos] = std::clamp(ringMod + (delayed * 0.68f), -1.0f, 1.0f);

        // Subtle 5-bit-like quantization for digital/synthetic texture.
        constexpr float kQuantLevels = 24.0f;
        const float quantized = std::round(combOut * kQuantLevels) / kQuantLevels;
        output = softClip((combOut * 0.65f) + (quantized * 0.35f));
    } else {
        float pitchRatio = 1.0f;
        switch (mode) {
            case VoiceChangerMode::GIRL:
                pitchRatio = 1.58f;
                break;
            case VoiceChangerMode::WOMAN:
                pitchRatio = 1.38f;
                break;
            case VoiceChangerMode::MAN:
                pitchRatio = 0.75f;
                break;
            case VoiceChangerMode::CARTOON:
                pitchRatio = 1.82f;
                break;
            case VoiceChangerMode::ORIGINAL:
            case VoiceChangerMode::ROBOT:
            default:
                pitchRatio = 1.0f;
                break;
        }

        // Dual-head rotating delay line pitch shifter with triangular crossfade window.
        // Window length ~24 ms balances speech pitch accuracy and low latency.
        const float windowLen = std::clamp(
                static_cast<float>(sampleRate) * 0.024f, 256.0f, 1536.0f);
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

        // Complementary triangular envelopes: weightA + weightB == 1.0 everywhere.
        const float weightA = 1.0f - std::fabs(2.0f * phaseA - 1.0f);
        const float weightB = 1.0f - weightA;
        output = (sampleA * weightA) + (sampleB * weightB);

        // Sample-rate-aware tone/formant shaping per preset.
        if (mode == VoiceChangerMode::MAN) {
            // Low-pass warmth for deeper male voice.
            const float lpCoeff = std::clamp(
                    (kTwoPi * 900.0f) / static_cast<float>(sampleRate), 0.05f, 0.55f);
            ch.lpState += lpCoeff * (output - ch.lpState);
            output = (output * 0.55f) + (ch.lpState * 0.60f);
        } else if (mode == VoiceChangerMode::WOMAN) {
            // Cut male chest resonance (~240 Hz HPF) and add light vocal brightness.
            const float hpAlpha = 1.0f / (1.0f + (kTwoPi * 240.0f / static_cast<float>(sampleRate)));
            const float hp = hpAlpha * (ch.hpOutputPrev + output - ch.hpInputPrev);
            ch.hpInputPrev = output;
            ch.hpOutputPrev = hp;
            output = hp * 1.15f;
        } else if (mode == VoiceChangerMode::GIRL || mode == VoiceChangerMode::CARTOON) {
            // Stronger bass cut (~340 Hz HPF) + crisp upper-mid presence for youthful/cartoon tone.
            const float cutoff = (mode == VoiceChangerMode::CARTOON) ? 420.0f : 340.0f;
            const float hpAlpha = 1.0f / (1.0f + (kTwoPi * cutoff / static_cast<float>(sampleRate)));
            const float hp = hpAlpha * (ch.hpOutputPrev + output - ch.hpInputPrev);
            ch.hpInputPrev = output;
            ch.hpOutputPrev = hp;
            // Gentle pre-emphasis for brighter timbre.
            const float bright = hp - (0.30f * ch.lpState);
            ch.lpState = hp;
            output = bright * 1.25f;
        }

        output = softClip(output);
    }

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
    }

    const auto preset = static_cast<VoiceChangerMode>(mode);

    if (format == AUDIO_FORMAT_PCM_16_BIT) {
        auto* samples = static_cast<int16_t*>(buffer);
        for (size_t i = 0; i < frames; ++i) {
            for (uint32_t c = 0; c < channelCount; ++c) {
                const size_t idx = (i * channelCount) + c;
                const float inSample = static_cast<float>(samples[idx]) * kInvInt16Scale;
                const float outSample = processSample(mChannels[c], inSample, preset, sampleRate);
                const float scaled = std::clamp(outSample * kInt16Scale, -32768.0f, 32767.0f);
                samples[idx] = static_cast<int16_t>(scaled);
            }
        }
    } else if (format == AUDIO_FORMAT_PCM_FLOAT) {
        auto* samples = static_cast<float*>(buffer);
        for (size_t i = 0; i < frames; ++i) {
            for (uint32_t c = 0; c < channelCount; ++c) {
                const size_t idx = (i * channelCount) + c;
                samples[idx] = processSample(mChannels[c], samples[idx], preset, sampleRate);
            }
        }
    }
}

}  // namespace android
