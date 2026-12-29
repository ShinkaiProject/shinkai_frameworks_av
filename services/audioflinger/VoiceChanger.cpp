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
#include <cstring>

namespace android {

namespace {

constexpr float kTwoPi = 6.28318530717958647692f;
constexpr float kInt16Scale = 32768.0f;
constexpr float kInvInt16Scale = 1.0f / 32768.0f;
constexpr int32_t kMinMode = static_cast<int32_t>(VoiceChangerMode::ORIGINAL);
constexpr int32_t kMaxMode = static_cast<int32_t>(VoiceChangerMode::CARTOON);
constexpr size_t kLutSize = 256;

struct TrigLut {
    std::array<float, kLutSize + 1> hann{};
    std::array<float, kLutSize + 1> sine{};

    TrigLut() noexcept {
        for (size_t i = 0; i <= kLutSize; ++i) {
            const float angle = kTwoPi * (static_cast<float>(i) / static_cast<float>(kLutSize));
            hann[i] = 0.5f * (1.0f - std::cos(angle));
            sine[i] = std::sin(angle);
        }
    }
};

inline const TrigLut& trigLut() noexcept {
    static const TrigLut kLut;
    return kLut;
}

inline float lookupHann(float phase01) noexcept {
    const float pos = phase01 * static_cast<float>(kLutSize);
    const size_t idx = static_cast<size_t>(pos) & (kLutSize - 1);
    const float frac = pos - static_cast<float>(static_cast<size_t>(pos));
    const auto& tbl = trigLut().hann;
    return tbl[idx] + (tbl[idx + 1] - tbl[idx]) * frac;
}

inline float lookupSine(float phase01) noexcept {
    const float pos = phase01 * static_cast<float>(kLutSize);
    const size_t idx = static_cast<size_t>(pos) & (kLutSize - 1);
    const float frac = pos - static_cast<float>(static_cast<size_t>(pos));
    const auto& tbl = trigLut().sine;
    return tbl[idx] + (tbl[idx + 1] - tbl[idx]) * frac;
}

// C1-smooth rational soft clipper: transparent for |x| <= 0.8, strictly bounded in (-1, 1).
inline float softClip(float x) noexcept {
    const float ax = std::abs(x);
    if (ax <= 0.8f) {
        return x;
    }
    const float excess = ax - 0.8f;
    const float compressed = 0.8f + (0.2f * excess) / (0.2f + excess);
    return (x >= 0.0f) ? compressed : -compressed;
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

template <typename BiquadT>
void makeHighShelf(BiquadT& bq, float sampleRate, float freqHz, float q, float gainDb) noexcept {
    const float clampedFreq = std::clamp(freqHz, 20.0f, sampleRate * 0.45f);
    const float a = std::pow(10.0f, gainDb / 40.0f);
    const float w0 = kTwoPi * clampedFreq / sampleRate;
    const float cosW0 = std::cos(w0);
    const float sinW0 = std::sin(w0);
    const float alpha = sinW0 / (2.0f * q);
    const float twoSqrtAAlpha = 2.0f * std::sqrt(a) * alpha;
    const float a0 = (a + 1.0f) - ((a - 1.0f) * cosW0) + twoSqrtAAlpha;
    bq.b0 = (a * ((a + 1.0f) + ((a - 1.0f) * cosW0) + twoSqrtAAlpha)) / a0;
    bq.b1 = (-2.0f * a * ((a - 1.0f) + ((a + 1.0f) * cosW0))) / a0;
    bq.b2 = (a * ((a + 1.0f) + ((a - 1.0f) * cosW0) - twoSqrtAAlpha)) / a0;
    bq.a1 = (2.0f * ((a - 1.0f) - ((a + 1.0f) * cosW0))) / a0;
    bq.a2 = ((a + 1.0f) - ((a - 1.0f) * cosW0) - twoSqrtAAlpha) / a0;
}

// Target acoustic profiles extracted from reference clips:
// - WOMAN (af_heart): median F0 ~208 Hz, F1 ~562 Hz, F2 ~2188 Hz, F3 ~3250 Hz, airy 6.5-10 kHz.
// - GIRL  (jf_alpha): median F0 ~284 Hz, F1 ~531 Hz, F2 ~1812 Hz, F3 ~3406 Hz, clean <6.8 kHz.
constexpr float kAfHeartTargetF0Hz = 208.0f;
constexpr float kJfAlphaTargetF0Hz = 286.0f;
constexpr float kDefaultSpeakerF0Hz = 135.0f;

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

int32_t VoiceChangerManager::modeFromMiSoundName(const char* name) noexcept {
    if (name == nullptr) {
        return -1;
    }
    if (std::strcmp(name, "original") == 0) {
        return static_cast<int32_t>(VoiceChangerMode::ORIGINAL);
    }
    if (std::strcmp(name, "loli") == 0) {
        return static_cast<int32_t>(VoiceChangerMode::GIRL);
    }
    if (std::strcmp(name, "lady") == 0) {
        return static_cast<int32_t>(VoiceChangerMode::WOMAN);
    }
    if (std::strcmp(name, "men") == 0) {
        return static_cast<int32_t>(VoiceChangerMode::MAN);
    }
    if (std::strcmp(name, "robot") == 0) {
        return static_cast<int32_t>(VoiceChangerMode::ROBOT);
    }
    if (std::strcmp(name, "cartoon") == 0) {
        return static_cast<int32_t>(VoiceChangerMode::CARTOON);
    }
    return -1;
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
    ringPhase = 0.0f;
    preHp.reset();
    eq1.reset();
    eq2.reset();
    eq3.reset();
    eq4.reset();
    eq5.reset();
    eq6.reset();
}

void VoiceChangerProcessor::reset() noexcept {
    for (auto& ch : mChannels) {
        ch.clear();
    }
    mPitchBuf.fill(0.0f);
    mPitchWritePos = 0;
    mPitchSamplesSinceUpdate = 0;
    mDecimCounter = 0;
    mDecimAccum = 0.0f;
    mSpeakerF0Hz = kDefaultSpeakerF0Hz;
}

void VoiceChangerProcessor::configureFilters(VoiceChangerMode mode,
                                             uint32_t sampleRate) noexcept {
    const float sr = static_cast<float>(sampleRate);
    for (auto& ch : mChannels) {
        ch.preHp.setIdentity();
        ch.eq1.setIdentity();
        ch.eq2.setIdentity();
        ch.eq3.setIdentity();
        ch.eq4.setIdentity();
        ch.eq5.setIdentity();
        ch.eq6.setIdentity();

        // Remove sub-85 Hz rumble before pitch shifting so low noise does not shift into mud.
        makeHighPass(ch.preHp, sr, 85.0f, 0.707f);

        switch (mode) {
            case VoiceChangerMode::WOMAN:
                // Calibrated to af_heart reference profile (median F0 ~208 Hz):
                // 1) Clean sub-fundamental male chest energy (<155 Hz; af_heart p10 F0 is ~170 Hz).
                // 2) Warm F1 / lower-mid vocal body (~480 Hz) so shifted voice stays full & natural.
                // 3) Attenuate pitch-shifted male F1 nasality (~950 Hz).
                // 4) Adult female F2 vocal-tract presence (~2180 Hz; af_heart median F2 = 2188 Hz).
                // 5) Signature silky airy high-shelf (~6.8 kHz; af_heart 6.3-10 kHz air lift).
                // 6) Smooth upper rolloff (>10.5 kHz) to prevent harshness/aliasing.
                makeHighPass(ch.eq1, sr, 155.0f, 0.707f);
                makePeaking(ch.eq2, sr, 480.0f, 0.95f, 2.5f);
                makePeaking(ch.eq3, sr, 950.0f, 1.15f, -3.2f);
                makePeaking(ch.eq4, sr, 2180.0f, 1.30f, 2.5f);
                makeHighShelf(ch.eq5, sr, 6800.0f, 0.707f, 2.5f);
                makeLowPass(ch.eq6, sr, 10500.0f, 0.707f);
                break;

            case VoiceChangerMode::GIRL:
                // Calibrated to jf_alpha reference profile (median F0 ~284 Hz):
                // 1) Steep low cut (<210 Hz; jf_alpha is -23 dB below 160 Hz and -7 dB at 160-250 Hz).
                // 2) Bright youthful F0/F1 vowel core (~460 Hz; jf_alpha peak energy 250-630 Hz).
                // 3) Cut pitch-shifted male F1/nasal excess (~1350 Hz).
                // 4) Youthful F2 articulation (~1820 Hz; jf_alpha median F2 = 1812 Hz).
                // 5) Crisp youthful F3 clarity (~3400 Hz; jf_alpha median F3 = 3406 Hz).
                // 6) Clean non-sibilant rolloff (>8.2 kHz) preserving jf_alpha's upper clarity.
                makeHighPass(ch.eq1, sr, 210.0f, 0.78f);
                makePeaking(ch.eq2, sr, 460.0f, 0.90f, 3.8f);
                makePeaking(ch.eq3, sr, 1350.0f, 0.95f, -4.5f);
                makePeaking(ch.eq4, sr, 1820.0f, 1.40f, 2.2f);
                makePeaking(ch.eq5, sr, 3400.0f, 1.30f, 2.0f);
                makeLowPass(ch.eq6, sr, 8200.0f, 0.707f);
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

void VoiceChangerProcessor::updateCachedParams(VoiceChangerMode mode,
                                               uint32_t sampleRate) noexcept {
    const float sr = static_cast<float>(sampleRate);
    float windowSec = 0.026f;
    switch (mode) {
        case VoiceChangerMode::GIRL:
            windowSec = 0.023f;
            break;
        case VoiceChangerMode::WOMAN:
            windowSec = 0.027f;
            break;
        case VoiceChangerMode::MAN:
            windowSec = 0.030f;
            break;
        case VoiceChangerMode::ROBOT:
            windowSec = 0.028f;
            break;
        case VoiceChangerMode::CARTOON:
            windowSec = 0.022f;
            break;
        case VoiceChangerMode::ORIGINAL:
        default:
            break;
    }

    float windowLen = std::clamp(sr * windowSec, 256.0f, 1800.0f);
    if ((mode == VoiceChangerMode::WOMAN || mode == VoiceChangerMode::GIRL) &&
        mSpeakerF0Hz >= 80.0f) {
        const float periodSamples = sr / mSpeakerF0Hz;
        const float desiredHalf = 0.5f * windowLen;
        const float numPeriods = std::max(1.0f, std::round(desiredHalf / periodSamples));
        windowLen = std::clamp(2.0f * numPeriods * periodSamples, 256.0f, 2048.0f);
    }

    mWindowLen = windowLen;
    mInvWindowLen = 1.0f / windowLen;
    mTargetPitchRatio = targetPitchRatio(mode);
}

void VoiceChangerProcessor::updatePitchTracker(float monoSample,
                                               VoiceChangerMode mode,
                                               uint32_t sampleRate) noexcept {
    // Decimate to ~8 kHz for low-CPU YIN pitch tracking (~16 ms hop).
    mDecimAccum += monoSample;
    ++mDecimCounter;
    if (mDecimCounter < mDecim) {
        return;
    }
    const float decimSample = mDecimAccum * mInvDecim;
    mDecimAccum = 0.0f;
    mDecimCounter = 0;

    mPitchBuf[mPitchWritePos] = decimSample;
    mPitchWritePos = (mPitchWritePos + 1) & (kPitchBufSize - 1);
    ++mPitchSamplesSinceUpdate;
    if (mPitchSamplesSinceUpdate < kPitchHopSize) {
        return;
    }
    mPitchSamplesSinceUpdate = 0;

    // Linearize the 256-sample ring buffer on the stack (no heap allocation).
    std::array<float, kPitchBufSize> frame{};
    float energy = 0.0f;
    for (size_t i = 0; i < kPitchBufSize; ++i) {
        const float s = mPitchBuf[(mPitchWritePos + i) & (kPitchBufSize - 1)];
        frame[i] = s;
        energy += s * s;
    }
    // rms < 0.025 <=> energy < 0.025^2 * 256 = 0.16f (avoids std::sqrt on silence).
    if (energy < (0.025f * 0.025f * static_cast<float>(kPitchBufSize))) {
        return;
    }

    // Search speaker F0 in [85 Hz, 300 Hz] using YIN cumulative mean normalized difference.
    const size_t minTau = mMinTau;
    const size_t maxTau = mMaxTau;
    const size_t corrLen = kPitchBufSize - maxTau;

    float runningSum = 0.0f;
    size_t bestTau = 0;
    float bestCmnd = 1.0f;
    float prevCmnd = 1.0f;
    float prevPrevCmnd = 1.0f;

    for (size_t tau = 1; tau <= maxTau; ++tau) {
        float diffSum = 0.0f;
        for (size_t i = 0; i < corrLen; ++i) {
            const float d = frame[i] - frame[i + tau];
            diffSum += d * d;
        }
        runningSum += diffSum;
        const float cmnd =
                (runningSum > 1e-9f) ? (diffSum * static_cast<float>(tau) / runningSum) : 1.0f;

        if (tau >= minTau) {
            if (cmnd < bestCmnd) {
                bestCmnd = cmnd;
                bestTau = tau;
            }
            // First local minimum below 0.16 threshold avoids octave errors.
            if (tau > minTau + 1 && prevCmnd < 0.16f &&
                prevCmnd <= prevPrevCmnd && prevCmnd <= cmnd) {
                bestTau = tau - 1;
                bestCmnd = prevCmnd;
                break;
            }
        }
        prevPrevCmnd = prevCmnd;
        prevCmnd = cmnd;
    }

    if (bestTau >= minTau && bestCmnd < 0.20f) {
        const float detectedF0 = mEffSr / static_cast<float>(bestTau);
        if (detectedF0 >= 85.0f && detectedF0 <= 300.0f) {
            // Slow EMA locks onto speaker's average register while preserving natural intonation.
            constexpr float kSpeakerF0Alpha = 0.06f;
            mSpeakerF0Hz += kSpeakerF0Alpha * (detectedF0 - mSpeakerF0Hz);
            updateCachedParams(mode, sampleRate);
        }
    }
}

float VoiceChangerProcessor::targetPitchRatio(VoiceChangerMode mode) const noexcept {
    switch (mode) {
        case VoiceChangerMode::WOMAN:
            // Adaptively map speaker baseline F0 to af_heart's ~208 Hz register.
            return std::clamp(kAfHeartTargetF0Hz / mSpeakerF0Hz, 1.02f, 1.82f);
        case VoiceChangerMode::GIRL:
            // Adaptively map speaker baseline F0 to jf_alpha's ~284 Hz register.
            return std::clamp(kJfAlphaTargetF0Hz / mSpeakerF0Hz, 1.15f, 2.18f);
        case VoiceChangerMode::MAN:
            return 0.75f;
        case VoiceChangerMode::ROBOT:
            return 0.82f;
        case VoiceChangerMode::CARTOON:
            return 1.82f;
        case VoiceChangerMode::ORIGINAL:
        default:
            return 1.0f;
    }
}

inline float VoiceChangerProcessor::processSample(ChannelState& ch,
                                                  float input,
                                                  VoiceChangerMode mode,
                                                  float phaseStep) noexcept {
    const float cleanInput = ch.preHp.process(input);
    ch.delayLine[ch.writePos] = cleanInput;

    // Dual-head rotating delay line pitch shifter with LUT Hann crossfade window
    // and branchless 4-point Catmull-Rom cubic Hermite interpolation.
    ch.phase += phaseStep;
    if (ch.phase >= 1.0f) {
        ch.phase -= 1.0f;
    } else if (ch.phase < 0.0f) {
        ch.phase += 1.0f;
    }

    const float phaseA = ch.phase;
    const float phaseB = (phaseA >= 0.5f) ? (phaseA - 0.5f) : (phaseA + 0.5f);
    const float baseWrite = static_cast<float>(ch.writePos + kDelayBufferSize) - 2.0f;

    auto readCubic = [&](float delaySamples) noexcept -> float {
        // delaySamples <= 2048 < kDelayBufferSize, so fRead is strictly positive (no while/floor).
        const float fRead = baseWrite - delaySamples;
        const size_t iRead = static_cast<size_t>(fRead);
        const float t = fRead - static_cast<float>(iRead);

        const size_t idx1 = iRead & kDelayBufferMask;
        const size_t idx0 = (idx1 - 1) & kDelayBufferMask;
        const size_t idx2 = (idx1 + 1) & kDelayBufferMask;
        const size_t idx3 = (idx1 + 2) & kDelayBufferMask;

        const float y0 = ch.delayLine[idx0];
        const float y1 = ch.delayLine[idx1];
        const float y2 = ch.delayLine[idx2];
        const float y3 = ch.delayLine[idx3];

        const float c0 = y1;
        const float c1 = 0.5f * (y2 - y0);
        const float c2 = y0 - (2.5f * y1) + (2.0f * y2) - (0.5f * y3);
        const float c3 = (0.5f * (y3 - y0)) + (1.5f * (y1 - y2));
        return ((c3 * t + c2) * t + c1) * t + c0;
    };

    const float sampleA = readCubic(phaseA * mWindowLen);
    const float sampleB = readCubic(phaseB * mWindowLen);
    const float weightA = lookupHann(phaseA);
    float output = sampleB + (sampleA - sampleB) * weightA;

    if (mode == VoiceChangerMode::WOMAN) {
        // af_heart 6-stage formant & silky air shaping.
        output = ch.eq6.process(ch.eq5.process(ch.eq4.process(
                ch.eq3.process(ch.eq2.process(ch.eq1.process(output)))))) * 1.15f;
    } else if (mode == VoiceChangerMode::GIRL) {
        // jf_alpha 6-stage youthful formant & clarity shaping.
        output = ch.eq6.process(ch.eq5.process(ch.eq4.process(
                ch.eq3.process(ch.eq2.process(ch.eq1.process(output)))))) * 1.16f;
    } else if (mode == VoiceChangerMode::ROBOT) {
        // Deep cyborg/robot modulation on top of the lowered 0.82x pitch:
        // 48 Hz + 96 Hz sub-harmonic LUT carrier + 10.5 ms deep metallic comb resonator.
        ch.ringPhase += mRingInc;
        if (ch.ringPhase >= 1.0f) {
            ch.ringPhase -= 1.0f;
        }
        float phase2 = ch.ringPhase * 2.0f;
        if (phase2 >= 1.0f) {
            phase2 -= 1.0f;
        }
        const float carrier = (0.72f * lookupSine(ch.ringPhase)) + (0.28f * lookupSine(phase2));

        const size_t readIdx = (ch.combWritePos + kCombBufferSize - mCombDelay) & kCombBufferMask;
        const float delayed = ch.combLine[readIdx];

        const float ringMod = (output * 0.22f) + (output * carrier * 1.05f);
        const float combOut = ringMod + (delayed * 0.68f);
        ch.combLine[ch.combWritePos] = std::clamp(ringMod + (delayed * 0.62f), -1.0f, 1.0f);
        ch.combWritePos = (ch.combWritePos + 1) & kCombBufferMask;

        // Subtle quantization for synthetic texture, then deep body EQ.
        constexpr float kQuantLevels = 28.0f;
        constexpr float kInvQuantLevels = 1.0f / kQuantLevels;
        const float quantized = std::round(combOut * kQuantLevels) * kInvQuantLevels;
        output = (combOut * 0.72f) + (quantized * 0.28f);
        output = ch.eq3.process(ch.eq2.process(ch.eq1.process(output))) * 0.92f;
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

    const auto preset = static_cast<VoiceChangerMode>(mode);

    if (mode != mLastMode || sampleRate != mLastSampleRate) {
        reset();
        mLastMode = mode;
        mLastSampleRate = sampleRate;
        configureFilters(preset, sampleRate);

        const float sr = static_cast<float>(sampleRate);
        mDecim = std::max<uint32_t>(1, sampleRate / 8000);
        mInvDecim = 1.0f / static_cast<float>(mDecim);
        mEffSr = sr * mInvDecim;
        mMinTau = std::clamp<size_t>(static_cast<size_t>(mEffSr / 300.0f), 8, 96);
        mMaxTau = std::clamp<size_t>(
                static_cast<size_t>(mEffSr / 85.0f), mMinTau + 1, kPitchBufSize / 2 - 1);
        mPitchSmoothCoeff = 1.0f / std::max(1.0f, sr * 0.06f);
        mRingInc = 48.0f / sr;
        mCombDelay = std::clamp<size_t>(
                static_cast<size_t>(sr * 0.0105f), 48, kCombBufferSize - 2);

        updateCachedParams(preset, sampleRate);
        mSmoothedPitchRatio = mTargetPitchRatio;

        // 8 ms fade-in ramp to eliminate clicks when switching presets mid-stream.
        mFadeInTotal = std::max<size_t>(1, sampleRate / 125);
        mInvFadeInTotal = 1.0f / static_cast<float>(mFadeInTotal);
        mFadeInSamples = 0;
    }

    const bool adaptivePitch = (preset == VoiceChangerMode::WOMAN ||
                                preset == VoiceChangerMode::GIRL);

    if (format == AUDIO_FORMAT_PCM_16_BIT) {
        auto* samples = static_cast<int16_t*>(buffer);
        for (size_t i = 0; i < frames; ++i) {
            float fadeGain = 1.0f;
            if (mFadeInSamples < mFadeInTotal) {
                fadeGain = static_cast<float>(mFadeInSamples) * mInvFadeInTotal;
                ++mFadeInSamples;
            }
            if (adaptivePitch) {
                const float monoIn = static_cast<float>(samples[i * channelCount]) * kInvInt16Scale;
                updatePitchTracker(monoIn, preset, sampleRate);
                mSmoothedPitchRatio +=
                        mPitchSmoothCoeff * (mTargetPitchRatio - mSmoothedPitchRatio);
            }
            const float phaseStep = (1.0f - mSmoothedPitchRatio) * mInvWindowLen;

            for (uint32_t c = 0; c < channelCount; ++c) {
                const size_t idx = (i * channelCount) + c;
                const float inSample = static_cast<float>(samples[idx]) * kInvInt16Scale;
                const float outSample =
                        processSample(mChannels[c], inSample, preset, phaseStep) * fadeGain;
                const float scaled = std::clamp(outSample * kInt16Scale, -32768.0f, 32767.0f);
                samples[idx] = static_cast<int16_t>(scaled);
            }
        }
    } else if (format == AUDIO_FORMAT_PCM_FLOAT) {
        auto* samples = static_cast<float*>(buffer);
        for (size_t i = 0; i < frames; ++i) {
            float fadeGain = 1.0f;
            if (mFadeInSamples < mFadeInTotal) {
                fadeGain = static_cast<float>(mFadeInSamples) * mInvFadeInTotal;
                ++mFadeInSamples;
            }
            if (adaptivePitch) {
                updatePitchTracker(samples[i * channelCount], preset, sampleRate);
                mSmoothedPitchRatio +=
                        mPitchSmoothCoeff * (mTargetPitchRatio - mSmoothedPitchRatio);
            }
            const float phaseStep = (1.0f - mSmoothedPitchRatio) * mInvWindowLen;

            for (uint32_t c = 0; c < channelCount; ++c) {
                const size_t idx = (i * channelCount) + c;
                samples[idx] =
                        processSample(mChannels[c], samples[idx], preset, phaseStep) * fadeGain;
            }
        }
    }
}

}  // namespace android
