#pragma once

#include "core/engine_config.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <thread>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <mmsystem.h>
#ifdef _MSC_VER
#pragma comment(lib, "winmm.lib")
#endif
#endif

namespace aether::simulature_forest {

// Lightweight 100% procedural stereo spatial Sierra wilderness synthesizer:
//   - Distance- and direction-panned alpine creek & 1.35m upstream granite cascade rush
//   - Modulated pine-needle breeze through the Ponderosa cathedral canopy
//   - Warm proximity-attenuated campfire crackle & hearth rumble
//   - Intermittent Mountain Chickadee & sunlit Sierra treeline birdsong
// Automatically muted/disabled in headless daemon/agent sessions (zero external WAV dependencies).
class ForestAmbientAudio {
public:
    ForestAmbientAudio() = default;
    ~ForestAmbientAudio() { shutdown(); }

    ForestAmbientAudio(const ForestAmbientAudio&) = delete;
    ForestAmbientAudio& operator=(const ForestAmbientAudio&) = delete;

    void setListener(float x, float y, float z, float fwdX, float fwdZ, float windGain, bool enabled) {
        m_lx.store(x, std::memory_order_relaxed);
        m_ly.store(y, std::memory_order_relaxed);
        m_lz.store(z, std::memory_order_relaxed);
        m_fx.store(fwdX, std::memory_order_relaxed);
        m_fz.store(fwdZ, std::memory_order_relaxed);
        m_windGain.store(std::clamp(windGain, 0.0f, 2.0f), std::memory_order_relaxed);
        m_enabled.store(enabled, std::memory_order_relaxed);
        if (enabled && !m_running.load(std::memory_order_acquire) && !m_disabled.load(std::memory_order_relaxed)) {
            ensureStarted();
        }
    }

    void shutdown() {
#ifdef _WIN32
        m_enabled.store(false, std::memory_order_relaxed);
        if (m_running.exchange(false, std::memory_order_acq_rel)) {
            if (m_doneEvent) SetEvent(m_doneEvent);
            if (m_thread.joinable()) m_thread.join();
        }
        if (m_waveOut) {
            waveOutReset(m_waveOut);
            for (auto& b : m_buffers) {
                if (b.hdr.dwFlags & WHDR_PREPARED) {
                    waveOutUnprepareHeader(m_waveOut, &b.hdr, sizeof(WAVEHDR));
                }
            }
            waveOutClose(m_waveOut);
            m_waveOut = nullptr;
        }
        if (m_doneEvent) {
            CloseHandle(m_doneEvent);
            m_doneEvent = nullptr;
        }
#endif
    }

private:
    static constexpr uint32_t kSampleRate = 44100u;
    static constexpr size_t kBlockFrames = 1024u;
    static constexpr size_t kNumBuffers = 3u;

    struct AudioBuf {
        std::array<int16_t, kBlockFrames * 2u> pcm{};
#ifdef _WIN32
        WAVEHDR hdr{};
#endif
    };

    static float creekCenterZWorld(float x) {
        // World Z = -simY; creekCenterYSim(x) = -15.2 + 2.6*sin(0.085*x) + 0.85*cos(0.18*x + 0.4)
        return -(-15.2f + 2.6f * std::sin(x * 0.085f) + 0.85f * std::cos(x * 0.18f + 0.4f));
    }

    void ensureStarted() {
#ifdef _WIN32
        if (m_disabled.load(std::memory_order_relaxed)) return;
        if (m_running.load(std::memory_order_acquire)) return;
        std::lock_guard<std::mutex> lock(m_initMutex);
        if (m_running.load(std::memory_order_relaxed) || m_disabled.load(std::memory_order_relaxed)) return;
        if (aether::envCStr("CYBRVYBE_LIVE_CHECK") || aether::envCStr("CYBRVYBE_AGENT_SESSION") || aether::envCStr("AETHER_MUTE_AUDIO")) {
            m_disabled.store(true, std::memory_order_relaxed);
            return;
        }
        m_doneEvent = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        if (!m_doneEvent) {
            m_disabled.store(true, std::memory_order_relaxed);
            return;
        }
        WAVEFORMATEX wf{};
        wf.wFormatTag = WAVE_FORMAT_PCM;
        wf.nChannels = 2;
        wf.nSamplesPerSec = kSampleRate;
        wf.wBitsPerSample = 16;
        wf.nBlockAlign = (wf.nChannels * wf.wBitsPerSample) / 8;
        wf.nAvgBytesPerSec = wf.nSamplesPerSec * wf.nBlockAlign;
        if (waveOutOpen(&m_waveOut, WAVE_MAPPER, &wf, reinterpret_cast<DWORD_PTR>(m_doneEvent), 0, CALLBACK_EVENT) != MMSYSERR_NOERROR) {
            CloseHandle(m_doneEvent);
            m_doneEvent = nullptr;
            m_waveOut = nullptr;
            m_disabled.store(true, std::memory_order_relaxed);
            return;
        }
        for (auto& b : m_buffers) {
            b.pcm.fill(0);
            b.hdr = {};
            b.hdr.lpData = reinterpret_cast<LPSTR>(b.pcm.data());
            b.hdr.dwBufferLength = static_cast<DWORD>(b.pcm.size() * sizeof(int16_t));
            waveOutPrepareHeader(m_waveOut, &b.hdr, sizeof(WAVEHDR));
            waveOutWrite(m_waveOut, &b.hdr, sizeof(WAVEHDR));
        }
        m_running.store(true, std::memory_order_release);
        m_thread = std::thread([this]() { mixerLoop(); });
#endif
    }

#ifdef _WIN32
    void mixerLoop() {
        uint32_t rng = 0x51A7F04Eu;
        auto nextRand = [&]() -> float {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            return static_cast<float>(rng & 0x00FFFFFFu) * (1.0f / 8388608.0f) - 1.0f;
        };

        // Smooth pink/bandpass filter states for stream, cascade, breeze & campfire
        float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f;
        float lpStream = 0.0f, bpStream = 0.0f, lpWind = 0.0f, bpWind = 0.0f, lpFire = 0.0f;
        float birdPhase = 0.0f, birdEnv = 0.0f, birdFreq = 2600.0f, birdPan = 0.0f;
        float birdCooldown = 3.5f;
        int birdNoteIdx = 0;
        double tSec = 0.0;
        constexpr double dt = 1.0 / static_cast<double>(kSampleRate);
        float smMaster = 0.0f;

        while (m_running.load(std::memory_order_acquire)) {
            WaitForSingleObject(m_doneEvent, 35);
            if (!m_running.load(std::memory_order_acquire)) break;

            const bool on = m_enabled.load(std::memory_order_relaxed);
            const float lx = m_lx.load(std::memory_order_relaxed);
            const float lz = m_lz.load(std::memory_order_relaxed);
            const float fx = m_fx.load(std::memory_order_relaxed);
            const float fz = m_fz.load(std::memory_order_relaxed);
            const float fLen = std::max(1e-4f, std::hypot(fx, fz));
            const float rx = -fz / fLen;
            const float rz = fx / fLen; // listener right vector in XZ

            // Spatial distance & stereo pan to closest point on alpine creek + upstream waterfall cascade (-16, 15.6)
            const float cz = creekCenterZWorld(lx);
            const float creekDz = cz - lz;
            const float creekDist = std::abs(creekDz);
            const float creekGain = 0.24f / (1.0f + 0.028f * creekDist * creekDist);
            const float creekPan = std::clamp((creekDz * rz) / std::max(2.5f, creekDist), -0.85f, 0.85f);

            const float casDx = -16.0f - lx;
            const float casDz = creekCenterZWorld(-16.0f) - lz;
            const float casDist = std::hypot(casDx, casDz);
            const float casGain = 0.26f / (1.0f + 0.0085f * casDist * casDist);
            const float casPan = std::clamp((casDx * rx + casDz * rz) / std::max(3.0f, casDist), -0.90f, 0.90f);

            // Campfire crackle at (-1.5, z = 30.8)
            const float fireDx = -1.5f - lx;
            const float fireDz = 30.8f - lz;
            const float fireDist = std::hypot(fireDx, fireDz);
            const float fireGain = 0.22f / (1.0f + 0.045f * fireDist * fireDist);
            const float firePan = std::clamp((fireDx * rx + fireDz * rz) / std::max(1.8f, fireDist), -0.85f, 0.85f);

            const float windBase = 0.085f * m_windGain.load(std::memory_order_relaxed);

            for (auto& b : m_buffers) {
                if (!(b.hdr.dwFlags & WHDR_DONE)) continue;

                for (size_t i = 0; i < kBlockFrames; ++i) {
                    const float targetMaster = on ? 1.0f : 0.0f;
                    smMaster += (targetMaster - smMaster) * 0.0012f;

                    const float wn = nextRand();
                    // Paul Kellet 3-pole pink noise approximation
                    p0 = 0.99765f * p0 + wn * 0.0990460f;
                    p1 = 0.96300f * p1 + wn * 0.2965164f;
                    p2 = 0.57000f * p2 + wn * 1.0526913f;
                    const float pink = (p0 + p1 + p2 + wn * 0.1848f) * 0.11f;

                    // 1) Alpine stream & upstream waterfall babble
                    const float babble = 0.78f + 0.22f * std::sin(static_cast<float>(tSec) * 3.7f) * std::cos(static_cast<float>(tSec) * 6.1f);
                    lpStream += (pink - lpStream) * 0.16f;
                    bpStream += ((pink - lpStream) - bpStream) * 0.08f;
                    const float sStream = (lpStream * 0.65f + bpStream * 1.35f) * babble;
                    const float sCas = (lpStream * 1.15f + pink * 0.35f);

                    // 2) Pine-needle mountain breeze (slow breathing gusts)
                    const float gust = 0.55f + 0.45f * std::sin(static_cast<float>(tSec) * 0.28f + 0.5f * std::sin(static_cast<float>(tSec) * 0.11f));
                    lpWind += (pink - lpWind) * 0.045f;
                    bpWind += ((pink - lpWind) - bpWind) * 0.030f;
                    const float sWind = (lpWind * 0.55f + bpWind * 0.95f) * windBase * gust;

                    // 3) Warm campfire hearth rumble + stochastic pine-ember pops
                    lpFire += (pink - lpFire) * 0.025f;
                    const float pop = (std::abs(wn) > 0.9986f) ? (wn * 0.55f) : 0.0f;
                    const float sFire = (lpFire * 1.4f + pop) * fireGain;

                    // 4) Intermittent Sierra Mountain Chickadee ("fee-bee-bee") birdsong
                    float sBird = 0.0f;
                    if (birdEnv > 1e-4f) {
                        birdPhase += 6.2831853f * birdFreq * static_cast<float>(dt);
                        if (birdPhase > 6.2831853f) birdPhase -= 6.2831853f;
                        const float vib = 1.0f + 0.014f * std::sin(static_cast<float>(tSec) * 42.0f);
                        sBird = std::sin(birdPhase * vib) * birdEnv * 0.032f;
                        birdEnv *= 0.99982f;
                        if (birdEnv < 0.015f && birdNoteIdx < 2) {
                            ++birdNoteIdx;
                            birdFreq = (birdNoteIdx == 1) ? 2360.0f : 2280.0f;
                            birdEnv = 0.78f;
                        }
                    } else {
                        birdCooldown -= static_cast<float>(dt);
                        if (birdCooldown <= 0.0f) {
                            birdCooldown = 6.5f + 9.0f * (0.5f + 0.5f * wn);
                            birdNoteIdx = 0;
                            birdFreq = 2680.0f + 240.0f * wn;
                            birdPan = std::clamp(wn * 0.85f, -0.85f, 0.85f);
                            birdEnv = 0.85f;
                        }
                    }

                    auto panL = [](float p) { return std::sqrt(std::clamp(0.5f * (1.0f - p), 0.0f, 1.0f)); };
                    auto panR = [](float p) { return std::sqrt(std::clamp(0.5f * (1.0f + p), 0.0f, 1.0f)); };

                    float L = sWind
                            + sStream * creekGain * panL(creekPan)
                            + sCas * casGain * panL(casPan)
                            + sFire * panL(firePan)
                            + sBird * panL(birdPan);
                    float R = sWind * 0.97f
                            + sStream * creekGain * panR(creekPan)
                            + sCas * casGain * panR(casPan)
                            + sFire * panR(firePan)
                            + sBird * panR(birdPan);

                    L = std::tanh(L * smMaster * 1.15f);
                    R = std::tanh(R * smMaster * 1.15f);
                    b.pcm[i * 2u + 0u] = static_cast<int16_t>(std::clamp(L * 32000.0f, -32767.0f, 32767.0f));
                    b.pcm[i * 2u + 1u] = static_cast<int16_t>(std::clamp(R * 32000.0f, -32767.0f, 32767.0f));
                    tSec += dt;
                }
                waveOutWrite(m_waveOut, &b.hdr, sizeof(WAVEHDR));
            }
        }
    }

    HWAVEOUT m_waveOut = nullptr;
    HANDLE m_doneEvent = nullptr;
#endif
    std::array<AudioBuf, kNumBuffers> m_buffers{};
    std::thread m_thread;
    std::mutex m_initMutex;
    std::atomic<bool> m_running{false};
    std::atomic<bool> m_disabled{false};
    std::atomic<bool> m_enabled{false};
    std::atomic<float> m_lx{0.0f}, m_ly{2.0f}, m_lz{35.0f};
    std::atomic<float> m_fx{0.0f}, m_fz{-1.0f};
    std::atomic<float> m_windGain{1.0f};
};

} // namespace aether::simulature_forest
