#include "yosemite_forest/module.hpp"
#include "yosemite_forest/forest_audio.hpp"

#include "core/log.hpp"
#include "scene/gltf_loader.hpp"
#include "scene/wind_breeze.hpp"
#include "scene/material.hpp"
#include "scene/scene_pack.hpp"

#include <imgui.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <glm/gtc/constants.hpp>
#include <glm/gtc/quaternion.hpp>
#include <string_view>
#include <vector>

namespace aether::simulature_forest {

namespace {

struct BinaryHeightfield {
    u32 nx = 0u, ny = 0u;
    f32 x0 = -150.0f, x1 = 150.0f, y0 = -52.0f, y1 = 198.0f;
    std::vector<f32> z;
    bool loaded = false;

    bool loadFromFile(const std::filesystem::path& p) {
        std::ifstream f(p, std::ios::binary);
        if (!f.is_open()) return false;
        char magic[4] = {};
        f.read(magic, 4);
        if (std::memcmp(magic, "SV18", 4) != 0) return false;
        f.read(reinterpret_cast<char*>(&nx), sizeof(u32));
        f.read(reinterpret_cast<char*>(&ny), sizeof(u32));
        f.read(reinterpret_cast<char*>(&x0), sizeof(f32));
        f.read(reinterpret_cast<char*>(&x1), sizeof(f32));
        f.read(reinterpret_cast<char*>(&y0), sizeof(f32));
        f.read(reinterpret_cast<char*>(&y1), sizeof(f32));
        if (nx < 4u || ny < 4u || nx > 2048u || ny > 2048u) return false;
        z.resize(static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny));
        f.read(reinterpret_cast<char*>(z.data()), static_cast<std::streamsize>(z.size() * sizeof(f32)));
        loaded = f.good();
        return loaded;
    }

    f32 sampleSim(f32 x, f32 y) const {
        const f32 fx = std::clamp((x - x0) / std::max(1e-4f, x1 - x0) * static_cast<f32>(nx - 1u), 0.0f, static_cast<f32>(nx - 1u) - 1e-4f);
        const f32 fy = std::clamp((y - y0) / std::max(1e-4f, y1 - y0) * static_cast<f32>(ny - 1u), 0.0f, static_cast<f32>(ny - 1u) - 1e-4f);
        const u32 ix = static_cast<u32>(fx);
        const u32 iy = static_cast<u32>(fy);
        const f32 wx = fx - static_cast<f32>(ix);
        const f32 wy = fy - static_cast<f32>(iy);
        const auto at = [&](u32 r, u32 c) -> f32 { return z[static_cast<std::size_t>(r) * nx + c]; };
        return (1.0f - wx) * (1.0f - wy) * at(iy, ix)
             + wx * (1.0f - wy) * at(iy, ix + 1u)
             + (1.0f - wx) * wy * at(iy + 1u, ix)
             + wx * wy * at(iy + 1u, ix + 1u);
    }
};

struct TreeEcoRecord {
    f32 x, yGround, zWorld;
    f32 height, dbh, age;
    f32 fireCharH, water, light, cmnCFlux;
    u32 speciesFlags; // low byte: 0=Pine, 1=Cedar, 2=Black Oak, 3=White Alder; 0x100 = Snag
    u32 cmnDeg;
};
static_assert(sizeof(TreeEcoRecord) == 48, "TreeEcoRecord layout mismatch");

struct MyceliumHighway {
    f32 p0x, p0y, p0z;
    f32 p1x, p1y, p1z;
    f32 flux;
    u32 guild; // 0 = Ectomycorrhizal cyan, 1 = Saprotrophic golden-amber
};
static_assert(sizeof(MyceliumHighway) == 32, "MyceliumHighway layout mismatch");

BinaryHeightfield g_heightfield{};
std::vector<TreeEcoRecord> g_treeMeta;
std::vector<MyceliumHighway> g_ectoHighways;
std::vector<MyceliumHighway> g_saproHighways;

// Cached O(1) entity handles populated once in load() -> eliminates 30k-entity scans on [M] toggle & every frame!
std::vector<Entity> g_xrayShowEntities;
std::vector<Entity> g_xrayHideEntities;
std::vector<Entity> g_hawkEntities;
std::vector<Entity> g_dragonflyEntities;
std::vector<Entity> g_butterflyEntities;
std::vector<Entity> g_pulseEctoEntities;
std::vector<Entity> g_pulseSaproEntities;

bool g_myceliumXRay = false;
int g_seasonIdx = 0; // 0 = Late Spring/Summer, 1 = Golden Sierra Autumn, 2 = Crisp Morning Mist
MaterialGPU g_savedFloorMat{};
bool g_hasSavedFloorMat = false;
MaterialGPU g_savedOakLeafMat{};
MaterialGPU g_savedAlderLeafMat{};
MaterialGPU g_savedGrassMat{};
bool g_hasSavedSeasonMats = false;

ForestAmbientAudio g_forestAudio;

f32 creekCenterYSim(f32 x) {
    return -15.2f + 2.6f * std::sin(x * 0.085f) + 0.85f * std::cos(x * 0.18f + 0.4f);
}

f32 cascadeStepSim(f32 x) {
    return 1.35f * 0.5f * (1.0f - std::tanh((x + 16.0f) / 1.55f));
}

f32 baseValleyHeightSim(f32 x, f32 ySim) {
    f32 h = 0.55f * std::sin(x * 0.024f) * std::cos(ySim * 0.022f)
          + 0.32f * std::sin(x * 0.065f + 0.4f) * std::cos(ySim * 0.055f - 0.2f)
          + 0.14f * std::sin(x * 0.18f - ySim * 0.15f + 0.9f)
          + 0.055f * std::sin(x * 0.42f + ySim * 0.37f) * std::cos(x * 0.29f - ySim * 0.48f)
          + cascadeStepSim(x);
    if (ySim > 34.0f) {
        const f32 dy = ySim - 34.0f;
        const f32 blend = std::min(1.0f, dy / 16.0f);
        h += 0.115f * std::pow(dy, 1.18f) + 2.35f * blend * std::sin(x * 0.038f + 0.7f) * std::cos(ySim * 0.032f);
    }
    return h;
}

f32 terrainHeightWorld(f32 x, f32 zWorld) {
    const f32 ySim = -zWorld;
    if (g_heightfield.loaded) {
        return g_heightfield.sampleSim(x, ySim);
    }
    f32 h = baseValleyHeightSim(x, ySim);
    const f32 dc = std::abs(ySim - creekCenterYSim(x));
    if (dc < 7.5f) {
        h -= 0.86f * std::exp(-std::pow(dc / 2.45f, 2.35f));
    }
    return h;
}

std::filesystem::path resolveForestAsset(const char* relStr) {
    namespace fs = std::filesystem;
    const fs::path rel(relStr);
#ifdef CYBRVYBE_WORLD_ROOT_DIR
    const fs::path worldRoot(CYBRVYBE_WORLD_ROOT_DIR);
    if (fs::is_regular_file(worldRoot / rel)) {
        return fs::absolute(worldRoot / rel).lexically_normal();
    }
#endif
    const fs::path repoRoot = fs::path(AETHER_SHADER_DIR).parent_path();
    for (const auto& candidate : {rel, fs::path("..") / rel, repoRoot / rel}) {
        if (fs::is_regular_file(candidate)) {
            return fs::absolute(candidate).lexically_normal();
        }
    }
    return repoRoot / rel;
}

void setDetailTag(MaterialGPU& gpu, u32 tag) {
    gpu.gltfAuthored = (gpu.gltfAuthored & 0xFFFF00FFu) | ((tag & 0xFFu) << 8u);
}

void loadForestMetadata(const std::filesystem::path& p) {
    g_treeMeta.clear();
    std::ifstream f(p, std::ios::binary);
    if (!f.is_open()) return;
    char magic[4] = {};
    u32 count = 0u;
    f.read(magic, 4);
    f.read(reinterpret_cast<char*>(&count), sizeof(u32));
    if (std::memcmp(magic, "SFM1", 4) != 0 || count == 0u || count > 4096u) return;
    g_treeMeta.resize(count);
    f.read(reinterpret_cast<char*>(g_treeMeta.data()), static_cast<std::streamsize>(count * sizeof(TreeEcoRecord)));
    if (!f.good()) g_treeMeta.clear();
}

void loadMyceliumHighways(const std::filesystem::path& p) {
    g_ectoHighways.clear();
    g_saproHighways.clear();
    std::ifstream f(p, std::ios::binary);
    if (!f.is_open()) return;
    char magic[4] = {};
    u32 count = 0u;
    f.read(magic, 4);
    f.read(reinterpret_cast<char*>(&count), sizeof(u32));
    if (std::memcmp(magic, "SMH1", 4) != 0 || count == 0u || count > 1024u) return;
    std::vector<MyceliumHighway> all(count);
    f.read(reinterpret_cast<char*>(all.data()), static_cast<std::streamsize>(count * sizeof(MyceliumHighway)));
    if (!f.good()) return;
    for (const auto& h : all) {
        if (h.guild == 1u) g_saproHighways.push_back(h);
        else g_ectoHighways.push_back(h);
    }
}

} // namespace

f32 creekWaterHeightWorld(f32 x, f32 zWorld, f32& outDistToCreek) {
    const f32 cy = creekCenterYSim(x);
    outDistToCreek = std::abs((-zWorld) - cy);
    return baseValleyHeightSim(x, cy) - 0.25f;
}

bool isMyceliumXRayEnabled() {
    return g_myceliumXRay;
}

int activeSeason() {
    return g_seasonIdx;
}

const char* activeSeasonName() {
    switch (g_seasonIdx) {
        case 1: return "Golden Sierra Autumn";
        case 2: return "Crisp Morning Mist";
        default: return "Yosemite Late Spring";
    }
}

void shutdown() {
    g_forestAudio.shutdown();
}

bool setSeason(Scene& scene, int seasonIdx) {
    if (scene.activeShowcase() != ShowcaseSceneId::SimulatureForest) return false;
    g_seasonIdx = ((seasonIdx % 3) + 3) % 3;

    auto& mats = scene.materials();
    for (auto& m : mats) {
        if (m.name == "BlackOakFoliage") {
            if (!g_hasSavedSeasonMats) g_savedOakLeafMat = m.gpu;
            if (g_seasonIdx == 1) {
                // Radiant Golden California Black Oak Autumn canopy!
                m.gpu.baseColor = glm::vec4(1.75f, 1.05f, 0.26f, 1.0f);
                m.gpu.flags = 0.34f;
            } else {
                m.gpu.baseColor = glm::vec4(1.0f);
                m.gpu.flags = 0.30f;
            }
        } else if (m.name == "RiparianAlderFoliage") {
            if (!g_hasSavedSeasonMats) g_savedAlderLeafMat = m.gpu;
            if (g_seasonIdx == 1) {
                m.gpu.baseColor = glm::vec4(1.52f, 1.18f, 0.32f, 1.0f);
            } else {
                m.gpu.baseColor = glm::vec4(1.0f);
            }
        } else if (m.name == "SierraMeadowGrass") {
            if (!g_hasSavedSeasonMats) g_savedGrassMat = m.gpu;
            if (g_seasonIdx == 1) {
                m.gpu.baseColor = glm::vec4(1.32f, 1.08f, 0.72f, 1.0f);
            } else {
                m.gpu.baseColor = glm::vec4(1.0f);
            }
        }
    }
    g_hasSavedSeasonMats = true;

    auto& env = scene.environment();
    if (g_seasonIdx == 0) {
        applyOutdoorTimeOfDayPreset(env, 0);
        env.fogDensity = 0.0008f;
        env.fogHeightFalloff = 0.065f;
    } else if (g_seasonIdx == 1) {
        // Golden afternoon Sierra autumn sun!
        applyOutdoorTimeOfDayPreset(env, 1);
        env.fogDensity = 0.0014f;
        env.fogHeightFalloff = 0.055f;
    } else {
        // Crisp sunlit Sierra morning mist & cathedral god-rays!
        applyOutdoorTimeOfDayPreset(env, 0);
        env.fogDensity = 0.0052f;
        env.fogHeightFalloff = 0.085f;
    }

    scene.markMaterialsDirty();
    AETHER_INFO("SimulatureForest", "Season switched to %s [%d]", activeSeasonName(), g_seasonIdx);
    return true;
}

bool setMyceliumXRay(Scene& scene, bool enable) {
    if (scene.activeShowcase() != ShowcaseSceneId::SimulatureForest) return false;
    g_myceliumXRay = enable;

    auto& mats = scene.materials();
    for (auto& m : mats) {
        if (m.name == "YosemiteForestFloor") {
            if (!g_hasSavedFloorMat) {
                g_savedFloorMat = m.gpu;
                g_hasSavedFloorMat = true;
            }
            if (enable) {
                // Clean untextured smoky translucent earth-glass cutaway over sculpted bedrock & groundwater aquifer!
                MaterialGPU xrayFloor{};
                xrayFloor.baseColor = glm::vec4(0.24f, 0.34f, 0.32f, 1.0f);
                xrayFloor.roughness = 0.05f;
                xrayFloor.metallic = 0.0f;
                xrayFloor.transmission = 0.88f;
                xrayFloor.ior = 1.015f;
                xrayFloor.absorptionSigma = glm::vec4(0.42f, 0.24f, 0.22f, 0.0f);
                m.gpu = xrayFloor;
            } else {
                m.gpu = g_savedFloorMat;
            }
        } else if (m.name == "MyceliumEcto" || m.name == "MyceliumNetwork") {
            if (enable) {
                m.gpu.baseColor = glm::vec4(0.10f, 0.90f, 1.00f, 1.0f);
                m.gpu.emissive = glm::vec4(0.06f, 0.88f, 1.00f, 42000.0f);
                m.gpu.roughness = 0.25f;
            } else {
                m.gpu.emissive = glm::vec4(0.0f);
            }
        } else if (m.name == "MyceliumSapro") {
            if (enable) {
                m.gpu.baseColor = glm::vec4(1.00f, 0.60f, 0.12f, 1.0f);
                m.gpu.emissive = glm::vec4(1.00f, 0.54f, 0.06f, 34000.0f);
                m.gpu.roughness = 0.25f;
            } else {
                m.gpu.emissive = glm::vec4(0.0f);
            }
        } else if (m.name == "UndergroundRoots") {
            if (enable) {
                m.gpu.baseColor = glm::vec4(0.86f, 0.48f, 0.20f, 1.0f);
                m.gpu.emissive = glm::vec4(0.95f, 0.48f, 0.14f, 20000.0f);
                m.gpu.roughness = 0.65f;
            } else {
                m.gpu.emissive = glm::vec4(0.0f);
            }
        } else if (m.name == "SubsurfaceWaterTable") {
            if (enable) {
                m.gpu.baseColor = glm::vec4(0.12f, 0.54f, 0.92f, 1.0f);
                m.gpu.transmission = 0.62f;
                m.gpu.ior = 1.12f;
                m.gpu.roughness = 0.14f;
                m.gpu.emissive = glm::vec4(0.06f, 0.42f, 0.95f, 6800.0f);
            } else {
                m.gpu.emissive = glm::vec4(0.0f);
            }
        }
    }

    // O(K) cached toggles instead of scanning 30,000+ ECS entities!
    auto& reg = scene.registry();
    for (Entity e : g_xrayShowEntities) {
        if (!reg.has<MeshRenderer>(e)) continue;
        auto& mr = reg.get<MeshRenderer>(e);
        mr.visible = enable;
        mr.primaryVisible = enable;
        mr.castShadows = false;
    }
    for (Entity e : g_xrayHideEntities) {
        if (!reg.has<MeshRenderer>(e)) continue;
        auto& mr = reg.get<MeshRenderer>(e);
        mr.visible = !enable;
        mr.primaryVisible = !enable;
    }
    if (enable) {
        // Immediately seed all 80 cyan & amber nutrient pulse orbs along their exact 3D mycelium highways
        // so even a single-frame static/daemon X-Ray capture displays them mid-transit!
        auto seedPulses = [&](const std::vector<Entity>& ents, const std::vector<MyceliumHighway>& hw) {
            if (hw.empty()) return;
            for (std::size_t i = 0; i < ents.size(); ++i) {
                if (!reg.has<Transform>(ents[i])) continue;
                const auto& h = hw[i % hw.size()];
                const f32 t = std::fmod(0.35f + static_cast<f32>(i) * 0.137f, 1.0f);
                const f32 arc = std::sin(t * glm::pi<f32>());
                const glm::vec3 p0(h.p0x, h.p0y, h.p0z);
                const glm::vec3 p1(h.p1x, h.p1y, h.p1z);
                auto& tf = reg.get<Transform>(ents[i]);
                tf.position = glm::mix(p0, p1, t) + glm::vec3(0.0f, -0.04f * arc, 0.0f);
                tf.rotation = glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
                tf.scale = glm::vec3(0.85f + 0.65f * arc);
                if (reg.has<PrevTransform>(ents[i])) {
                    reg.get<PrevTransform>(ents[i]).matrix = tf.matrix();
                }
            }
        };
        seedPulses(g_pulseEctoEntities, g_ectoHighways);
        seedPulses(g_pulseSaproEntities, g_saproHighways);
    }

    scene.bumpTopologyVersion();
    scene.markMaterialsDirty();
    AETHER_INFO("SimulatureForest", "Subsurface Mycelium & Root X-Ray Mode: %s (%zu subsurface actors)",
                enable ? "ON" : "OFF", g_xrayShowEntities.size());
    return true;
}

bool update(Scene& scene, const glm::vec3& eyePos, const glm::vec3& eyeFwd, f32 dt, f32 totalTime, bool audioAllowed) {
    if (scene.activeShowcase() != ShowcaseSceneId::SimulatureForest) {
        g_forestAudio.setListener(0.0f, 0.0f, 0.0f, 0.0f, -1.0f, 0.0f, false);
        return false;
    }

    const f32 safeDt = std::clamp(dt, 0.0f, 0.05f);
    bool moved = false;

    // 1) Spatial Sierra Wilderness Ambient Audio (creek + upstream waterfall + pine breeze + campfire + chickadees)
    const f32 seasonWind = (g_seasonIdx == 1) ? 1.30f : ((g_seasonIdx == 2) ? 0.65f : 1.0f);
    g_forestAudio.setListener(eyePos.x, eyePos.y, eyePos.z, eyeFwd.x, eyeFwd.z, seasonWind, audioAllowed);

    // Freeze living wind/wildlife animation when dt == 0 (e.g. still Reference path-tracing accumulation)
    if (safeDt <= 1e-5f) return false;

    // 2) Hardware-TLAS Wind Sway on foreground canopy clusters (reuses engine's Breeze fast-path!)
    {
        const f32 savedWind = aether::wind::windSpeed;
        aether::wind::windSpeed = 2.65f * seasonWind;
        aether::wind::stepBreeze(scene, totalTime, safeDt, eyePos, &eyeFwd);
        aether::wind::windSpeed = savedWind;
        moved = true;
    }

    auto& reg = scene.registry();
    auto setActor = [&](Entity e, const glm::vec3& pos, const glm::quat& rot, const glm::vec3& scl) {
        if (!reg.has<Transform>(e)) return;
        auto& tf = reg.get<Transform>(e);
        if (reg.has<PrevTransform>(e)) {
            reg.get<PrevTransform>(e).matrix = tf.matrix();
        }
        tf.position = pos;
        tf.rotation = rot;
        tf.scale = scl;
        moved = true;
    };

    // 3) Soaring Yosemite Red-tailed Hawks circling thermals high over the valley & granite cliffs!
    for (std::size_t i = 0; i < g_hawkEntities.size(); ++i) {
        const f32 omega = (i == 0u) ? 0.14f : -0.11f;
        const f32 rad = (i == 0u) ? 28.0f : 38.0f;
        const f32 ang = totalTime * omega + static_cast<f32>(i) * 2.7f;
        const glm::vec3 center = (i == 0u) ? glm::vec3(-4.0f, 36.0f, -18.0f) : glm::vec3(12.0f, 44.0f, -42.0f);
        const glm::vec3 pos(
            center.x + std::cos(ang) * rad,
            center.y + 3.5f * std::sin(totalTime * 0.25f + static_cast<f32>(i)),
            center.z + std::sin(ang) * rad
        );
        const f32 vx = -std::sin(ang) * omega;
        const f32 vz = std::cos(ang) * omega;
        const f32 yaw = std::atan2(vx, vz);
        const f32 bank = (omega > 0.0f ? -0.26f : 0.26f);
        const glm::quat q = glm::angleAxis(yaw, glm::vec3(0.0f, 1.0f, 0.0f))
                          * glm::angleAxis(bank, glm::vec3(0.0f, 0.0f, 1.0f));
        setActor(g_hawkEntities[i], pos, q, glm::vec3(1.20f));
    }

    // 4) Iridescent Blue Stream Dragonflies darting & hovering gracefully above the alpine creek!
    for (std::size_t i = 0; i < g_dragonflyEntities.size(); ++i) {
        const f32 fi = static_cast<f32>(i);
        const f32 baseX = -18.0f + fi * 2.8f;
        const f32 hoverWave = std::sin(totalTime * 1.4f + fi * 1.7f) + 0.35f * std::sin(totalTime * 4.1f + fi * 3.1f);
        const f32 x = baseX + 2.2f * std::sin(totalTime * 0.65f + fi * 2.1f);
        const f32 zCreek = -creekCenterYSim(x) + 1.45f * std::cos(totalTime * 0.92f + fi * 1.3f);
        f32 distC = 0.0f;
        const f32 wz = creekWaterHeightWorld(x, zCreek, distC);
        const f32 y = wz + 0.42f + 0.18f * hoverWave;
        const f32 dx = 2.2f * 0.65f * std::cos(totalTime * 0.65f + fi * 2.1f);
        const f32 dz = -1.45f * 0.92f * std::sin(totalTime * 0.92f + fi * 1.3f);
        const f32 yaw = std::atan2(dx, dz);
        setActor(g_dragonflyEntities[i], glm::vec3(x, y, zCreek),
                 glm::angleAxis(yaw, glm::vec3(0.0f, 1.0f, 0.0f)), glm::vec3(1.25f));
    }

    // 5) Western Tiger Swallowtail Butterflies fluttering organically over the sunny wildflowers!
    for (std::size_t i = 0; i < g_butterflyEntities.size(); ++i) {
        const f32 fi = static_cast<f32>(i);
        const f32 cx = (i % 2u == 0u ? -1.0f : 1.0f) * (5.5f + std::fmod(fi * 3.7f, 14.0f));
        const f32 cz = 14.0f + std::fmod(fi * 4.3f, 20.0f);
        const f32 ang = totalTime * (0.48f + 0.08f * std::fmod(fi, 4.0f)) + fi * 1.9f;
        const f32 x = cx + 2.6f * std::cos(ang);
        const f32 z = cz + 2.1f * std::sin(ang * 1.25f);
        const f32 gz = terrainHeightWorld(x, z);
        const f32 y = gz + 0.72f + 0.34f * std::sin(totalTime * 3.6f + fi * 2.3f);
        const f32 yaw = std::atan2(-std::sin(ang), std::cos(ang * 1.25f));
        const f32 flapScaleY = 0.45f + 0.65f * std::abs(std::sin(totalTime * 15.0f + fi * 1.1f));
        setActor(g_butterflyEntities[i], glm::vec3(x, y, z),
                 glm::angleAxis(yaw, glm::vec3(0.0f, 1.0f, 0.0f)), glm::vec3(1.35f, 1.35f * flapScaleY, 1.35f));
    }

    // 6) Animated Bioluminescent Carbon & Nutrient Flow Pulses gliding along exact 3D Mycelium Highways in X-Ray mode!
    if (g_myceliumXRay) {
        auto stepPulses = [&](const std::vector<Entity>& ents, const std::vector<MyceliumHighway>& hw, f32 speed) {
            if (hw.empty()) return;
            for (std::size_t i = 0; i < ents.size(); ++i) {
                const auto& h = hw[i % hw.size()];
                const f32 t = std::fmod(totalTime * speed + static_cast<f32>(i) * 0.137f, 1.0f);
                const glm::vec3 p0(h.p0x, h.p0y, h.p0z);
                const glm::vec3 p1(h.p1x, h.p1y, h.p1z);
                const f32 arc = std::sin(t * glm::pi<f32>());
                const glm::vec3 pos = glm::mix(p0, p1, t) + glm::vec3(0.0f, -0.04f * arc, 0.0f);
                const f32 pulseScl = 0.85f + 0.65f * arc;
                setActor(ents[i], pos, glm::quat(1.0f, 0.0f, 0.0f, 0.0f), glm::vec3(pulseScl));
            }
        };
        stepPulses(g_pulseEctoEntities, g_ectoHighways, 0.38f);
        stepPulses(g_pulseSaproEntities, g_saproHighways, 0.28f);
    }

    return moved;
}

void drawInspectorHud(const glm::vec3& eyePos, const glm::vec3& eyeFwd) {
    if (!g_myceliumXRay || g_treeMeta.empty()) return;

    // Pick the living tree closest to the viewer's forward gaze ray within 38m!
    const TreeEcoRecord* best = nullptr;
    f32 bestScore = 1e9f;
    const glm::vec3 fDir = glm::normalize(eyeFwd);
    for (const auto& t : g_treeMeta) {
        const glm::vec3 trunkMid(t.x, t.yGround + std::min(t.height * 0.35f, 4.5f), t.zWorld);
        const glm::vec3 toT = trunkMid - eyePos;
        const f32 d = glm::length(toT);
        if (d < 1.0f || d > 42.0f) continue;
        const f32 align = glm::dot(toT / d, fDir);
        if (align < 0.72f) continue;
        const f32 score = d * (1.05f - align);
        if (score < bestScore) {
            bestScore = score;
            best = &t;
        }
    }

    ImGui::SetNextWindowPos(ImVec2(18.0f, 18.0f), ImGuiCond_Always);
    ImGui::SetNextWindowBgAlpha(0.74f);
    constexpr ImGuiWindowFlags flags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize |
                                       ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoFocusOnAppearing |
                                       ImGuiWindowFlags_NoNav;
    if (ImGui::Begin("Simulature Ecological Inspector", nullptr, flags)) {
        ImGui::TextColored(ImVec4(0.18f, 0.92f, 1.0f, 1.0f), "SIMULATURE v19 — WOOD WIDE WEB X-RAY");
        ImGui::Separator();
        ImGui::Text("Season: %s   [F10 / N] Cycle", activeSeasonName());
        ImGui::TextColored(ImVec4(0.18f, 0.92f, 1.0f, 1.0f), "Cyan Pulses: Ectomycorrhizal Carbon Trade");
        ImGui::TextColored(ImVec4(1.00f, 0.64f, 0.16f, 1.0f), "Amber Pulses: Saprotrophic Nurse-Log N/P");
        ImGui::TextColored(ImVec4(0.28f, 0.68f, 1.0f, 1.0f), "Blue Stratum: Subsurface Creek Aquifer");

        if (best) {
            ImGui::Separator();
            const u32 sp = best->speciesFlags & 0xFFu;
            const bool isSnag = (best->speciesFlags & 0x100u) != 0u;
            const char* spName = (sp == 0u) ? "Pinus ponderosa (Ponderosa Pine)"
                               : (sp == 1u) ? "Calocedrus decurrens (Incense Cedar)"
                               : (sp == 2u) ? "Quercus kelloggii (Calif. Black Oak)"
                                            : "Alnus rhombifolia (Riparian White Alder)";
            ImGui::TextColored(ImVec4(0.95f, 0.92f, 0.72f, 1.0f), "Inspecting: %s%s", spName, isSnag ? " [Snag]" : "");
            ImGui::Text("Age: %.0f yrs | Height: %.1f m | DBH: %.2f m", best->age, best->height, best->dbh);
            ImGui::Text("Soil Moisture W: %.2f | Canopy Light I: %.2f", best->water, best->light);
            ImGui::Text("Wildfire Scar Height: %.2f m", best->fireCharH);
            ImGui::Text("Mycorrhizal Links: %u | Net C-Trade: %+.2f", best->cmnDeg, best->cmnCFlux);
        } else {
            ImGui::Separator();
            ImGui::TextDisabled("Aim at any tree within 40m to inspect its 200-yr ecology.");
        }
        ImGui::Separator();
        ImGui::TextDisabled("[M] Toggle X-Ray   [F10/N] Season   [F9] Time of Day");
    }
    ImGui::End();
}

void load(Scene& scene) {
    g_myceliumXRay = false;
    g_seasonIdx = 0;
    g_hasSavedFloorMat = false;
    g_hasSavedSeasonMats = false;
    g_xrayShowEntities.clear();
    g_xrayHideEntities.clear();
    g_hawkEntities.clear();
    g_dragonflyEntities.clear();
    g_butterflyEntities.clear();
    g_pulseEctoEntities.clear();
    g_pulseSaproEntities.clear();

    const auto hbinPath = resolveForestAsset("assets/simulature_forest/terrain_height.bin");
    if (g_heightfield.loadFromFile(hbinPath)) {
        AETHER_INFO("SimulatureForest", "Loaded millimeter-exact root-uplift heightfield (%ux%u) from %s",
                    g_heightfield.nx, g_heightfield.ny, hbinPath.string().c_str());
    } else {
        g_heightfield.loaded = false;
    }

    loadForestMetadata(resolveForestAsset("assets/simulature_forest/forest_metadata.bin"));
    loadMyceliumHighways(resolveForestAsset("assets/simulature_forest/mycelium_highways.bin"));

    const auto glbPath = resolveForestAsset("assets/simulature_forest/yosemite_forest.glb");
    GltfImportOptions opt{};
    opt.authoredMaterialsOnly = true;
    opt.autoPlayAnimations = false;
    if (!std::filesystem::is_regular_file(glbPath) ||
        !loadGltfScene(glbPath.string(), scene, glm::vec3(0.0f), 1.0f, opt)) {
        AETHER_ERROR("SimulatureForest",
                     "Missing or invalid Simulature Yosemite GLB at %s. Run export_simulature_forest_glb.py.",
                     glbPath.string().c_str());
        return;
    }

    u32 backlitCount = 0u;
    for (auto& entry : scene.materials()) {
        const std::string_view name(entry.name);
        if (name == "YosemiteAlpineCreek") {
            MaterialEntry water = materials::makeWater(entry.name);
            water.gpu.baseColor = glm::vec4(0.95f, 0.99f, 1.00f, 1.0f);
            water.gpu.roughness = 0.012f;
            water.gpu.ior = 1.333f;
            water.gpu.transmission = 1.0f;
            water.gpu.absorptionSigma = glm::vec4(0.24f, 0.092f, 0.064f, 0.0f);
            water.gpu.proceduralScale = 1.65f;
            water.gpu.normalStrength = 0.24f;
            entry.gpu = water.gpu;
        } else if (name == "PonderosaNeedles" || name == "IncenseCedarFoliage") {
            entry.gpu.flags = 0.12f;
            entry.gpu.transmission = 0.0f;
            entry.gpu.metallic = 0.0f;
            entry.gpu.roughness = 0.52f;
            entry.gpu.normalStrength = 1.0f;
            setDetailTag(entry.gpu, 7u);
            ++backlitCount;
        } else if (name == "BlackOakFoliage" || name == "RiparianAlderFoliage") {
            entry.gpu.flags = 0.16f;
            entry.gpu.transmission = 0.0f;
            entry.gpu.metallic = 0.0f;
            entry.gpu.roughness = 0.52f;
            entry.gpu.normalStrength = 1.10f;
            setDetailTag(entry.gpu, 7u);
            ++backlitCount;
        } else if (name == "SierraMeadowGrass" || name == "RiparianSedge") {
            entry.gpu.flags = 0.14f;
            entry.gpu.transmission = 0.0f;
            entry.gpu.metallic = 0.0f;
            entry.gpu.roughness = (name == "RiparianSedge") ? 0.62f : 0.72f;
            setDetailTag(entry.gpu, 7u);
            ++backlitCount;
        } else if (name == "YosemiteBrackenFern") {
            entry.gpu.flags = 0.16f;
            entry.gpu.transmission = 0.0f;
            entry.gpu.metallic = 0.0f;
            entry.gpu.roughness = 0.62f;
            setDetailTag(entry.gpu, 7u);
            ++backlitCount;
        } else if (name == "SierraManzanita") {
            entry.gpu.flags = 0.14f;
            entry.gpu.transmission = 0.0f;
            entry.gpu.metallic = 0.0f;
            entry.gpu.roughness = 0.66f;
            setDetailTag(entry.gpu, 7u);
            ++backlitCount;
        } else if (name == "ForestMossCushion") {
            entry.gpu.flags = 0.16f;
            entry.gpu.metallic = 0.0f;
            entry.gpu.roughness = 0.92f;
            setDetailTag(entry.gpu, 0u);
        } else if (name == "SierraWildflowers") {
            entry.gpu.flags = 0.38f;
            entry.gpu.transmission = 0.0f;
            entry.gpu.metallic = 0.0f;
            entry.gpu.roughness = 0.48f;
            setDetailTag(entry.gpu, 7u);
            ++backlitCount;
        } else if (name == "EmergentMushrooms") {
            entry.gpu.flags = 0.14f;
            entry.gpu.metallic = 0.0f;
            entry.gpu.roughness = 0.58f;
            setDetailTag(entry.gpu, 0u);
        } else if (name == "PonderosaJigsawBark" || name == "IncenseCedarBark" || name == "BlackOakBark") {
            entry.gpu.metallic = 0.0f;
            entry.gpu.roughness = 0.92f;
            entry.gpu.normalStrength = 1.35f;
            setDetailTag(entry.gpu, 0u);
        } else if (name == "YosemiteCedarTimber") {
            entry.gpu.metallic = 0.0f;
            entry.gpu.roughness = 0.88f;
            entry.gpu.normalStrength = 1.15f;
            setDetailTag(entry.gpu, 0u);
        } else if (name == "YosemiteForestFloor") {
            entry.gpu.metallic = 0.0f;
            entry.gpu.roughness = 0.94f;
            entry.gpu.normalStrength = 1.25f;
            setDetailTag(entry.gpu, 0u);
            g_savedFloorMat = entry.gpu;
            g_hasSavedFloorMat = true;
        } else if (name == "FallenPineDuff" || name == "CampCanvasTent") {
            entry.gpu.metallic = 0.0f;
            entry.gpu.roughness = 0.92f;
            setDetailTag(entry.gpu, 0u);
        } else if (name == "CampBrassLantern") {
            entry.gpu.metallic = 0.15f;
            entry.gpu.roughness = 0.22f;
            entry.gpu.emissive = glm::vec4(1.00f, 0.64f, 0.18f, 9500.0f);
            setDetailTag(entry.gpu, 0u);
        } else if (name == "SierraGranite" || name == "SubsurfaceBedrock") {
            entry.gpu.metallic = 0.0f;
            entry.gpu.roughness = 0.88f;
            entry.gpu.normalStrength = 1.35f;
            setDetailTag(entry.gpu, 0u);
        } else if (name == "PonderosaLimbBark" || name == "SierraDeadwood" || name == "PonderosaPineCones") {
            entry.gpu.metallic = 0.0f;
            entry.gpu.roughness = std::clamp(entry.gpu.roughness, 0.78f, 0.92f);
            setDetailTag(entry.gpu, 0u);
        } else if (name == "UndergroundRoots" || name == "MyceliumEcto" || name == "MyceliumSapro" ||
                   name == "MyceliumNetwork" || name == "SubsurfaceWaterTable") {
            entry.gpu.emissive = glm::vec4(0.0f);
            entry.gpu.metallic = 0.0f;
            entry.gpu.roughness = 0.55f;
        }
    }

    // One-time O(N) entity classification: cache X-Ray handles, animated wildlife, pulse orbs, & foreground Breeze wind!
    const auto& meshes = scene.meshes();
    auto& reg = scene.registry();
    u32 windAttached = 0u;
    for (Entity e : reg.view<MeshRenderer>()) {
        auto& mr = reg.get<MeshRenderer>(e);
        if (mr.meshId >= meshes.size()) continue;
        const std::string& mname = meshes[mr.meshId].name;

        if (mname == "UndergroundRoots" || mname == "MyceliumEcto" || mname == "MyceliumSapro" ||
            mname == "MyceliumNetwork" || mname == "SubsurfaceBedrock" || mname == "SubsurfaceWaterTable" ||
            mname == "MyceliumPulseEcto" || mname == "MyceliumPulseSapro") {
            mr.visible = false;
            mr.primaryVisible = false;
            mr.castShadows = false;
            g_xrayShowEntities.push_back(e);
            if (mname == "MyceliumPulseEcto") {
                g_pulseEctoEntities.push_back(e);
                if (!reg.has<VisualEffect>(e)) reg.emplace<VisualEffect>(e);
            } else if (mname == "MyceliumPulseSapro") {
                g_pulseSaproEntities.push_back(e);
                if (!reg.has<VisualEffect>(e)) reg.emplace<VisualEffect>(e);
            }
        } else if (mname.starts_with("MicroMid/FallenPineDuff_") || mname.starts_with("FallenPineDuff_") ||
                   mname.starts_with("SierraMeadowGrass_")) {
            g_xrayHideEntities.push_back(e);
        } else if (mname == "YosemiteAlpineCreek") {
            mr.castShadows = false;
        } else if (mname == "WildlifeHawk") {
            mr.castShadows = true;
            g_hawkEntities.push_back(e);
            if (!reg.has<VisualEffect>(e)) reg.emplace<VisualEffect>(e);
        } else if (mname == "WildlifeDragonfly") {
            mr.castShadows = false;
            g_dragonflyEntities.push_back(e);
            if (!reg.has<VisualEffect>(e)) reg.emplace<VisualEffect>(e);
        } else if (mname == "WildlifeButterfly") {
            mr.castShadows = false;
            g_butterflyEntities.push_back(e);
            if (!reg.has<VisualEffect>(e)) reg.emplace<VisualEffect>(e);
        } else if (windAttached < 2400u && reg.has<Transform>(e) &&
                   (mname.starts_with("PonderosaBoughProto_") || mname.starts_with("IncenseCedarBoughProto_") ||
                    mname.starts_with("BlackOakBoughProto_") || mname.starts_with("RiparianAlderBoughProto_"))) {
            // Attach ultra-lightweight Breeze sway to foreground/midground canopies (<34m from valley focal corridor)!
            const glm::vec3 p = reg.get<Transform>(e).position;
            if (std::abs(p.x) < 24.0f && p.z > -18.0f && p.z < 36.0f) {
                aether::wind::Breeze b{};
                b.kind = aether::wind::Breeze::Conifer;
                b.pivot = p;
                b.lever = glm::vec3(0.0f, 1.35f, 0.0f);
                b.frequency = 2.6f + 0.5f * std::sin(p.x * 0.7f + p.z * 0.9f);
                b.compliance = 0.0042f;
                reg.emplace<aether::wind::Breeze>(e, b);
                ++windAttached;
            }
        }
    }

    SceneEnvironment env{};
    applyOutdoorTimeOfDayPreset(env, 0);
    env.allowTimeOfDayCycle = true;
    env.timeOfDayPreset = 0;
    env.fogDensity = 0.0008f;
    env.fogHeightFalloff = 0.065f;

    env.defaultFStop = 8.0f;
    env.defaultShutterInv = 250.0f;
    env.defaultISO = 100.0f;
    env.defaultColorGrading = true;
    env.defaultColorContrast = 1.09f;
    env.defaultColorSaturation = 0.96f;
    env.defaultBloomStrength = 0.012f;
    env.interactiveRenderScale = 0.67f;

    auto atGround = [](f32 x, f32 z, f32 eyeH) -> glm::vec3 {
        return glm::vec3(x, terrainHeightWorld(x, z) + eyeH, z);
    };

    // Curated 8-Stop Yosemite Scenic Exploration Loop!
    env.cameraPresets = {
        {"01 Meadow Camp, Tent, Fire & Vehicles",  atGround(  0.6f, 39.2f, 2.25f), atGround(  1.2f,  6.0f,  4.4f), 22.0f, 8.0f, 0.0f, 0.0f, 20.25f},
        {"02 Rocky Alpine Stream & Cedar Bridge",  atGround( -5.6f, 19.6f, 1.45f), atGround(  4.2f, 13.0f,  1.2f), 24.0f, 8.0f, 0.0f, 0.0f, 20.25f},
        {"03 Upstream Granite Waterfall Cascade",  atGround(-10.2f, 18.8f, 1.85f), atGround(-16.5f, 15.2f,  0.9f), 26.0f, 8.0f, 0.0f, 0.0f, 20.25f},
        {"04 Hero Pine Bark, Roots & Wolf Lichen", atGround( -9.2f, -0.6f, 1.35f), atGround(-11.8f, -4.4f,  0.9f), 30.0f, 5.6f, 0.0f, 0.0f, 20.25f},
        {"05 Old-Growth Black Oaks & Lupines",     atGround(-10.2f, 13.5f, 1.65f), atGround(  5.0f, -4.0f,  2.2f), 24.0f, 8.0f, 0.0f, 0.0f, 20.25f},
        {"06 Crown Shyness — Looking Up",          atGround( -4.2f,-10.5f, 1.80f), atGround( -4.0f,-11.2f, 26.0f), 14.0f, 8.0f, 0.0f, 0.0f, 20.25f},
        {"07 Subsurface Mycelium Overlook (M)",    atGround(  0.0f, 22.0f,16.00f), atGround(  0.0f, -6.0f, -0.8f), 22.0f, 8.0f, 0.0f, 0.0f, 20.25f},
        {"08 Wood Wide Web Mother-Tree Roots (M)", atGround( -7.8f,  2.2f, 3.10f), atGround(-11.8f, -4.4f, -0.6f), 24.0f, 8.0f, 0.0f, 0.0f, 20.25f},
    };

    const auto& first = env.cameraPresets.front();
    const glm::vec3 dir = glm::normalize(first.target - first.position);
    env.defaultCamPos = first.position;
    env.defaultOrbitTarget = first.target;
    env.defaultYawDeg = glm::degrees(std::atan2(dir.z, dir.x));
    env.defaultPitchDeg = glm::degrees(std::asin(std::clamp(dir.y, -0.99f, 0.99f)));
    env.defaultFocalMm = first.focalMm;
    env.defaultSensorHeightMm = first.sensorHeightMm;
    env.defaultFocusDist = glm::length(first.target - first.position);

    env.hasPlayerSpawn = true;
    env.playerSpawnPos = atGround(0.8f, 33.4f, 0.08f);
    env.playerSpawnYawRad = glm::pi<f32>();

    env.vehicleSpawns = {
        {2u, atGround( 0.9f, 26.8f, 0.0f), 3.02f},
        {0u, atGround(-4.2f, 28.6f, 0.0f), 3.35f},
        {1u, atGround( 5.8f, 28.4f, 0.0f), 2.78f},
    };

    const glm::vec3 campPos = atGround(-1.5f, 30.8f, 0.0f);
    env.campfireSpawns.push_back({campPos, 8200.0f});
    scene.spawnCampfireRingFixture(campPos, 8200.0f);

    scene.environment() = std::move(env);
    AETHER_INFO("SimulatureForest",
                "Loaded Simulature v19 High-Perf Ecological Forest (%zu meshes, %u backlit mats, %u Breeze canopies, %zu trees in HUD, %zu+%zu pulse highways, %zu wildlife)",
                scene.meshes().size(), backlitCount, windAttached, g_treeMeta.size(),
                g_ectoHighways.size(), g_saproHighways.size(),
                g_hawkEntities.size() + g_dragonflyEntities.size() + g_butterflyEntities.size());
}

} // namespace aether::simulature_forest
