#pragma once

#include "scene/scene.hpp"

namespace aether::simulature_forest {

inline constexpr ShowcaseSceneId kWorldSceneId =
    static_cast<ShowcaseSceneId>(static_cast<u32>(ShowcaseSceneId::WorldPluginBase) + 1u);

void load(Scene& scene);
void shutdown();

// Per-frame living forest update: Breeze wind sway, soaring hawks, creek dragonflies,
// meadow butterflies, animated X-Ray bioluminescent mycelium nutrient pulses, & spatial wilderness audio.
// Returns true if dynamic actors or wind moved this frame.
bool update(Scene& scene, const glm::vec3& eyePos, const glm::vec3& eyeFwd, f32 dt, f32 totalTime, bool audioAllowed);

bool setMyceliumXRay(Scene& scene, bool enable);
bool isMyceliumXRayEnabled();

// Season / Atmosphere ecology toggle (0 = Late Spring/Summer, 1 = Golden Autumn Black Oaks, 2 = Crisp Morning Mist)
bool setSeason(Scene& scene, int seasonIdx);
int activeSeason();
const char* activeSeasonName();

// Sleek translucent Ecological & Wood Wide Web Inspector overlay (active when X-Ray [M] is on)
void drawInspectorHud(const glm::vec3& eyePos, const glm::vec3& eyeFwd);

// Exact stream surface height & lateral distance to creek centerline (for water-wading splash footsteps!)
f32 creekWaterHeightWorld(f32 x, f32 zWorld, f32& outDistToCreek);

} // namespace aether::simulature_forest
