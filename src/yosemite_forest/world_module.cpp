#include "scene/world_module.hpp"
#include "yosemite_forest/module.hpp"
#include "scene/scene.hpp"

#include <GLFW/glfw3.h>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>

namespace aether::simulature_forest {

namespace {

class YosemiteForestWorldModule final : public IWorldModule {
public:
    YosemiteForestWorldModule() {
        m_profile.id = "simulature-forest";
        m_profile.displayName = "Simulature - Yosemite Forest";
        m_profile.saveSubdir = "SimulatureForest";
        m_profile.isOpenWorld = true;
        m_profile.fullBodyFirstPerson = true;
        m_profile.hasStreetNpcsAndTraffic = false;
        m_profile.hasCoastalAtmosphere = false;
        m_profile.hasStreetClusters = false;
        m_profile.skipFoliagePhysicsBvh = true;
        m_profile.useStagedBreezeFlush = true;
        m_profile.useDiskBvhCache = false;
        m_profile.enableFallRescue = false;
        m_profile.keepVfxResident = true;
        m_profile.useProxyCollapseSlab = true;
        m_profile.enableHairOceanWind = false;
        m_profile.hasOutdoorFootsteps = true;
        m_profile.useAlternateFirearms = true;
        m_profile.allowStudioAutoReload = false;
        m_profile.dryRefitBudget = 256u;
    }

    ShowcaseSceneId id() const override { return ShowcaseSceneId::SimulatureForest; }
    const WorldProfile& profile() const override { return m_profile; }

    std::vector<std::string_view> cliAliases() const override {
        return {"simulature-forest", "simulature_forest", "simulature", "yosemite", "forest"};
    }

    void load(Scene& scene) override {
        simulature_forest::load(scene);
    }

    void shutdown() override {
        simulature_forest::shutdown();
    }

    bool sampleWaterHeight(f32 x, f32 zWorld, f32& outWaterY, f32& outDist) const override {
        outWaterY = simulature_forest::creekWaterHeightWorld(x, zWorld, outDist);
        return true;
    }

    std::filesystem::path resolveWorldAsset(std::string_view logicalRelPath) const override {
        namespace fs = std::filesystem;
#ifdef CYBRVYBE_WORLD_ROOT_DIR
        const fs::path worldRoot(CYBRVYBE_WORLD_ROOT_DIR);
        const fs::path cand = worldRoot / "assets" / fs::path(logicalRelPath);
        if (fs::is_regular_file(cand)) return fs::absolute(cand).lexically_normal();
#endif
        const fs::path cwdCand = fs::path("assets") / fs::path(logicalRelPath);
        if (fs::is_regular_file(cwdCand)) return fs::absolute(cwdCand).lexically_normal();
        return {};
    }

    bool onTick(Scene& scene, const glm::vec3& eyePos, const glm::vec3& eyeFwd,
                f32 dt, f32 totalTime, bool audioAllowed) override {
        return simulature_forest::update(scene, eyePos, eyeFwd, dt, totalTime, audioAllowed);
    }

    void onHudDraw(const glm::vec3& eyePos, const glm::vec3& eyeFwd) override {
        simulature_forest::drawInspectorHud(eyePos, eyeFwd);
    }

    bool onKeyToggle(Scene& scene, int glfwKey, bool inVehicle, std::string& outNotice, bool& outRequestSync) override {
        if (glfwKey == GLFW_KEY_M) {
            const bool next = !simulature_forest::isMyceliumXRayEnabled();
            simulature_forest::setMyceliumXRay(scene, next);
            outNotice = next
                ? "Wood Wide Web X-Ray: ON   [M] Toggle   [F10/N] Season"
                : "Wood Wide Web X-Ray: OFF";
            outRequestSync = true;
            return true;
        }
        if (glfwKey == GLFW_KEY_F10 || (!inVehicle && glfwKey == GLFW_KEY_N)) {
            simulature_forest::setSeason(scene, (simulature_forest::activeSeason() + 1) % 3);
            outNotice = std::string("Season: ") + simulature_forest::activeSeasonName() + "   [F10 / N] Cycle";
            outRequestSync = true;
            return true;
        }
        return false;
    }

    bool onDaemonCommand(Scene& scene, std::string_view cmd, std::string_view args, std::string& outReply) override {
        if (cmd == "xray") {
            const int xon = std::atoi(std::string(args).c_str());
            const bool ok = simulature_forest::setMyceliumXRay(scene, xon != 0);
            outReply = std::string(ok ? "OK" : "ERR") + " xray " + (xon ? "1" : "0");
            return true;
        }
        if (cmd == "season") {
            const int sidx = std::atoi(std::string(args).c_str());
            const bool ok = simulature_forest::setSeason(scene, sidx);
            outReply = std::string(ok ? "OK" : "ERR") + " season " +
                       std::to_string(simulature_forest::activeSeason()) + " " +
                       simulature_forest::activeSeasonName();
            return true;
        }
        return false;
    }

private:
    WorldProfile m_profile;
};

} // namespace

void registerWorldModule() {
    WorldRegistry::instance().registerModule(std::make_unique<YosemiteForestWorldModule>());
}

} // namespace aether::simulature_forest
