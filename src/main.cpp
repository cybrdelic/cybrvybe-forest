#include "app_entry.hpp"
#include "scene/world_module.hpp"

#include <string_view>
#include <vector>

namespace aether::simulature_forest {
void registerWorldModule();
}

int main(int argc, char** argv) {
    aether::simulature_forest::registerWorldModule();

    // Default to Yosemite Forest when launched directly without an explicit scene or self-test flag.
    bool hasTarget = false;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--scene" || arg == "--gltf" || arg == "--scene-pack" ||
            arg == "--self-test" || arg == "--studio-tour" || arg == "--headless-physics") {
            hasTarget = true;
            break;
        }
    }
    if (hasTarget) {
        return aether::runAetherApp(argc, argv);
    }

    std::vector<char*> args(argv, argv + argc);
    char flagScene[] = "--scene";
    char defaultWorld[] = "simulature-forest";
    args.push_back(flagScene);
    args.push_back(defaultWorld);
    return aether::runAetherApp(static_cast<int>(args.size()), args.data());
}
