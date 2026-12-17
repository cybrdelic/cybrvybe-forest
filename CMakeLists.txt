cmake_minimum_required(VERSION 3.24)
project(cybrvybe_forest VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Locate cybrvybe-engine (submodule deps/cybrvybe-engine, sibling ../cybrvybe-engine, or explicit override)
set(_default_engine_dir "${CMAKE_CURRENT_SOURCE_DIR}/deps/cybrvybe-engine")
if(NOT EXISTS "${_default_engine_dir}/CMakeLists.txt")
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../cybrvybe-engine/CMakeLists.txt")
        set(_default_engine_dir "${CMAKE_CURRENT_SOURCE_DIR}/../cybrvybe-engine")
    elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../cybrvybe-isla/CMakeLists.txt")
        set(_default_engine_dir "${CMAKE_CURRENT_SOURCE_DIR}/../cybrvybe-isla")
    endif()
endif()
set(CYBRVYBE_ENGINE_DIR "${_default_engine_dir}" CACHE PATH "Path to cybrvybe-engine repository")
if(NOT EXISTS "${CYBRVYBE_ENGINE_DIR}/CMakeLists.txt")
    message(FATAL_ERROR "cybrvybe-engine not found at ${CYBRVYBE_ENGINE_DIR}. Set -DCYBRVYBE_ENGINE_DIR=<path>.")
endif()

# Prefer standalone sibling cybr-motion when available
if(NOT CYBR_MOTION_DIR AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../cybr-motion/CMakeLists.txt")
    set(CYBR_MOTION_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../cybr-motion" CACHE PATH "Path to cybr-motion library")
endif()

# Embed cybrvybe-engine strictly world-free (zero Isla Vista or built-in world modules compiled into aether_core!)
set(AETHER_WITH_ISLA_VISTA OFF CACHE BOOL "" FORCE)
set(AETHER_WITH_YOSEMITE_FOREST OFF CACHE BOOL "" FORCE)
set(AETHER_BUILD_APPS OFF CACHE BOOL "" FORCE)
add_subdirectory("${CYBRVYBE_ENGINE_DIR}" "${CMAKE_BINARY_DIR}/_deps/cybrvybe-engine-build")

add_executable(cybrvybe_forest
    src/main.cpp
    src/yosemite_forest/module.cpp
    src/yosemite_forest/world_module.cpp
)
target_include_directories(cybrvybe_forest PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
)
target_compile_definitions(cybrvybe_forest PRIVATE
    CYBRVYBE_WORLD_ROOT_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
)
target_link_libraries(cybrvybe_forest PRIVATE aether_core)
if(MSVC)
    target_compile_options(cybrvybe_forest PRIVATE /W3 /O2 /MP /EHsc)
    target_link_options(cybrvybe_forest PRIVATE /INCREMENTAL)
endif()

aether_stage_runtime_deps(cybrvybe_forest)
