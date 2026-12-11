#pragma once

// RIFE v4 flownet wrapper around ncnn.
//
// Deliberately free of D3D12 and Windows headers so the same source builds into the
// backend DLL and into tests/RifeSmokeTest.cpp, which can run without a game or headset.

#include <filesystem>
#include <memory>
#include <string>

namespace vrmod::rife {

struct NetOptions {
    // Run on a Vulkan compute device when ncnn finds one.
    bool use_gpu{true};
    // When use_gpu is set but no Vulkan device exists: load on the CPU instead of failing.
    // The CPU path is far too slow for real time; it exists for tests.
    bool allow_cpu_fallback{false};
    // fp16 storage on the GPU path (matches rife-ncnn-vulkan). Ignored on the CPU.
    bool use_fp16{true};
    int cpu_threads{1};
};

class Net {
public:
    Net();
    ~Net();

    Net(const Net&) = delete;
    Net& operator=(const Net&) = delete;

    // Loads flownet.param / flownet.bin from model_dir. Slow on the GPU path (it builds every
    // compute pipeline), so call it off the render thread. Returns false and fills error on failure.
    bool load(const std::filesystem::path& model_dir, const NetOptions& options, std::string& error);

    // Interpolates between two frames.
    // a, b and out are planar float RGB: 3 * width * height values in [0, 1], laid out as
    // all of R, then all of G, then all of B, each plane row-major.
    // timestep is the position between a (0) and b (1).
    // Any size works; frames are padded internally to a multiple of 32.
    bool interpolate(const float* a, const float* b, int width, int height, float timestep, float* out, std::string& error);

    bool is_loaded() const;
    bool uses_gpu() const;
    // GPU name as reported by Vulkan, or "CPU".
    const std::string& device_name() const;

private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};

} // namespace vrmod::rife
