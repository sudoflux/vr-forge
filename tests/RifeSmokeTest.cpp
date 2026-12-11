// Standalone check that the RIFE model loads and really interpolates, with timings.
// Needs no game and no headset:
//
//   rife-smoke-test <model_dir> [width height] [--cpu] [--require-gpu] [--runs N]
//
// Two frames of a procedural texture are generated a known distance apart, so the exact
// in-between frame is known. The model's output has to land much closer to that frame than
// a plain 50/50 blend does; a blend is what a broken warp or wrong weights degrade to.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "mods/vr/rife/RifeNet.hpp"

namespace {

constexpr float SHIFT_X = 8.0f;
constexpr float SHIFT_Y = 4.0f;
constexpr int MARGIN = 32; // the frame edge has no data to warp from, so it is not scored

float texture(float x, float y, int channel) {
    const float phase = 1.7f * channel;

    float v = 0.5f;
    v += 0.20f * std::sin(x * 0.045f + phase) * std::cos(y * 0.060f - phase);
    v += 0.15f * std::sin((x + y) * 0.110f + 0.5f * phase);
    v += 0.10f * std::cos(x * 0.230f - y * 0.170f + phase);
    v += 0.05f * std::sin(x * 0.610f) * std::sin(y * 0.570f);

    return std::clamp(v, 0.0f, 1.0f);
}

// The texture moved by (dx, dy) pixels.
std::vector<float> make_frame(int width, int height, float dx, float dy) {
    std::vector<float> planes((size_t)3 * width * height);

    for (int c = 0; c < 3; ++c) {
        float* plane = planes.data() + (size_t)c * width * height;

        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                plane[(size_t)y * width + x] = texture(x - dx, y - dy, c);
            }
        }
    }

    return planes;
}

double interior_mean_abs_error(const std::vector<float>& lhs, const std::vector<float>& rhs, int width, int height) {
    double sum = 0.0;
    size_t count = 0;

    for (int c = 0; c < 3; ++c) {
        const size_t base = (size_t)c * width * height;

        for (int y = MARGIN; y < height - MARGIN; ++y) {
            for (int x = MARGIN; x < width - MARGIN; ++x) {
                const size_t i = base + (size_t)y * width + x;
                sum += std::fabs((double)lhs[i] - (double)rhs[i]);
                ++count;
            }
        }
    }

    return count != 0 ? sum / (double)count : 0.0;
}

double elapsed_ms(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <model_dir> [width height] [--cpu] [--require-gpu] [--runs N]\n", argv[0]);
        return 2;
    }

    const std::filesystem::path model_dir{argv[1]};
    int width = 256;
    int height = 256;
    int runs = 5;
    bool force_cpu = false;
    bool require_gpu = false;

    std::vector<int> sizes{};
    for (int i = 2; i < argc; ++i) {
        if (std::strcmp(argv[i], "--cpu") == 0) {
            force_cpu = true;
        } else if (std::strcmp(argv[i], "--require-gpu") == 0) {
            require_gpu = true;
        } else if (std::strcmp(argv[i], "--runs") == 0 && i + 1 < argc) {
            runs = std::atoi(argv[++i]);
        } else {
            sizes.push_back(std::atoi(argv[i]));
        }
    }

    if (sizes.size() == 2) {
        width = sizes[0];
        height = sizes[1];
    } else if (!sizes.empty()) {
        std::fprintf(stderr, "width and height must be given together\n");
        return 2;
    }

    if (width < 4 * MARGIN || height < 4 * MARGIN || runs < 1 || (force_cpu && require_gpu)) {
        std::fprintf(stderr, "invalid arguments (minimum size is %dx%d)\n", 4 * MARGIN, 4 * MARGIN);
        return 2;
    }

    vrmod::rife::NetOptions options{};
    options.use_gpu = !force_cpu;
    options.allow_cpu_fallback = !require_gpu;

    vrmod::rife::Net net{};
    std::string error{};

    const auto load_start = std::chrono::steady_clock::now();
    if (!net.load(model_dir, options, error)) {
        std::fprintf(stderr, "FAIL: load: %s\n", error.c_str());
        return 1;
    }

    std::printf("device: %s (%s)\n", net.device_name().c_str(), net.uses_gpu() ? "Vulkan" : "CPU");
    std::printf("load: %.1f ms\n", elapsed_ms(load_start));
    std::printf("frame: %dx%d\n", width, height);

    const auto frame_a = make_frame(width, height, 0.0f, 0.0f);
    const auto frame_b = make_frame(width, height, SHIFT_X, SHIFT_Y);
    const auto truth = make_frame(width, height, SHIFT_X * 0.5f, SHIFT_Y * 0.5f);

    std::vector<float> blend(frame_a.size());
    for (size_t i = 0; i < blend.size(); ++i) {
        blend[i] = 0.5f * (frame_a[i] + frame_b[i]);
    }

    std::vector<float> out(frame_a.size());
    std::vector<double> times{};

    for (int run = 0; run < runs + 1; ++run) {
        const auto start = std::chrono::steady_clock::now();

        if (!net.interpolate(frame_a.data(), frame_b.data(), width, height, 0.5f, out.data(), error)) {
            std::fprintf(stderr, "FAIL: interpolate: %s\n", error.c_str());
            return 1;
        }

        const double ms = elapsed_ms(start);
        if (run == 0) {
            std::printf("first run (includes warm-up): %.1f ms\n", ms);
        } else {
            times.push_back(ms);
        }
    }

    std::sort(times.begin(), times.end());
    std::printf("interpolate: median %.1f ms, best %.1f ms over %d runs\n", times[times.size() / 2], times.front(), runs);

    for (const float v : out) {
        if (!std::isfinite(v) || v < -0.25f || v > 1.25f) {
            std::fprintf(stderr, "FAIL: output value %f is outside the expected range\n", v);
            return 1;
        }
    }

    const double model_error = interior_mean_abs_error(out, truth, width, height);
    const double blend_error = interior_mean_abs_error(blend, truth, width, height);

    std::printf("error vs true in-between frame: model %.5f, plain blend %.5f\n", model_error, blend_error);

    if (!(model_error < 0.5 * blend_error)) {
        std::fprintf(stderr, "FAIL: the model is not clearly better than a plain blend\n");
        return 1;
    }

    std::printf("PASS\n");
    return 0;
}
