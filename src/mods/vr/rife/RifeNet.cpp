#ifndef NOMINMAX
#define NOMINMAX
#endif

#include "RifeNet.hpp"
#include "RifeWarp.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <mutex>

#include <gpu.h>
#include <net.h>

namespace vrmod::rife {
namespace {

// ncnn owns one process-wide Vulkan instance. Every Net must be gone before it is destroyed,
// so count the users and tear it down with the last one instead of leaving it to static
// destruction at process exit.
std::mutex g_gpu_mutex{};
int g_gpu_users{0};

bool acquire_gpu() {
    std::scoped_lock _{g_gpu_mutex};

    if (g_gpu_users == 0 && ncnn::create_gpu_instance() != 0) {
        return false;
    }

    ++g_gpu_users;
    return true;
}

void release_gpu() {
    std::scoped_lock _{g_gpu_mutex};

    if (g_gpu_users > 0 && --g_gpu_users == 0) {
        ncnn::destroy_gpu_instance();
    }
}

std::string to_utf8(const std::filesystem::path& path) {
    const auto u8 = path.u8string();
    return std::string{u8.begin(), u8.end()};
}

// ncnn's path overloads go through fopen, which mangles non-ASCII paths on Windows.
FILE* open_for_read(const std::filesystem::path& path) {
#ifdef _WIN32
    FILE* fp = nullptr;
    if (_wfopen_s(&fp, path.c_str(), L"rb") != 0) {
        return nullptr;
    }
    return fp;
#else
    return std::fopen(path.c_str(), "rb");
#endif
}

constexpr int PAD_MULTIPLE = 32;

int pad_up(int value) {
    return (value + PAD_MULTIPLE - 1) / PAD_MULTIPLE * PAD_MULTIPLE;
}

// Copies planar RGB into a zero-padded ncnn::Mat (same padding as rife-ncnn-vulkan).
ncnn::Mat to_padded_mat(const float* planes, int width, int height, int padded_width, int padded_height) {
    ncnn::Mat mat(padded_width, padded_height, 3);
    if (mat.empty()) {
        return mat;
    }

    mat.fill(0.0f);

    const size_t plane_size = (size_t)width * (size_t)height;
    for (int c = 0; c < 3; ++c) {
        ncnn::Mat channel = mat.channel(c);
        const float* src = planes + plane_size * c;

        for (int y = 0; y < height; ++y) {
            std::memcpy(channel.row(y), src + (size_t)y * width, sizeof(float) * width);
        }
    }

    return mat;
}

} // namespace

struct Net::Impl {
    std::unique_ptr<ncnn::Net> net{};
    bool loaded{false};
    bool holds_gpu{false};
    bool uses_gpu{false};
    std::string device_name{"CPU"};
    std::mutex run_mutex{};

    ~Impl() {
        // The net has to release its Vulkan objects before the instance can go away.
        net.reset();

        if (holds_gpu) {
            release_gpu();
        }
    }
};

Net::Net() = default;
Net::~Net() = default;

bool Net::load(const std::filesystem::path& model_dir, const NetOptions& options, std::string& error) {
    m_impl.reset();

    auto impl = std::make_unique<Impl>();
    int gpu_index = -1;

    if (options.use_gpu) {
        if (acquire_gpu()) {
            impl->holds_gpu = true;

            if (ncnn::get_gpu_count() > 0) {
                gpu_index = ncnn::get_default_gpu_index();
                impl->uses_gpu = true;
                impl->device_name = ncnn::get_gpu_info(gpu_index).device_name();
            }
        }

        if (!impl->uses_gpu && !options.allow_cpu_fallback) {
            error = "no Vulkan compute device available";
            return false;
        }
    }

    // Same settings rife-ncnn-vulkan uses for this model.
    ncnn::Option opt{};
    opt.num_threads = (std::max)(1, options.cpu_threads);
    opt.use_vulkan_compute = impl->uses_gpu;
    opt.use_fp16_packed = impl->uses_gpu && options.use_fp16;
    opt.use_fp16_storage = impl->uses_gpu && options.use_fp16;
    opt.use_fp16_arithmetic = false;
    opt.use_int8_storage = true;

    impl->net = std::make_unique<ncnn::Net>();
    impl->net->opt = opt;

    if (impl->uses_gpu) {
        impl->net->set_vulkan_device(gpu_index);
    }

    if (impl->net->register_custom_layer("rife.Warp", create_warp_layer) != 0) {
        error = "failed to register the rife.Warp layer";
        return false;
    }

    const auto param_path = model_dir / "flownet.param";
    const auto bin_path = model_dir / "flownet.bin";

    {
        FILE* fp = open_for_read(param_path);
        if (fp == nullptr) {
            error = "cannot open " + to_utf8(param_path);
            return false;
        }

        const int ret = impl->net->load_param(fp);
        std::fclose(fp);

        if (ret != 0) {
            error = "ncnn rejected " + to_utf8(param_path) + " (code " + std::to_string(ret) + ")";
            return false;
        }
    }

    {
        FILE* fp = open_for_read(bin_path);
        if (fp == nullptr) {
            error = "cannot open " + to_utf8(bin_path);
            return false;
        }

        const int ret = impl->net->load_model(fp);
        std::fclose(fp);

        if (ret != 0) {
            error = "ncnn rejected " + to_utf8(bin_path) + " (code " + std::to_string(ret) + ")";
            return false;
        }
    }

    impl->loaded = true;
    m_impl = std::move(impl);
    return true;
}

bool Net::interpolate(const float* a, const float* b, int width, int height, float timestep, float* out, std::string& error) {
    if (!is_loaded()) {
        error = "model is not loaded";
        return false;
    }

    if (a == nullptr || b == nullptr || out == nullptr || width <= 0 || height <= 0) {
        error = "invalid frame arguments";
        return false;
    }

    timestep = std::clamp(timestep, 0.0f, 1.0f);

    const int padded_width = pad_up(width);
    const int padded_height = pad_up(height);

    const ncnn::Mat in0 = to_padded_mat(a, width, height, padded_width, padded_height);
    const ncnn::Mat in1 = to_padded_mat(b, width, height, padded_width, padded_height);

    ncnn::Mat timestep_plane(padded_width, padded_height, 1);
    if (in0.empty() || in1.empty() || timestep_plane.empty()) {
        error = "out of memory preparing the input frames";
        return false;
    }

    timestep_plane.fill(timestep);

    ncnn::Mat result{};

    {
        std::scoped_lock _{m_impl->run_mutex};

        ncnn::Extractor ex = m_impl->net->create_extractor();

        if (ex.input("in0", in0) != 0 || ex.input("in1", in1) != 0 || ex.input("in2", timestep_plane) != 0) {
            error = "ncnn rejected the input blobs";
            return false;
        }

        const int ret = ex.extract("out0", result);
        if (ret != 0) {
            error = "inference failed (code " + std::to_string(ret) + ")";
            return false;
        }
    }

    if (result.empty() || result.c != 3 || result.w < width || result.h < height || result.elempack != 1 || result.elemsize != sizeof(float)) {
        error = "inference produced an unexpected output shape";
        return false;
    }

    const size_t plane_size = (size_t)width * (size_t)height;
    for (int c = 0; c < 3; ++c) {
        const ncnn::Mat channel = result.channel(c);
        float* dst = out + plane_size * c;

        for (int y = 0; y < height; ++y) {
            std::memcpy(dst + (size_t)y * width, channel.row(y), sizeof(float) * width);
        }
    }

    return true;
}

bool Net::is_loaded() const {
    return m_impl != nullptr && m_impl->loaded;
}

bool Net::uses_gpu() const {
    return m_impl != nullptr && m_impl->uses_gpu;
}

const std::string& Net::device_name() const {
    static const std::string none{"none"};
    return m_impl != nullptr ? m_impl->device_name : none;
}

} // namespace vrmod::rife
