#ifndef NOMINMAX
#define NOMINMAX
#endif

#include "RIFEInference.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <optional>

#include <spdlog/spdlog.h>

#include "Framework.hpp"
#include "rife/RifeNet.hpp"

namespace vrmod {
namespace {

std::string to_utf8(const std::filesystem::path& path) {
    const auto u8 = path.u8string();
    return std::string{u8.begin(), u8.end()};
}

// Directory holding this DLL (UEVRBackend.dll), not the game's executable.
std::optional<std::filesystem::path> get_own_module_directory() {
    static const int anchor = 0;

    HMODULE self = nullptr;
    if (!GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            reinterpret_cast<LPCWSTR>(&anchor),
            &self) ||
        self == nullptr) {
        return std::nullopt;
    }

    std::wstring buffer(MAX_PATH, L'\0');

    for (;;) {
        const DWORD length = GetModuleFileNameW(self, buffer.data(), static_cast<DWORD>(buffer.size()));
        if (length == 0) {
            return std::nullopt;
        }

        if (length < buffer.size()) {
            buffer.resize(length);
            break;
        }

        if (buffer.size() >= 32768) {
            return std::nullopt;
        }

        buffer.resize(buffer.size() * 2);
    }

    return std::filesystem::path{buffer}.parent_path();
}

// Looks for models/rife-v4.6 beside the DLL (the build copies it there), then in the
// UnrealVRMod folder shared by every game.
std::optional<std::filesystem::path> find_model_directory(std::string& searched) {
    std::vector<std::filesystem::path> candidates{};

    if (const auto own_dir = get_own_module_directory()) {
        candidates.push_back(*own_dir / "models" / "rife-v4.6");
    }

    candidates.push_back(Framework::get_persistent_dir().parent_path() / "models" / "rife-v4.6");

    for (const auto& candidate : candidates) {
        std::error_code ec{};
        if (std::filesystem::exists(candidate / "flownet.param", ec) && std::filesystem::exists(candidate / "flownet.bin", ec)) {
            return candidate;
        }

        if (!searched.empty()) {
            searched += "; ";
        }
        searched += to_utf8(candidate);
    }

    return std::nullopt;
}

double elapsed_ms(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

} // namespace

// ============================================================================
// RIFEInference Implementation
// ============================================================================

RIFEInference::RIFEInference()
    : m_net{std::make_unique<rife::Net>()} {
    m_fence_event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (m_fence_event == nullptr) {
        SPDLOG_ERROR("[RIFE] Failed to create fence event");
    }
}

RIFEInference::~RIFEInference() {
    // The loader uses m_net, so it has to finish before anything is torn down.
    if (m_loader.joinable()) {
        m_loader.join();
    }

    release_d3d12_resources();

    if (m_fence_event != nullptr) {
        CloseHandle(m_fence_event);
        m_fence_event = nullptr;
    }
}

bool RIFEInference::initialize(
    ID3D12Device* device,
    ID3D12CommandQueue* queue,
    const Config& config) {

    if (device == nullptr || queue == nullptr) {
        SPDLOG_ERROR("[RIFE] No D3D12 device or command queue");
        return false;
    }

    if (config.width == 0 || config.height == 0) {
        SPDLOG_ERROR("[RIFE] Invalid resolution: {}x{}", config.width, config.height);
        return false;
    }

    if (config.eye_count != 1 && config.eye_count != 2) {
        SPDLOG_ERROR("[RIFE] Invalid eye count: {}", config.eye_count);
        return false;
    }

    if (model_state() == ModelState::Failed) {
        // The loader already logged why.
        return false;
    }

    release_d3d12_resources();

    m_device = device;
    m_queue = queue;
    m_config = config;
    m_config.interpolation_fraction = std::clamp(config.interpolation_fraction, 0.05f, 0.95f);

    // Create fence for synchronization
    const HRESULT hr = device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&m_fence));
    if (FAILED(hr)) {
        SPDLOG_ERROR("[RIFE] Failed to create fence: HRESULT={:#010x}", static_cast<uint32_t>(hr));
        release_d3d12_resources();
        return false;
    }

    // Prepare inference buffers
    if (!prepare_inference_buffers()) {
        SPDLOG_ERROR("[RIFE] Failed to prepare inference buffers");
        release_d3d12_resources();
        return false;
    }

    m_d3d12_ready = true;

    // Loading builds every Vulkan compute pipeline and can take seconds, so it never runs here.
    start_model_load();

    SPDLOG_INFO("[RIFE] Attached to D3D12: {}x{} eyes={} fp16={}",
        m_config.width, m_config.height, m_config.eye_count, m_config.use_fp16);

    return true;
}

void RIFEInference::release_d3d12_resources() {
    m_d3d12_ready = false;

    for (auto& handle : m_shared_handles) {
        if (handle != nullptr) {
            CloseHandle(handle);
            handle = nullptr;
        }
    }

    for (auto& buffer : m_input_buffers) {
        buffer.Reset();
    }

    m_pipeline.reset();
    m_fence.Reset();
    m_fence_value = 0;
    m_queue.Reset();
    m_device.Reset();
}

void RIFEInference::start_model_load() {
    auto expected = ModelState::NotStarted;
    if (!m_model_state.compare_exchange_strong(expected, ModelState::Loading)) {
        return; // already loading, loaded or failed
    }

    m_loader = std::thread{&RIFEInference::load_model_worker, this, m_config.use_fp16};
}

void RIFEInference::load_model_worker(bool use_fp16) {
    try {
        std::string searched{};
        const auto model_dir = find_model_directory(searched);

        if (!model_dir) {
            SPDLOG_ERROR("[RIFE] Model files flownet.param/flownet.bin not found. Looked in: {}", searched);
            m_model_state.store(ModelState::Failed, std::memory_order_release);
            return;
        }

        SPDLOG_INFO("[RIFE] Loading model from {}", to_utf8(*model_dir));

        // Real-time use needs the GPU; the CPU path is orders of magnitude too slow.
        rife::NetOptions options{};
        options.use_gpu = true;
        options.allow_cpu_fallback = false;
        options.use_fp16 = use_fp16;

        std::string error{};
        const auto load_start = std::chrono::steady_clock::now();

        if (!m_net->load(*model_dir, options, error)) {
            SPDLOG_ERROR("[RIFE] Failed to load model: {}", error);
            m_model_state.store(ModelState::Failed, std::memory_order_release);
            return;
        }

        SPDLOG_INFO("[RIFE] Model loaded on {} in {:.0f} ms", m_net->device_name(), elapsed_ms(load_start));

        if (!run_self_test(error)) {
            SPDLOG_ERROR("[RIFE] Self-test failed: {}", error);
            m_model_state.store(ModelState::Failed, std::memory_order_release);
            return;
        }

        m_model_state.store(ModelState::Ready, std::memory_order_release);
    } catch (const std::exception& e) {
        SPDLOG_ERROR("[RIFE] Exception while loading the model: {}", e.what());
        m_model_state.store(ModelState::Failed, std::memory_order_release);
    } catch (...) {
        SPDLOG_ERROR("[RIFE] Unknown exception while loading the model");
        m_model_state.store(ModelState::Failed, std::memory_order_release);
    }
}

// One small real inference, so "ready" means the whole path ran on this GPU.
// Kept small on purpose: a full eye-resolution run needs a lot of VRAM and would compete
// with the game. tests/RifeSmokeTest.cpp measures full-size timings outside the game.
bool RIFEInference::run_self_test(std::string& error) {
    constexpr int size = 256;
    constexpr float shift = 8.0f;
    constexpr size_t plane = static_cast<size_t>(size) * size;

    std::vector<float> a(3 * plane);
    std::vector<float> b(3 * plane);
    std::vector<float> out(3 * plane);

    for (int c = 0; c < 3; ++c) {
        for (int y = 0; y < size; ++y) {
            for (int x = 0; x < size; ++x) {
                const size_t i = plane * c + static_cast<size_t>(y) * size + x;
                a[i] = 0.5f + 0.5f * std::sin(x * 0.11f + y * 0.05f + c);
                b[i] = 0.5f + 0.5f * std::sin((x - shift) * 0.11f + y * 0.05f + c);
            }
        }
    }

    // The first run includes one-time warm-up, so time the second.
    if (!m_net->interpolate(a.data(), b.data(), size, size, 0.5f, out.data(), error)) {
        return false;
    }

    const auto start = std::chrono::steady_clock::now();
    if (!m_net->interpolate(a.data(), b.data(), size, size, 0.5f, out.data(), error)) {
        return false;
    }
    const auto ms = elapsed_ms(start);

    for (const float value : out) {
        if (!std::isfinite(value)) {
            error = "output contains non-finite values";
            return false;
        }
    }

    SPDLOG_INFO("[RIFE] Self-test passed: {}x{} interpolated in {:.1f} ms", size, size, ms);
    return true;
}

bool RIFEInference::prepare_inference_buffers() {
    // Create shared D3D12 resources for inference.
    // These are the D3D12 half of a future zero-copy path; see the note in the header about
    // what the Vulkan half still needs.

    const uint64_t buffer_size =
        static_cast<uint64_t>(m_config.width) * m_config.height * 3 * m_config.eye_count * 2; // FP16 RGB

    D3D12_HEAP_PROPERTIES heap_props{};
    heap_props.Type = D3D12_HEAP_TYPE_DEFAULT;

    D3D12_RESOURCE_DESC resource_desc{};
    resource_desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    resource_desc.Width = buffer_size;
    resource_desc.Height = 1;
    resource_desc.DepthOrArraySize = 1;
    resource_desc.MipLevels = 1;
    resource_desc.Format = DXGI_FORMAT_UNKNOWN;
    resource_desc.SampleDesc.Count = 1;
    resource_desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    resource_desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;

    for (size_t i = 0; i < m_input_buffers.size(); ++i) {
        HRESULT hr = m_device->CreateCommittedResource(
            &heap_props,
            D3D12_HEAP_FLAG_SHARED,
            &resource_desc,
            D3D12_RESOURCE_STATE_COMMON,
            nullptr,
            IID_PPV_ARGS(&m_input_buffers[i]));

        if (FAILED(hr)) {
            SPDLOG_ERROR("[RIFE] Failed to create input buffer {}: HRESULT={:#010x}", i, static_cast<uint32_t>(hr));
            return false;
        }

        // Create shared handle for Vulkan interop
        HANDLE handle = nullptr;
        hr = m_device->CreateSharedHandle(
            m_input_buffers[i].Get(),
            nullptr,
            GENERIC_ALL,
            nullptr,
            &handle);

        if (FAILED(hr)) {
            SPDLOG_ERROR("[RIFE] Failed to create shared handle for buffer {}: HRESULT={:#010x}", i, static_cast<uint32_t>(hr));
            return false;
        }

        m_shared_handles[i] = handle;
    }

    SPDLOG_INFO("[RIFE] Prepared inference buffers: {} bytes each", buffer_size);
    return true;
}

RIFEInference::InferenceResult RIFEInference::generate_interpolated_frame(
    d3d12::CommandContext& commands,
    ID3D12Resource* a_left,
    ID3D12Resource* b_left,
    ID3D12Resource* output_left,
    ID3D12Resource* a_right,
    ID3D12Resource* b_right,
    ID3D12Resource* output_right) {

    InferenceResult result;

    if (!is_ready()) {
        return result;
    }

    if (a_left == nullptr || b_left == nullptr || output_left == nullptr) {
        ++m_stats.failure_count;
        return result;
    }

    const auto start = std::chrono::steady_clock::now();

    // TODO: Implement actual RIFE inference pipeline
    // The model itself runs (rife::Net::interpolate); what is missing is getting D3D12
    // frames into and out of it:
    // 1. Copy input frames to shared buffers
    // 2. Pack buffers for ncnn input
    // 3. Run optical flow inference
    // 4. Unpack results
    // 5. Copy results to output buffers
    //
    // For now, we'll do a passthrough (copy input to output)
    // This allows the pipeline to work while we develop the actual inference.

    // Copy left eye
    commands.copy(a_left, output_left,
        D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);

    // Copy right eye (if stereo)
    if (m_config.eye_count == 2 && a_right != nullptr && b_right != nullptr && output_right != nullptr) {
        commands.copy(a_right, output_right,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    }

    commands.execute();

    result.elapsed_ms = static_cast<float>(elapsed_ms(start));
    result.success = true;

    // Update stats
    m_stats.inference_count++;
    m_stats.avg_inference_ms =
        (m_stats.avg_inference_ms * (m_stats.inference_count - 1) + result.elapsed_ms) / m_stats.inference_count;
    m_stats.max_inference_ms = (std::max)(m_stats.max_inference_ms, static_cast<double>(result.elapsed_ms));

    return result;
}

void RIFEInference::set_interpolation_fraction(float fraction) {
    m_config.interpolation_fraction = std::clamp(fraction, 0.05f, 0.95f);
}

bool RIFEInference::update_resolution(uint32_t width, uint32_t height) {
    if (width == m_config.width && height == m_config.height) {
        return true;
    }

    if (m_device == nullptr || m_queue == nullptr) {
        // Not attached; the next initialize() picks the new size up.
        m_config.width = width;
        m_config.height = height;
        return true;
    }

    // Only the D3D12 buffers depend on the resolution; the model takes any size.
    // initialize() releases the members first, so keep our own references across the call.
    const ComPtr<ID3D12Device> device = m_device;
    const ComPtr<ID3D12CommandQueue> queue = m_queue;

    auto config = m_config;
    config.width = width;
    config.height = height;

    return initialize(device.Get(), queue.Get(), config);
}

// ============================================================================
// RIFEFrameGenerator Implementation
// ============================================================================

RIFEFrameGenerator::RIFEFrameGenerator() {
    m_inference = std::make_unique<RIFEInference>();
}

RIFEFrameGenerator::~RIFEFrameGenerator() {
}

bool RIFEFrameGenerator::initialize(
    ID3D12Device* device,
    ID3D12CommandQueue* queue,
    uint32_t width,
    uint32_t height) {

    m_width = width;
    m_height = height;

    RIFEInference::Config config = m_inference->get_config();
    config.width = width;
    config.height = height;
    config.eye_count = 2;
    config.use_fp16 = true;

    return m_inference->initialize(device, queue, config);
}

void RIFEFrameGenerator::release_d3d12_resources() {
    m_inference->release_d3d12_resources();
}

bool RIFEFrameGenerator::generate_frame(
    d3d12::CommandContext& commands,
    ID3D12Resource* prev_frame,
    ID3D12Resource* curr_frame,
    ID3D12Resource* interp_frame) {

    if (!is_active()) {
        return false;
    }

    // For now, we're doing passthrough.
    // In the full implementation, this will use RIFE to interpolate
    // between prev_frame and curr_frame.
    //
    // The frames here hold both eyes, so they go through as a single image.
    auto result = m_inference->generate_interpolated_frame(
        commands,
        prev_frame,   // a_left
        curr_frame,   // b_left
        interp_frame, // output_left
        nullptr,      // a_right
        nullptr,      // b_right
        nullptr       // output_right
    );

    return result.success;
}

void RIFEFrameGenerator::set_interpolation_fraction(float fraction) {
    m_inference->set_interpolation_fraction(fraction);
}

} // namespace vrmod
