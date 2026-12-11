#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <d3d12.h>

#include "d3d12/ComPtr.hpp"
#include "d3d12/CommandContext.hpp"

namespace vrmod {

namespace rife {
class Net;
}

// RIFE optical flow interpolation for frame generation.
//
// The model runs in-process through ncnn on a Vulkan compute device (see rife/RifeNet.hpp).
// ncnn creates and owns that Vulkan device itself, so this class does not create one.
//
// What works today: the model is loaded on a worker thread and proven with a small self-test.
// What does not exist yet: moving D3D12 frames in and out of the model, so
// generate_interpolated_frame() still only copies frame A to the output.
//
// Zero-copy note: importing D3D12 memory needs VK_KHR_external_memory_win32 enabled on the
// device that runs the model. The pinned ncnn release (20241226) does not enable it on its
// device, so the shared buffers below cannot be imported until ncnn is patched or replaced.
class RIFEInference {
public:
    template <typename T> using ComPtr = d3d12::ComPtr<T>;

    struct Config {
        uint32_t width = 0;
        uint32_t height = 0;
        uint32_t eye_count = 2;  // 1 for mono, 2 for stereo
        bool use_fp16 = true;
        float interpolation_fraction = 0.5f;
    };

    struct InferenceResult {
        bool success = false;
        float elapsed_ms = 0.0f;
        std::array<ComPtr<ID3D12Resource>, 2> eye_outputs;
        std::vector<uint8_t> flow_data;  // 4 channels: flow_x, flow_y, flow_z, mask
    };

    enum class ModelState {
        NotStarted,
        Loading,
        Ready,
        Failed,
    };

    RIFEInference();
    ~RIFEInference();

    RIFEInference(const RIFEInference&) = delete;
    RIFEInference& operator=(const RIFEInference&) = delete;

    // Attaches to the D3D12 device: (re)creates the shared interop buffers and, the first
    // time only, starts loading the model on a worker thread. Call it again after a device
    // reset; the loaded model is kept. Returns false if the D3D12 side could not be set up
    // or the model has already failed to load.
    bool initialize(
        ID3D12Device* device,
        ID3D12CommandQueue* queue,
        const Config& config);

    // Releases everything created from the D3D12 device. The model stays loaded.
    void release_d3d12_resources();

    // Generate an interpolated frame between two input frames.
    // a and b are the previous and current eye frames (left half of backbuffer).
    // output receives the interpolated frame for each eye.
    // NOT IMPLEMENTED YET: this copies frame A to the output (passthrough).
    InferenceResult generate_interpolated_frame(
        d3d12::CommandContext& commands,
        ID3D12Resource* a_left,
        ID3D12Resource* b_left,
        ID3D12Resource* output_left,
        ID3D12Resource* a_right,
        ID3D12Resource* b_right,
        ID3D12Resource* output_right);

    // True once the model is loaded, the self-test passed and the D3D12 side is attached.
    bool is_ready() const { return m_d3d12_ready && model_state() == ModelState::Ready; }

    ModelState model_state() const { return m_model_state.load(std::memory_order_acquire); }

    // Update the interpolation fraction for the next frame.
    void set_interpolation_fraction(float fraction);

    // Update the resolution (e.g., on resolution change). Recreates the shared buffers.
    bool update_resolution(uint32_t width, uint32_t height);

    // Get the current configuration.
    const Config& get_config() const { return m_config; }

    // The loaded model, for the D3D12 bridge that is still to be written. Only use it when
    // model_state() is Ready.
    rife::Net* get_net() { return m_net.get(); }

    // Statistics for debugging.
    struct Stats {
        uint64_t inference_count = 0;
        double avg_inference_ms = 0.0;
        double max_inference_ms = 0.0;
        uint64_t failure_count = 0;
    };
    const Stats& get_stats() const { return m_stats; }

private:
    void start_model_load();
    void load_model_worker(bool use_fp16);
    bool run_self_test(std::string& error);
    bool prepare_inference_buffers();

    ComPtr<ID3D12Device> m_device;
    ComPtr<ID3D12CommandQueue> m_queue;
    Config m_config;
    bool m_d3d12_ready = false;
    Stats m_stats;

    // D3D12 resources for inference
    std::array<ComPtr<ID3D12Resource>, 3> m_input_buffers;  // a, b, output
    std::array<HANDLE, 3> m_shared_handles{};               // NT handles for a future Vulkan import
    ComPtr<ID3D12Fence> m_fence;
    uint64_t m_fence_value = 0;
    HANDLE m_fence_event = nullptr;

    // Model. Written by the loader thread until m_model_state leaves Loading.
    std::unique_ptr<rife::Net> m_net;
    std::atomic<ModelState> m_model_state{ModelState::NotStarted};
    std::thread m_loader;

    // Inference pipeline state (pack/unpack between D3D12 textures and model tensors).
    // Nothing creates these yet.
    struct InferencePipeline {
        ComPtr<ID3D12PipelineState> pack_pso;
        ComPtr<ID3D12PipelineState> unpack_pso;
        ComPtr<ID3D12RootSignature> root_signature;
    };
    std::unique_ptr<InferencePipeline> m_pipeline;
};

// RIFE frame generator that integrates with the D3D12Component pipeline.
class RIFEFrameGenerator {
public:
    RIFEFrameGenerator();
    ~RIFEFrameGenerator();

    // Initialize the frame generator, or re-attach it after a device reset.
    bool initialize(
        ID3D12Device* device,
        ID3D12CommandQueue* queue,
        uint32_t width,
        uint32_t height);

    // Releases everything created from the D3D12 device. The model stays loaded.
    void release_d3d12_resources();

    // Generate an interpolated frame.
    // This is called when AFR is active and we need to synthesize a frame.
    // NOT IMPLEMENTED YET: copies prev_frame to interp_frame (passthrough).
    bool generate_frame(
        d3d12::CommandContext& commands,
        ID3D12Resource* prev_frame,
        ID3D12Resource* curr_frame,
        ID3D12Resource* interp_frame);

    // Check if frame generation is active.
    bool is_active() const { return m_active && m_inference->is_ready(); }

    // Enable/disable frame generation.
    void set_active(bool active) { m_active = active; }

    // Update the interpolation fraction (0.0 to 1.0).
    void set_interpolation_fraction(float fraction);

    // Get the inference module for direct access if needed.
    RIFEInference* get_inference() { return m_inference.get(); }

private:
    std::unique_ptr<RIFEInference> m_inference;
    bool m_active = false;
    uint32_t m_width = 0;
    uint32_t m_height = 0;
};

} // namespace vrmod
