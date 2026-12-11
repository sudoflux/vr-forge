#pragma once

#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl.h>
#include <memory>
#include <vector>
#include <array>
#include <functional>
#include <chrono>
#include <vulkan/vulkan.h>

#include "../../d3d12/CommandContext.hpp"
#include "../../d3d12/TextureContext.hpp"

namespace vrmod {

// RIFE optical flow interpolation for frame generation.
// This module provides in-process RIFE inference using Vulkan compute shaders
// via ncnn, with D3D12 interop for zero-copy resource sharing.
class RIFEInference {
public:
    struct Config {
        uint32_t width = 0;
        uint32_t height = 0;
        uint32_t eye_count = 2;  // 1 for mono, 2 for stereo
        bool use_fp16 = true;
        bool use_cooperative_matrix = false;
        float interpolation_fraction = 0.5f;
    };

    struct InferenceResult {
        bool success = false;
        float elapsed_ms = 0.0f;
        std::array<ComPtr<ID3D12Resource>, 2> eye_outputs;
        std::vector<uint8_t> flow_data;  // 4 channels: flow_x, flow_y, flow_z, mask
    };

    RIFEInference();
    ~RIFEInference();

    // Initialize the RIFE inference engine.
    // Must be called before generate_interpolated_frame.
    bool initialize(
        ID3D12Device* device,
        ID3D12CommandQueue* queue,
        const Config& config);

    // Generate an interpolated frame between two input frames.
    // a and b are the previous and current eye frames (left half of backbuffer).
    // output receives the interpolated frame for each eye.
    InferenceResult generate_interpolated_frame(
        d3d12::CommandContext& commands,
        ID3D12Resource* a_left,
        ID3D12Resource* b_left,
        ID3D12Resource* output_left,
        ID3D12Resource* a_right,
        ID3D12Resource* b_right,
        ID3D12Resource* output_right);

    // Check if the module is ready for inference.
    bool is_ready() const { return m_initialized && m_engine_loaded; }

    // Update the interpolation fraction for the next frame.
    void set_interpolation_fraction(float fraction);

    // Update the resolution (e.g., on resolution change).
    bool update_resolution(uint32_t width, uint32_t height);

    // Get the current configuration.
    const Config& get_config() const { return m_config; }

    // Statistics for debugging.
    struct Stats {
        uint64_t inference_count = 0;
        double avg_inference_ms = 0.0;
        double max_inference_ms = 0.0;
        uint64_t failure_count = 0;
    };
    const Stats& get_stats() const { return m_stats; }

private:
    bool load_rife_model();
    bool setup_vulkan_interop();
    bool prepare_inference_buffers();

    ID3D12Device* m_device = nullptr;
    ID3D12CommandQueue* m_queue = nullptr;
    Config m_config;
    bool m_initialized = false;
    bool m_engine_loaded = false;
    Stats m_stats;

    // D3D12 resources for inference
    std::array<ComPtr<ID3D12Resource>, 3> m_input_buffers;   // a, b, output
    std::array<ComPtr<ID3D12Resource>, 2> m_shared_handles;  // for Vulkan interop
    ComPtr<ID3D12Fence> m_fence;
    uint64_t m_fence_value = 0;
    HANDLE m_fence_event = nullptr;

    // Vulkan inference state for ncnn integration
    struct VulkanState {
        VkInstance instance = VK_NULL_HANDLE;
        VkPhysicalDevice physical_device = VK_NULL_HANDLE;
        VkDevice device = VK_NULL_HANDLE;
        VkQueue queue = VK_NULL_HANDLE;
        void* ncnn_net = nullptr;  // ncnn::Net*
        
        // Command pool and buffers for inference
        VkCommandPool command_pool = VK_NULL_HANDLE;
        VkCommandBuffer command_buffer = VK_NULL_HANDLE;
        
        // Memory import capabilities
        VkPhysicalDeviceMemoryProperties memory_properties{};
        uint32_t d3d12_memory_type_index = 0;
        
        // Pipeline cache, descriptor sets, etc. will be added.
    };
    std::unique_ptr<VulkanState> m_vulkan_state;

    // Inference pipeline state
    struct InferencePipeline {
        ComPtr<ID3D12PipelineState> pack_pso;
        ComPtr<ID3D12PipelineState> unpack_pso;
        ComPtr<ID3D12RootSignature> root_signature;
        // Shader bytecode handles for Vulkan interop.
    };
    std::unique_ptr<InferencePipeline> m_pipeline;

    // Synchronization
    std::chrono::steady_clock::time_point m_last_inference_time;
    double m_rolling_avg_ms = 0.0;
};

// RIFE frame generator that integrates with the D3D12Component pipeline.
class RIFEFrameGenerator {
public:
    RIFEFrameGenerator();
    ~RIFEFrameGenerator();

    // Initialize the frame generator.
    bool initialize(
        ID3D12Device* device,
        ID3D12CommandQueue* queue,
        uint32_t width,
        uint32_t height);

    // Generate an interpolated frame.
    // This is called when AFR is active and we need to synthesize a frame.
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