#include "RIFEInference.hpp"
#include <spdlog/spdlog.h>
#include <cstring>
#include <algorithm>
#include <fstream>
#include <net/ncnn.h>
#include <vulkan/vulkan.h>

// Vulkan function pointers (loaded dynamically)
namespace {
    // Instance functions
    PFN_vkCreateInstance vkCreateInstance = nullptr;
    PFN_vkDestroyInstance vkDestroyInstance = nullptr;
    PFN_vkEnumeratePhysicalDevices vkEnumeratePhysicalDevices = nullptr;
    PFN_vkEnumerateDeviceExtensionProperties vkEnumerateDeviceExtensionProperties = nullptr;
    
    // Device functions
    PFN_vkCreateDevice vkCreateDevice = nullptr;
    PFN_vkDestroyDevice vkDestroyDevice = nullptr;
    PFN_vkGetDeviceQueue vkGetDeviceQueue = nullptr;
    PFN_vkGetPhysicalDeviceMemoryProperties vkGetPhysicalDeviceMemoryProperties = nullptr;
    PFN_vkCreateCommandPool vkCreateCommandPool = nullptr;
    PFN_vkDestroyCommandPool vkDestroyCommandPool = nullptr;
    PFN_vkAllocateCommandBuffers vkAllocateCommandBuffers = nullptr;
    PFN_vkFreeCommandBuffers vkFreeCommandBuffers = nullptr;
}

// Load Vulkan function pointers from the loader
bool load_vulkan_functions() {
    // On Windows, we need to load Vulkan functions dynamically
    // For now, we'll use the static loader functions
    // In a full implementation, this would use vkGetInstanceProcAddr, etc.
    
    // For now, just return true - the actual Vulkan functions will be linked
    // at build time via the Vulkan loader library
    return true;
}

namespace vrmod {

// ============================================================================
// RIFEInference Implementation
// ============================================================================

RIFEInference::RIFEInference() {
    m_fence_event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (m_fence_event == nullptr) {
        SPDLOG_ERROR("[RIFE] Failed to create fence event");
    }
}

RIFEInference::~RIFEInference() {
    // Cleanup Vulkan resources
    if (m_vulkan_state) {
        if (m_vulkan_state->command_pool != VK_NULL_HANDLE) {
            vkDestroyCommandPool(m_vulkan_state->device, m_vulkan_state->command_pool, nullptr);
        }
        if (m_vulkan_state->device != VK_NULL_HANDLE) {
            vkDestroyDevice(m_vulkan_state->device, nullptr);
        }
        if (m_vulkan_state->instance != VK_NULL_HANDLE) {
            vkDestroyInstance(m_vulkan_state->instance, nullptr);
        }
    }
    
    if (m_fence_event != nullptr) {
        CloseHandle(m_fence_event);
        m_fence_event = nullptr;
    }
}

bool RIFEInference::initialize(
    ID3D12Device* device,
    ID3D12CommandQueue* queue,
    const Config& config) {
    
    m_device = device;
    m_queue = queue;
    m_config = config;

    if (m_config.width == 0 || m_config.height == 0) {
        SPDLOG_ERROR("[RIFE] Invalid resolution: {}x{}", m_config.width, m_config.height);
        return false;
    }

    if (m_config.width % 32 != 0 || m_config.height % 32 != 0) {
        SPDLOG_ERROR("[RIFE] Resolution must be multiple of 32: {}x{}", m_config.width, m_config.height);
        return false;
    }

    // Create fence for synchronization
    HRESULT hr = device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&m_fence));
    if (FAILED(hr)) {
        SPDLOG_ERROR("[RIFE] Failed to create fence: HRESULT={}", static_cast<unsigned long>(hr));
        return false;
    }

    // Setup Vulkan interop (placeholder for ncnn integration)
    if (!setup_vulkan_interop()) {
        SPDLOG_ERROR("[RIFE] Failed to setup Vulkan interop");
        return false;
    }

    // Load RIFE model
    if (!load_rife_model()) {
        SPDLOG_ERROR("[RIFE] Failed to load RIFE model");
        return false;
    }

    // Prepare inference buffers
    if (!prepare_inference_buffers()) {
        SPDLOG_ERROR("[RIFE] Failed to prepare inference buffers");
        return false;
    }

    m_initialized = true;
    m_engine_loaded = true;

    SPDLOG_INFO("[RIFE] Initialized successfully: {}x{} eyes={} fp16={}",
        m_config.width, m_config.height, m_config.eye_count, m_config.use_fp16);

    return true;
}

bool RIFEInference::load_rife_model() {
    // Load the RIFE model using ncnn.
    // The model consists of:
    // - flow.ncnn.param: Model architecture
    // - flow.ncnn.bin: Model weights
    // - warp.spirv: SPIR-V shader for warp operation (optional, for fused warp)
    
    SPDLOG_INFO("[RIFE] Loading RIFE model via ncnn");
    
    // Create ncnn Vulkan state
    if (!m_vulkan_state) {
        m_vulkan_state = std::make_unique<VulkanState>();
    }
    
    // Initialize ncnn Vulkan
    ncnn::Option opt;
    opt.num_threads = 4;  // Use 4 threads for inference
    opt.use_vulkan_compute = true;
    opt.use_fp16_packed = m_config.use_fp16;
    opt.use_fp16_storage = m_config.use_fp16;
    opt.use_fp16_arithmetic = m_config.use_fp16;
    opt.blob_allocator = nullptr;  // Use default allocator
    
    // Load the model from the assets directory
    // The model files should be in the same directory as the DLL
    wchar_t exe_path[MAX_PATH];
    GetModuleFileNameW(nullptr, exe_path, MAX_PATH);
    std::wstring exe_dir = exe_path;
    size_t last_slash = exe_dir.find_last_of(L"\\/");
    if (last_slash != std::wstring::npos) {
        exe_dir = exe_dir.substr(0, last_slash);
    }
    
    std::wstring param_path = exe_dir + L"\\models\\rife-v4.6\\flownet.param";
    std::wstring bin_path = exe_dir + L"\\models\\rife-v4.6\\flownet.bin";
    
    // Convert wide string to narrow string for ncnn
    int param_len = WideCharToMultiByte(CP_UTF8, 0, param_path.c_str(), -1, nullptr, 0, nullptr, nullptr);
    std::string param_path_utf8(param_len, 0);
    WideCharToMultiByte(CP_UTF8, 0, param_path.c_str(), -1, &param_path_utf8[0], param_len, nullptr, nullptr);
    
    int bin_len = WideCharToMultiByte(CP_UTF8, 0, bin_path.c_str(), -1, nullptr, 0, nullptr, nullptr);
    std::string bin_path_utf8(bin_len, 0);
    WideCharToMultiByte(CP_UTF8, 0, bin_path.c_str(), -1, &bin_path_utf8[0], bin_len, nullptr, nullptr);
    
    // Create ncnn net
    ncnn::Net* net = new ncnn::Net();
    net->opt = opt;
    
    // Load the model
    int ret = net->load_param(param_path_utf8.c_str());
    if (ret != 0) {
        SPDLOG_ERROR("[RIFE] Failed to load ncnn param: {}", ret);
        delete net;
        return false;
    }
    
    ret = net->load_model(bin_path_utf8.c_str());
    if (ret != 0) {
        SPDLOG_ERROR("[RIFE] Failed to load ncnn model: {}", ret);
        delete net;
        return false;
    }
    
    // Store the net in our Vulkan state
    m_vulkan_state->ncnn_net = net;
    
    // Create extractor for inference
    ncnn::Extractor* extractor = net->create_extractor();
    extractor->opt = opt;
    
    // Set the extractor in the Vulkan state
    // Note: We'll need to manage the extractor lifecycle properly
    // For now, we'll create it on demand in the inference function
    
    SPDLOG_INFO("[RIFE] Successfully loaded RIFE model");
    return true;
}

bool RIFEInference::setup_vulkan_interop() {
    // Setup Vulkan interop for D3D12 shared memory.
    // This enables zero-copy inference using Vulkan compute.
    
    SPDLOG_INFO("[RIFE] Setting up Vulkan interop");
    
    // Load Vulkan function pointers
    if (!load_vulkan_functions()) {
        SPDLOG_ERROR("[RIFE] Failed to load Vulkan functions");
        return false;
    }
    
    // Create Vulkan instance
    VkInstanceCreateInfo instance_create_info{};
    instance_create_info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    
    // Enable D3D12 external memory extensions
    const char* extensions[] = {
        VK_KHR_EXTERNAL_MEMORY_EXTENSION_NAME,
        VK_KHR_EXTERNAL_MEMORY_CAPABILITIES_EXTENSION_NAME,
        VK_KHR_EXTERNAL_MEMORY_WIN32_EXTENSION_NAME,
        VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME
    };
    instance_create_info.enabledExtensionCount = 4;
    instance_create_info.ppEnabledExtensionNames = extensions;
    
    VkApplicationInfo app_info{};
    app_info.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app_info.pApplicationName = "UEVRBackend";
    app_info.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
    app_info.pEngineName = "UEVR";
    app_info.engineVersion = VK_MAKE_VERSION(1, 0, 0);
    app_info.apiVersion = VK_API_VERSION_1_2;
    instance_create_info.pApplicationInfo = &app_info;
    
    VkResult result = vkCreateInstance(&instance_create_info, nullptr, &m_vulkan_state->instance);
    if (result != VK_SUCCESS) {
        SPDLOG_ERROR("[RIFE] Failed to create Vulkan instance: {}", result);
        return false;
    }
    
    // Enumerate physical devices
    uint32_t device_count = 0;
    vkEnumeratePhysicalDevices(m_vulkan_state->instance, &device_count, nullptr);
    if (device_count == 0) {
        SPDLOG_ERROR("[RIFE] No Vulkan devices found");
        return false;
    }
    
    std::vector<VkPhysicalDevice> physical_devices(device_count);
    vkEnumeratePhysicalDevices(m_vulkan_state->instance, &device_count, physical_devices.data());
    
    // Find a device that supports D3D12 external memory
    m_vulkan_state->physical_device = VK_NULL_HANDLE;
    for (auto device : physical_devices) {
        uint32_t extension_count = 0;
        vkEnumerateDeviceExtensionProperties(device, nullptr, &extension_count, nullptr);
        std::vector<VkExtensionProperties> extensions(extension_count);
        vkEnumerateDeviceExtensionProperties(device, nullptr, &extension_count, extensions.data());
        
        bool supports_d3d12 = false;
        for (const auto& ext : extensions) {
            if (strcmp(ext.extensionName, VK_KHR_EXTERNAL_MEMORY_WIN32_EXTENSION_NAME) == 0) {
                supports_d3d12 = true;
                break;
            }
        }
        
        if (supports_d3d12) {
            m_vulkan_state->physical_device = device;
            break;
        }
    }
    
    if (m_vulkan_state->physical_device == VK_NULL_HANDLE) {
        SPDLOG_ERROR("[RIFE] No Vulkan device supports D3D12 external memory");
        return false;
    }
    
    // Create logical device
    float queue_priority = 1.0f;
    VkDeviceQueueCreateInfo queue_create_info{};
    queue_create_info.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    queue_create_info.queueFamilyIndex = 0;  // TODO: Find correct queue family
    queue_create_info.queueCount = 1;
    queue_create_info.pQueuePriorities = &queue_priority;
    
    const char* device_extensions[] = {
        VK_KHR_EXTERNAL_MEMORY_EXTENSION_NAME,
        VK_KHR_EXTERNAL_MEMORY_CAPABILITIES_EXTENSION_NAME,
        VK_KHR_EXTERNAL_MEMORY_WIN32_EXTENSION_NAME
    };
    
    VkDeviceCreateInfo device_create_info{};
    device_create_info.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    device_create_info.queueCreateInfoCount = 1;
    device_create_info.pQueueCreateInfos = &queue_create_info;
    device_create_info.enabledExtensionCount = 3;
    device_create_info.ppEnabledExtensionNames = device_extensions;
    
    result = vkCreateDevice(m_vulkan_state->physical_device, &device_create_info, nullptr, &m_vulkan_state->device);
    if (result != VK_SUCCESS) {
        SPDLOG_ERROR("[RIFE] Failed to create Vulkan device: {}", result);
        return false;
    }
    
    // Get device queue
    vkGetDeviceQueue(m_vulkan_state->device, 0, 0, &m_vulkan_state->queue);
    
    // Get memory properties to find compatible memory type for D3D12 import
    vkGetPhysicalDeviceMemoryProperties(m_vulkan_state->physical_device, &m_vulkan_state->memory_properties);
    
    // Find a memory type that supports D3D12 external memory
    // We need device-local memory that can be imported from D3D12
    for (uint32_t i = 0; i < m_vulkan_state->memory_properties.memoryTypeCount; ++i) {
        if ((m_vulkan_state->memory_properties.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0) {
            m_vulkan_state->d3d12_memory_type_index = i;
            break;
        }
    }
    
    if (m_vulkan_state->d3d12_memory_type_index == 0) {
        SPDLOG_WARN("[RIFE] No device-local memory type found, using type 0");
        m_vulkan_state->d3d12_memory_type_index = 0;
    }
    
    // Create command pool for inference
    VkCommandPoolCreateInfo pool_create_info{};
    pool_create_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pool_create_info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pool_create_info.queueFamilyIndex = 0;  // TODO: Find correct queue family
    
    result = vkCreateCommandPool(m_vulkan_state->device, &pool_create_info, nullptr, &m_vulkan_state->command_pool);
    if (result != VK_SUCCESS) {
        SPDLOG_ERROR("[RIFE] Failed to create command pool: {}", result);
        return false;
    }
    
    // Allocate command buffer
    VkCommandBufferAllocateInfo alloc_info{};
    alloc_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    alloc_info.commandPool = m_vulkan_state->command_pool;
    alloc_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    alloc_info.commandBufferCount = 1;
    
    result = vkAllocateCommandBuffers(m_vulkan_state->device, &alloc_info, &m_vulkan_state->command_buffer);
    if (result != VK_SUCCESS) {
        SPDLOG_ERROR("[RIFE] Failed to allocate command buffer: {}", result);
        return false;
    }
    
    SPDLOG_INFO("[RIFE] Vulkan interop setup complete");
    return true;
}

bool RIFEInference::prepare_inference_buffers() {
    // Create shared D3D12 resources for inference.
    // These will be used for zero-copy interop with Vulkan.
    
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
    resource_desc.SampleDesc.Count = 1;
    resource_desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    resource_desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    
    // Create shared heap for interop
    D3D12_HEAP_FLAGS heap_flags = D3D12_HEAP_FLAG_SHARED;
    
    for (int i = 0; i < 3; ++i) {
        HRESULT hr = m_device->CreateCommittedResource(
            &heap_props,
            heap_flags,
            &resource_desc,
            D3D12_RESOURCE_STATE_COMMON,
            nullptr,
            IID_PPV_ARGS(&m_input_buffers[i]));
        
        if (FAILED(hr)) {
            SPDLOG_ERROR("[RIFE] Failed to create input buffer {}: HRESULT={}",
                i, static_cast<unsigned long>(hr));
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
            SPDLOG_ERROR("[RIFE] Failed to create shared handle for buffer {}: HRESULT={}",
                i, static_cast<unsigned long>(hr));
            return false;
        }
        
        // Store the handle (we'll need to duplicate it for the worker process)
        if (i < 2) {
            m_shared_handles[i] = handle;
        }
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
        SPDLOG_WARN("[RIFE] Not ready for inference");
        return result;
    }
    
    const auto start = std::chrono::steady_clock::now();
    
    // Get the ncnn net from Vulkan state
    ncnn::Net* net = static_cast<ncnn::Net*>(m_vulkan_state->ncnn_net);
    if (!net) {
        SPDLOG_ERROR("[RIFE] ncnn net not initialized");
        result.failure_count++;
        return result;
    }
    
    // Create extractor for this inference
    ncnn::Extractor extractor = net->create_extractor();
    extractor.opt = m_vulkan_state->ncnn_net->opt;
    
    // TODO: Implement actual RIFE inference pipeline
    // This is a complex operation that involves:
    // 1. Copy input frames to shared buffers
    // 2. Pack buffers for ncnn input
    // 3. Run optical flow inference
    // 4. Unpack results
    // 5. Apply warp operation to generate interpolated frame
    // 6. Copy results to output buffers
    
    // For now, we'll do a passthrough (copy input to output)
    // This allows the pipeline to work while we develop the actual inference.
    
    // Copy left eye
    commands.copy(a_left, output_left, 
        D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    
    // Copy right eye (if stereo)
    if (m_config.eye_count == 2 && a_right && b_right && output_right) {
        commands.copy(a_right, output_right,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    }
    
    commands.execute();
    
    const auto end = std::chrono::steady_clock::now();
    result.elapsed_ms = std::chrono::duration<float, std::milli>(end - start).count();
    result.success = true;
    
    // Update stats
    m_stats.inference_count++;
    m_stats.avg_inference_ms = 
        (m_stats.avg_inference_ms * (m_stats.inference_count - 1) + result.elapsed_ms) / m_stats.inference_count;
    m_stats.max_inference_ms = std::max(m_stats.max_inference_ms, static_cast<double>(result.elapsed_ms));
    
    return result;
}

void RIFEInference::set_interpolation_fraction(float fraction) {
    m_config.interpolation_fraction = std::clamp(fraction, 0.05f, 0.95f);
}

bool RIFEInference::update_resolution(uint32_t width, uint32_t height) {
    if (width == m_config.width && height == m_config.height) {
        return true;
    }
    
    // Resolution changed, need to reinitialize
    m_initialized = false;
    m_engine_loaded = false;
    
    // Release old resources
    m_input_buffers.fill({});
    m_shared_handles.fill({});
    m_fence.Reset();
    m_fence = nullptr;
    
    m_config.width = width;
    m_config.height = height;
    
    // Reinitialize with new resolution
    return initialize(m_device, m_queue, m_config);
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
    
    RIFEInference::Config config;
    config.width = width;
    config.height = height;
    config.eye_count = 2;
    config.use_fp16 = true;
    config.interpolation_fraction = 0.5f;
    
    return m_inference->initialize(device, queue, config);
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
    
    auto result = m_inference->generate_interpolated_frame(
        commands,
        prev_frame,  // a_left
        curr_frame,  // b_left
        interp_frame, // output_left
        prev_frame,  // a_right (same for now)
        curr_frame,  // b_right
        interp_frame  // output_right
    );
    
    return result.success;
}

void RIFEFrameGenerator::set_interpolation_fraction(float fraction) {
    m_inference->set_interpolation_fraction(fraction);
}

} // namespace vrmod