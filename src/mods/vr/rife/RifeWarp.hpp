#pragma once

// rife.Warp custom layer for ncnn: samples an image along a per-pixel flow field.
// The RIFE v4 flownet uses it eight times, so the model cannot load without it.
//
// Adapted from rife-ncnn-vulkan (https://github.com/nihui/rife-ncnn-vulkan),
// Copyright (c) 2020 nihui, MIT License. The full notice is in RifeWarp.cpp.

#include <vector>

#include <layer.h>
#include <pipeline.h>

namespace vrmod::rife {

class Warp : public ncnn::Layer {
public:
    Warp();

    int create_pipeline(const ncnn::Option& opt) override;
    int destroy_pipeline(const ncnn::Option& opt) override;

    int forward(const std::vector<ncnn::Mat>& bottom_blobs, std::vector<ncnn::Mat>& top_blobs, const ncnn::Option& opt) const override;
    int forward(const std::vector<ncnn::VkMat>& bottom_blobs, std::vector<ncnn::VkMat>& top_blobs, ncnn::VkCompute& cmd, const ncnn::Option& opt) const override;

private:
    ncnn::Pipeline* m_pipeline_warp{nullptr};
    ncnn::Pipeline* m_pipeline_warp_pack4{nullptr};
    ncnn::Pipeline* m_pipeline_warp_pack8{nullptr};
};

// Creator for ncnn::Net::register_custom_layer("rife.Warp", ...).
ncnn::Layer* create_warp_layer(void* userdata);

} // namespace vrmod::rife
