// rife.Warp custom layer for ncnn.
//
// Adapted from rife-ncnn-vulkan (https://github.com/nihui/rife-ncnn-vulkan):
// src/rife_ops.h, src/warp.cpp, src/warp.comp, src/warp_pack4.comp, src/warp_pack8.comp.
// The shaders are embedded verbatim; the C++ only changes naming and drops OpenMP.
//
// The MIT License (MIT)
//
// Copyright (c) 2020 nihui
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#ifndef NOMINMAX
#define NOMINMAX
#endif

#include "RifeWarp.hpp"

#include <algorithm>
#include <cmath>

#include <command.h>
#include <gpu.h>
#include <option.h>

namespace vrmod::rife {
namespace {
// warp.comp
static const char warp_comp_data[] = R"glsl(// rife implemented with ncnn library

#version 450

#if NCNN_fp16_storage
#extension GL_EXT_shader_16bit_storage: require
#endif
#if NCNN_fp16_arithmetic
#extension GL_EXT_shader_explicit_arithmetic_types_float16: require
#endif

layout (binding = 0) readonly buffer image_blob { sfp image_blob_data[]; };
layout (binding = 1) readonly buffer flow_blob { sfp flow_blob_data[]; };
layout (binding = 2) writeonly buffer top_blob { sfp top_blob_data[]; };

layout (push_constant) uniform parameter
{
    int w;
    int h;
    int c;
    int cstep;
} p;

void main()
{
    int gx = int(gl_GlobalInvocationID.x);
    int gy = int(gl_GlobalInvocationID.y);
    int gz = int(gl_GlobalInvocationID.z);

    if (gx >= p.w || gy >= p.h || gz >= p.c)
        return;

    afp flow_x = buffer_ld1(flow_blob_data, gy * p.w + gx);
    afp flow_y = buffer_ld1(flow_blob_data, p.cstep + gy * p.w + gx);

    afp sample_x = afp(gx) + flow_x;
    afp sample_y = afp(gy) + flow_y;

    // bilinear interpolate
    afp v;
    {
        int x0 = int(floor(sample_x));
        int y0 = int(floor(sample_y));
        int x1 = x0 + 1;
        int y1 = y0 + 1;

        x0 = clamp(x0, 0, p.w - 1);
        y0 = clamp(y0, 0, p.h - 1);
        x1 = clamp(x1, 0, p.w - 1);
        y1 = clamp(y1, 0, p.h - 1);

        afp alpha = sample_x - afp(x0);
        afp beta = sample_y - afp(y0);

        afp v0 = buffer_ld1(image_blob_data, gz * p.cstep + y0 * p.w + x0);
        afp v1 = buffer_ld1(image_blob_data, gz * p.cstep + y0 * p.w + x1);
        afp v2 = buffer_ld1(image_blob_data, gz * p.cstep + y1 * p.w + x0);
        afp v3 = buffer_ld1(image_blob_data, gz * p.cstep + y1 * p.w + x1);

        afp v4 = v0 * (afp(1.f) - alpha) + v1 * alpha;
        afp v5 = v2 * (afp(1.f) - alpha) + v3 * alpha;

        v = v4 * (afp(1.f) - beta) + v5 * beta;
    }

    const int gi = gz * p.cstep + gy * p.w + gx;

    buffer_st1(top_blob_data, gi, v);
}
)glsl";

// warp_pack4.comp
static const char warp_pack4_comp_data[] = R"glsl(// rife implemented with ncnn library

#version 450

#if NCNN_fp16_storage
#extension GL_EXT_shader_16bit_storage: require
#endif
#if NCNN_fp16_arithmetic
#extension GL_EXT_shader_explicit_arithmetic_types_float16: require
#endif

layout (binding = 0) readonly buffer image_blob { sfpvec4 image_blob_data[]; };
layout (binding = 1) readonly buffer flow_blob { sfp flow_blob_data[]; };
layout (binding = 2) writeonly buffer top_blob { sfpvec4 top_blob_data[]; };

layout (push_constant) uniform parameter
{
    int w;
    int h;
    int c;
    int cstep;
} p;

void main()
{
    int gx = int(gl_GlobalInvocationID.x);
    int gy = int(gl_GlobalInvocationID.y);
    int gz = int(gl_GlobalInvocationID.z);

    if (gx >= p.w || gy >= p.h || gz >= p.c)
        return;

    afp flow_x = buffer_ld1(flow_blob_data, gy * p.w + gx);
    afp flow_y = buffer_ld1(flow_blob_data, p.cstep + gy * p.w + gx);

    afp sample_x = afp(gx) + flow_x;
    afp sample_y = afp(gy) + flow_y;

    // bilinear interpolate
    afpvec4 v;
    {
        int x0 = int(floor(sample_x));
        int y0 = int(floor(sample_y));
        int x1 = x0 + 1;
        int y1 = y0 + 1;

        x0 = clamp(x0, 0, p.w - 1);
        y0 = clamp(y0, 0, p.h - 1);
        x1 = clamp(x1, 0, p.w - 1);
        y1 = clamp(y1, 0, p.h - 1);

        afp alpha = sample_x - afp(x0);
        afp beta = sample_y - afp(y0);

        afpvec4 v0 = buffer_ld4(image_blob_data, gz * p.cstep + y0 * p.w + x0);
        afpvec4 v1 = buffer_ld4(image_blob_data, gz * p.cstep + y0 * p.w + x1);
        afpvec4 v2 = buffer_ld4(image_blob_data, gz * p.cstep + y1 * p.w + x0);
        afpvec4 v3 = buffer_ld4(image_blob_data, gz * p.cstep + y1 * p.w + x1);

        afpvec4 v4 = v0 * (afp(1.f) - alpha) + v1 * alpha;
        afpvec4 v5 = v2 * (afp(1.f) - alpha) + v3 * alpha;

        v = v4 * (afp(1.f) - beta) + v5 * beta;
    }

    const int gi = gz * p.cstep + gy * p.w + gx;

    buffer_st4(top_blob_data, gi, v);
}
)glsl";

// warp_pack8.comp
static const char warp_pack8_comp_data[] = R"glsl(// rife implemented with ncnn library

#version 450

#if NCNN_fp16_storage
#extension GL_EXT_shader_16bit_storage: require
struct sfpvec8 { f16vec4 abcd; f16vec4 efgh; };
#endif
#if NCNN_fp16_arithmetic
#extension GL_EXT_shader_explicit_arithmetic_types_float16: require
#endif

layout (binding = 0) readonly buffer image_blob { sfpvec8 image_blob_data[]; };
layout (binding = 1) readonly buffer flow_blob { sfp flow_blob_data[]; };
layout (binding = 2) writeonly buffer top_blob { sfpvec8 top_blob_data[]; };

layout (push_constant) uniform parameter
{
    int w;
    int h;
    int c;
    int cstep;
} p;

void main()
{
    int gx = int(gl_GlobalInvocationID.x);
    int gy = int(gl_GlobalInvocationID.y);
    int gz = int(gl_GlobalInvocationID.z);

    if (gx >= p.w || gy >= p.h || gz >= p.c)
        return;

    afp flow_x = buffer_ld1(flow_blob_data, gy * p.w + gx);
    afp flow_y = buffer_ld1(flow_blob_data, p.cstep + gy * p.w + gx);

    afp sample_x = afp(gx) + flow_x;
    afp sample_y = afp(gy) + flow_y;

    // bilinear interpolate
    afpvec8 v;
    {
        int x0 = int(floor(sample_x));
        int y0 = int(floor(sample_y));
        int x1 = x0 + 1;
        int y1 = y0 + 1;

        x0 = clamp(x0, 0, p.w - 1);
        y0 = clamp(y0, 0, p.h - 1);
        x1 = clamp(x1, 0, p.w - 1);
        y1 = clamp(y1, 0, p.h - 1);

        afp alpha = sample_x - afp(x0);
        afp beta = sample_y - afp(y0);

        afpvec8 v0 = buffer_ld8(image_blob_data, gz * p.cstep + y0 * p.w + x0);
        afpvec8 v1 = buffer_ld8(image_blob_data, gz * p.cstep + y0 * p.w + x1);
        afpvec8 v2 = buffer_ld8(image_blob_data, gz * p.cstep + y1 * p.w + x0);
        afpvec8 v3 = buffer_ld8(image_blob_data, gz * p.cstep + y1 * p.w + x1);

        afpvec8 v4;
        afpvec8 v5;

        v4[0] = v0[0] * (afp(1.f) - alpha) + v1[0] * alpha;
        v4[1] = v0[1] * (afp(1.f) - alpha) + v1[1] * alpha;
        v5[0] = v2[0] * (afp(1.f) - alpha) + v3[0] * alpha;
        v5[1] = v2[1] * (afp(1.f) - alpha) + v3[1] * alpha;

        v[0] = v4[0] * (afp(1.f) - beta) + v5[0] * beta;
        v[1] = v4[1] * (afp(1.f) - beta) + v5[1] * beta;
    }

    const int gi = gz * p.cstep + gy * p.w + gx;

    buffer_st8(top_blob_data, gi, v);
}
)glsl";

// The compiled SPIR-V depends on the fp16 options, which are fixed per process, so it is cached once.
ncnn::Pipeline* create_warp_pipeline(const ncnn::VulkanDevice* vkdev, const char* source, int source_size,
                                     const ncnn::Option& opt, std::vector<uint32_t>& spirv, ncnn::Mutex& lock) {
    {
        ncnn::MutexLockGuard guard(lock);
        if (spirv.empty()) {
            if (ncnn::compile_spirv_module(source, source_size, opt, spirv) != 0) {
                spirv.clear();
                return nullptr;
            }
        }
    }

    std::vector<ncnn::vk_specialization_type> specializations{};

    auto pipeline = new ncnn::Pipeline(vkdev);
    pipeline->set_optimal_local_size_xyz();
    if (pipeline->create(spirv.data(), spirv.size() * 4, specializations) != 0) {
        delete pipeline;
        return nullptr;
    }

    return pipeline;
}
} // namespace

Warp::Warp() {
    support_vulkan = true;
}

int Warp::create_pipeline(const ncnn::Option& opt) {
    if (vkdev == nullptr) {
        return 0; // CPU path needs no pipeline
    }

    {
        static std::vector<uint32_t> spirv;
        static ncnn::Mutex lock;
        m_pipeline_warp = create_warp_pipeline(vkdev, warp_comp_data, (int)sizeof(warp_comp_data) - 1, opt, spirv, lock);
    }

    {
        static std::vector<uint32_t> spirv;
        static ncnn::Mutex lock;
        m_pipeline_warp_pack4 = create_warp_pipeline(vkdev, warp_pack4_comp_data, (int)sizeof(warp_pack4_comp_data) - 1, opt, spirv, lock);
    }

    if (m_pipeline_warp == nullptr || m_pipeline_warp_pack4 == nullptr) {
        return -1;
    }

    if (opt.use_shader_pack8) {
        static std::vector<uint32_t> spirv;
        static ncnn::Mutex lock;
        m_pipeline_warp_pack8 = create_warp_pipeline(vkdev, warp_pack8_comp_data, (int)sizeof(warp_pack8_comp_data) - 1, opt, spirv, lock);

        if (m_pipeline_warp_pack8 == nullptr) {
            return -1;
        }
    }

    return 0;
}

int Warp::destroy_pipeline(const ncnn::Option& /*opt*/) {
    delete m_pipeline_warp;
    m_pipeline_warp = nullptr;

    delete m_pipeline_warp_pack4;
    m_pipeline_warp_pack4 = nullptr;

    delete m_pipeline_warp_pack8;
    m_pipeline_warp_pack8 = nullptr;

    return 0;
}

int Warp::forward(const std::vector<ncnn::Mat>& bottom_blobs, std::vector<ncnn::Mat>& top_blobs, const ncnn::Option& /*opt*/) const {
    const ncnn::Mat& image_blob = bottom_blobs[0];
    const ncnn::Mat& flow_blob = bottom_blobs[1];

    const int w = image_blob.w;
    const int h = image_blob.h;
    const int channels = image_blob.c;

    ncnn::Mat& top_blob = top_blobs[0];
    top_blob.create(w, h, channels);
    if (top_blob.empty()) {
        return -100;
    }

    for (int q = 0; q < channels; q++) {
        float* outptr = top_blob.channel(q);

        const ncnn::Mat image = image_blob.channel(q);

        const float* fxptr = flow_blob.channel(0);
        const float* fyptr = flow_blob.channel(1);

        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                const float sample_x = x + fxptr[0];
                const float sample_y = y + fyptr[0];

                // bilinear interpolate
                int x0 = (int)std::floor(sample_x);
                int y0 = (int)std::floor(sample_y);
                int x1 = x0 + 1;
                int y1 = y0 + 1;

                x0 = std::clamp(x0, 0, w - 1);
                y0 = std::clamp(y0, 0, h - 1);
                x1 = std::clamp(x1, 0, w - 1);
                y1 = std::clamp(y1, 0, h - 1);

                const float alpha = sample_x - x0;
                const float beta = sample_y - y0;

                const float v0 = image.row(y0)[x0];
                const float v1 = image.row(y0)[x1];
                const float v2 = image.row(y1)[x0];
                const float v3 = image.row(y1)[x1];

                const float v4 = v0 * (1 - alpha) + v1 * alpha;
                const float v5 = v2 * (1 - alpha) + v3 * alpha;

                outptr[0] = v4 * (1 - beta) + v5 * beta;

                outptr += 1;
                fxptr += 1;
                fyptr += 1;
            }
        }
    }

    return 0;
}

int Warp::forward(const std::vector<ncnn::VkMat>& bottom_blobs, std::vector<ncnn::VkMat>& top_blobs, ncnn::VkCompute& cmd, const ncnn::Option& opt) const {
    const ncnn::VkMat& image_blob = bottom_blobs[0];
    const ncnn::VkMat& flow_blob = bottom_blobs[1];

    const int w = image_blob.w;
    const int h = image_blob.h;
    const int channels = image_blob.c;
    const size_t elemsize = image_blob.elemsize;
    const int elempack = image_blob.elempack;

    ncnn::VkMat& top_blob = top_blobs[0];
    top_blob.create(w, h, channels, elemsize, elempack, opt.blob_vkallocator);
    if (top_blob.empty()) {
        return -100;
    }

    std::vector<ncnn::VkMat> bindings(3);
    bindings[0] = image_blob;
    bindings[1] = flow_blob;
    bindings[2] = top_blob;

    std::vector<ncnn::vk_constant_type> constants(4);
    constants[0].i = top_blob.w;
    constants[1].i = top_blob.h;
    constants[2].i = top_blob.c;
    constants[3].i = top_blob.cstep;

    const ncnn::Pipeline* pipeline = m_pipeline_warp;
    if (elempack == 8) {
        pipeline = m_pipeline_warp_pack8;
    } else if (elempack == 4) {
        pipeline = m_pipeline_warp_pack4;
    }

    if (pipeline == nullptr) {
        return -1;
    }

    cmd.record_pipeline(pipeline, bindings, constants, top_blob);

    return 0;
}

ncnn::Layer* create_warp_layer(void* /*userdata*/) {
    return new Warp;
}

} // namespace vrmod::rife
