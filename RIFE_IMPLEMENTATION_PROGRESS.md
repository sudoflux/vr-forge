# RIFE Implementation: Remaining Work

**Updated:** 2026-12-11

Current state is in `RIFE_INTEGRATION_STATUS.md`. This file lists what is left, in order.

## Architecture

```
D3D12Component::setup()            option VR_RIFEFrameGeneration (off by default)
        |
        v
RIFEFrameGenerator                 src/mods/vr/RIFEInference.*
        |
        v
RIFEInference
   D3D12 side:  shared buffers + NT handles, fence        (created, unused so far)
   Model side:  rife::Net, loaded on a worker thread      (works)
        |
        v
rife::Net                          src/mods/vr/rife/RifeNet.*
   ncnn::Net + rife.Warp layer, on ncnn's own Vulkan device
```

The earlier hand-written Vulkan instance and device were removed. ncnn runs the model on
a device it creates itself, so memory imported into a second device could never reach it.

## 1. Validate on Windows

Build the DLL and run `rife-smoke-test` on the GPU (commands in the status file).
Nothing below is worth starting until the per-eye timing is known.

## 2. Decide how frames reach the model

`rife::Net::interpolate()` takes planar float RGB in system memory. Two ways to feed it:

- **Readback path**: copy the D3D12 frames to a readback buffer, convert on the CPU, run
  the model, upload the result. Simple and works with stock ncnn, but adds two GPU/CPU
  round trips per generated frame. Good enough to judge image quality, not for shipping.
- **Zero-copy path**: import the shared D3D12 buffers into ncnn's Vulkan device and run
  the model on `ncnn::VkMat` inputs. This needs `VK_KHR_external_memory_win32` enabled on
  ncnn's device, which the pinned release does not do, so ncnn has to be patched (or a
  newer release checked for it). It also needs pack/unpack compute shaders between the
  game's texture format and the model's planar float layout, and the model must run on
  the same adapter as the game.

## 3. Implement `generate_interpolated_frame()`

Replace the passthrough copy with the path chosen above, keeping `Stats` up to date.

## 4. Submit generated frames

Nothing calls `RIFEFrameGenerator::generate_frame()` yet. Deciding where a generated
frame enters the OpenXR/OpenVR submit path, and how it interacts with frame pacing, is
its own piece of design work.

## 5. Performance

Only meaningful once steps 1 to 3 exist: per-eye timing, VRAM use, and whether a smaller
input resolution or a lighter model is needed to fit a VR frame budget.
