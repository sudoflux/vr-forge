# RIFE Integration Status

**Updated:** 2026-12-11
**Status:** The model loads and interpolates. No frames are generated in VR yet.

## What works

- **Model core** (`src/mods/vr/rife/RifeNet.*`, `RifeWarp.*`): loads RIFE v4.6 through ncnn
  and interpolates between two frames. It has no D3D12 or Windows dependencies.
- **`rife.Warp` layer**: the model uses this custom layer eight times and cannot load
  without it. It is adapted from rife-ncnn-vulkan (MIT, notice in `RifeWarp.cpp`), with
  both a CPU and a Vulkan compute implementation.
- **Smoke test** (`tests/RifeSmokeTest.cpp`, target `rife-smoke-test`): generates two
  frames a known distance apart and checks the model's output against the exact
  in-between frame. Needs no game and no headset.
- **D3D12 wrapper** (`src/mods/vr/RIFEInference.*`): attaches to the game's device,
  loads the model on a worker thread, runs one small self-test and logs the result.
- **Option**: `VR_RIFEFrameGeneration`, off by default, shown below "Enable Hitch
  Diagnostics" as "RIFE frame generation (experimental, D3D12)". With it off, none of
  this code runs.

## What has been verified, and where

| Check | Result |
| --- | --- |
| Model files match rife-ncnn-vulkan `models/rife-v4.6` | Identical SHA-256 |
| Core + smoke test build against ncnn 20241226 | macOS/clang only |
| Smoke test, CPU path, 256x256 | Pass: error 0.0023 vs 0.0364 for a plain blend |
| Smoke test, CPU path, 300x270 (padding) | Pass |
| Smoke test, Vulkan path (GPU inference, Warp shaders) | Pass on macOS through MoltenVK (Apple M4 Pro) |
| Vulkan path on a Windows GPU driver | **Not run yet** |
| Windows/MSVC build of the DLL | **Not run yet** |
| D3D12 wrapper | Syntax-checked against stand-in headers only |

Timings from that macOS Vulkan run, one interpolated frame, including the upload and
download of the frames. They are from an Apple GPU, so treat them as a rough scale only:

| Frame size | Median |
| --- | --- |
| 256x256 | 6.8 ms |
| 1024x1024 | 33.4 ms |
| 2064x2208 (about one eye) | 149.5 ms |

A 90 Hz headset leaves about 11 ms per frame, so full eye resolution is far over budget
on that GPU. The Windows number from step 3 below is the one that matters.

## How to test on Windows

1. Configure with `-DUEVR_BUILD_COMPATIBILITY_TESTS=ON` and build.
2. Run the smoke test on the GPU. This is the first run of the Vulkan path:

   ```
   rife-smoke-test <repo>\models\rife-v4.6 256 256 --require-gpu
   ```

3. Time it at one eye's resolution. This number decides whether real-time use is
   feasible at all:

   ```
   rife-smoke-test <repo>\models\rife-v4.6 2064 2208 --require-gpu --runs 10
   ```

4. In a D3D12 game, enable the option and trigger a VR reset. Expect these log lines:

   ```
   [RIFE] Attached to D3D12: ...
   [RIFE] Model loaded on <GPU name> in ... ms
   [RIFE] Self-test passed: 256x256 interpolated in ... ms
   ```

The build copies `models/` beside `UEVRBackend.dll`. The model is also looked up in
`%APPDATA%\UnrealVRMod\models\rife-v4.6`.

## Known limits

- `generate_interpolated_frame()` is still a passthrough copy and nothing calls it.
- ncnn creates and owns its Vulkan device. The pinned release does not enable
  `VK_KHR_external_memory_win32` on it, so D3D12 memory cannot be imported into it.
  The shared D3D12 buffers are therefore unused so far; with the option on they cost
  `width * height * 18 * eyes` bytes of VRAM in total (about 160 MB at 2064x2208).
- ncnn picks its default GPU. It is not yet matched to the adapter the game renders on.
- ncnn and glslang are linked into `UEVRBackend.dll`. The size increase is unmeasured.

## Next steps

See `RIFE_IMPLEMENTATION_PROGRESS.md`.
