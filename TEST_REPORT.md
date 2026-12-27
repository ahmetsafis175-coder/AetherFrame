# Test report (dev/phase1-2)

| Kind | What ran | Where | Result |
|---|---|---|---|
| CPU | C++ unit tests + self-test 360p, with ASan + UBSan | Linux (local and GitHub Actions) | pass |
| CPU | 9 Python tests of the reference implementation (not of the Windows program) | Linux | pass |
| Simulated | memory budget maths, fit ladder, GPU report text | Linux and Windows | pass |
| Software GPU | 34 HLSL kernels with fxc; self-test on Microsoft WARP (Direct3D 11), incl. memory estimate = real allocation and refusal at a 1 MB budget | GitHub Actions (Windows) | pass |
| Real GPU | Quadro M4000M | - | **not run** |
| Real games | Minecraft, Roblox, GTA V | - | **not run** |

Passing CPU or WARP tests does not show that the program works on a real GPU or in a game, and no speed figure from them means anything.

Memory computed for 1920x1080, Flow Scale 25 %, without upscaling: 240 MB (swap chain included), budget on a 4 GB card: 2252 MB.

## Not implemented yet
GPU usage / temperature / clock monitoring, CPU and RAM meters, Balanced / Quality presets, a tabbed interface, Safe Mode,
recovery after a GPU reset (the program stops with a message), Windows Graphics Capture, Vulkan / OpenGL specific paths,
ONNX models, exclusive full screen. Anti-cheat behaviour is untested.
