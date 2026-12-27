# Changelog

## 0.1.9 (there was no published 0.1.8: that build number was a development-branch run)
- GPU memory budget: 55 % of dedicated memory, cap 3072 MB, 512 MB kept free (`--vram-percent`, `--vram-cap-mb`, `--vram-reserve-mb`,
  or `vram_percent` / `vram_cap_mb` / `vram_reserve_mb` in settings.ini). Windows' free amount is respected. A setting that does not fit
  is reduced (AI upscaling, then Flow Scale, then sharpening) or refused with a clear message.
- Graphics card report (`--gpu-info`, also in the self-test and the log).
- Fixed: the self-test report could not be saved when the Windows user name is not ASCII (for example Arabic).
- Fixed: a Flow Scale too coarse for a very small window stopped live mode.
- Hardened the one unbounded text format in the window (no overflow was found in practice).
- Build: no release if the HLSL check, the build, the WARP self-test or the CPU tests fail; fxc missing is now a failure;
  CPU tests run with AddressSanitizer and UndefinedBehaviorSanitizer.

## 0.1.7
- HUD text: persistent-static mask over two frame pairs; generated pixels never sample HUD pixels.

## 0.1.6 and earlier
- Real-footage tools, new website; large motion, frame edges, occlusion, pacing log (0.1.5); clamped bicubic warp; AI (learned) upscaling.
