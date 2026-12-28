# Changelog

## 0.1.18
- With motion blur on, the automatic quality controller now counts the blur of the captured frames too, so it no longer
  under-estimates the GPU load. Unit test added for the calculation. Not run on a real GPU.

## 0.1.16
- Half-transparent crosshairs and other thin static lines are now protected. CPU reference, test clip: crosshair area
  21.5 -> 32.9 dB; whole frame 35.1 -> 35.3 dB; ammo text and benchmark mean essentially unchanged.
- ROADMAP.md: what "finished" means and where development stands.

## 0.1.13
- HUD: faint rim pixels are now protected over moving backgrounds too (limit 40 -> 60). Test clip HUD region 38.30 -> 39.13 dB,
  worst sampled frame 29.9 -> 33.1 dB or better; whole frame and benchmark mean unchanged. One synthetic scene (hud8) loses up to
  0.4 dB, another (hud18) gains up to 0.3 dB.

## 0.1.11
- HUD: the static-pixel mask now only trusts identical pixels that have contrast (glyph and icon edges) and grows 5 px instead of 3.
  CPU reference, synthetic scenes: HUD text region of the test clip 32.55 -> 38.30 dB, whole frame 35.59 -> 35.71 dB,
  18-scene benchmark mean 39.88 -> 39.98 dB. Costs a few more shader reads per pixel; GPU time unmeasured.
- Optional motion blur, off by default (`--motion-blur 0..100`, or the window). It softens the picture on purpose.
- Presets Performance / Balanced / Quality (`--preset`): shortcuts for Flow Scale and Performance mode.
- Safe mode (`--safe`); after a failure in live mode the program restarts once in safe mode.
- Monitoring on the on-screen display and in the log: GPU load / temperature / clock (NVIDIA only), video memory, CPU, RAM,
  frame time, real and generated frame counts. Unreadable values show "n/a".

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
