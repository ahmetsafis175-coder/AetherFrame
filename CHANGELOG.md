# Changelog

## 0.1.24
- AI upscaling retrained with some noisy and JPEG-compressed input (same network size, so the same GPU cost). Engine, x2, CPU:
  noisy input +0.4 to +0.85 dB, compressed input +0.1 to +0.3 dB over 0.1.22. Cost: clean photos 39.40 -> 39.16 dB; clean text,
  shapes and game-like pictures within 0.07 dB. Not run on a real GPU or a game.

## 0.1.22
- FPS limiter for the frames AETHERFRAME shows (window, `--fps-limit`). It cannot limit how many frames the game renders.
- HUD protection can be switched off (window, `--no-hud`); HUD and limit are saved in the per-game profile.
- Live controls: Ctrl+Alt+PageUp/PageDown (x2..x8), Home (HUD protection), End (FPS limit); saved for the game and listed on the on-screen display.
- Plugins: one HLSL effect on every shown frame, from `%LOCALAPPDATA%\AETHERFRAME\plugins` (three examples are created there).
- Buttons: open the game profiles, make an error report, check for updates (goes online only when pressed).
- Not run on a real GPU or in a game.

## 0.1.20
- AI upscaling is now a small neural network (5 layers, 16 features) instead of the 216 learned filters. x2 PSNR on pictures not
  used for training, CPU build: text 26.9 -> 30.8 dB, shapes 29.5 -> 32.5, game-like 37.7 -> 39.5, photos 39.5 -> 39.4.
  At x1.5 photos are 0.6 dB lower than before; text, shapes and the game-like scene are higher. GPU time unmeasured (expect more
  than before). `tools/sr_train.py` + `tools/sr_export.py` replace `tools/ai_upscale.py`.
- Crosshair: no more ghost copies of its arms beside it, and arms stay at full strength (a sample that would mix in protected
  pixels is rejected; thin static lines get a 1 px margin). Test clip crosshair area 31.5 -> 33.0 dB; ammo text unchanged to
  slightly better; 18-scene mean 39.98 -> 39.95 dB (one hard-edge scene -0.4 dB). Small specks can still appear near it.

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
