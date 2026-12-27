# AETHERFRAME

**EN** — A standalone (not a mod) frame-generation program for games on Windows. It works from the final image the game displays, generates extra frames on your graphics card (Direct3D 11 compute), and needs no Python or developer tools: download the installer from **[Releases](../../releases/latest)**.
Early build: the algorithms are verified on CPU against a reference; the Windows app has not yet been run on real GPUs and games. See the website (`docs/index.html`) for the honest list of limits.

**AR** — برنامج مستقل (ليس Mod) لتوليد الإطارات للألعاب على ويندوز، يعمل على الصورة النهائية التي تعرضها اللعبة ويولّد الإطارات الإضافية على كرت الشاشة (Direct3D 11). لا يحتاج بايثون ولا أدوات مطورين: نزّل المُثبّت من صفحة **[Releases](../../releases/latest)**.
إصدار مبكر: الخوارزميات فُحصت على المعالج أمام مرجع، أما تطبيق ويندوز فلم يُشغَّل بعد على كروت وألعاب حقيقية. حدود البرنامج مكتوبة بصراحة في الموقع (`docs/index.html`).

## Layout / البنية

| Folder | What |
|---|---|
| `native/` | C++ + HLSL engine, Windows app (control window, capture, display), CPU reference tool |
| `installer/` | Inno Setup script, release notes template, portable README |
| `.github/workflows/build.yml` | Cloud build: compiles the exe, tests it on a software GPU (WARP), makes Setup.exe + portable zip, publishes a Release |
| `docs/` | The website (GitHub Pages serves this folder) + the phase-1 Python package zip |
| `aetherframe/`, `models/`, `tests/`, `tools/`, `out/` | Phase 1: the Python reference engine, trained model, tests, benchmark report |

* Publishing guide (Arabic): [`PUBLISH_AR.md`](PUBLISH_AR.md)
* Native engine details (Arabic): [`native/README_AR.md`](native/README_AR.md)
* Phase-1 Python package (Arabic): [`README_PHASE1_AR.md`](README_PHASE1_AR.md)

## Test on your own gameplay clip / اختبر على مقطع لعبتك

**EN** — Record a game at **60 FPS** (10–20 s) and run `python3 -I tools/make_compare.py clip.mp4 --out compare.mp4`. The tool hides every second real frame, generates it, and reports how close the generated frame is to the real one (PSNR) for frame repeat, linear blend and AETHERFRAME, then writes the side-by-side video used on the website. Without a recording you can render the synthetic stand-in with `tools/render_test_clip.py`. Needs `numpy`, `opencv-python` and `ffmpeg`.

Image enhancement (upscaler + sharpening) is measured the same way with `tools/make_upscale_compare.py --tool <built ae_cpu_test>`: it shrinks a picture to half size, scales it back with the app's own kernels (`ae_cpu_test --upscale in.ppm --to WxH --mode 0..4 --sharpen 0..100 --out out.ppm`) and reports PSNR, SSIM and clarity against the original.

**Motion blur, presets, safe mode.** `--motion-blur 0..100` (off by default) blurs along the measured motion and leaves the HUD sharp; it adds GPU work and does not reduce delay. `--preset performance|balanced|quality` is a shortcut for Flow Scale and Performance mode. `--safe` shows real frames only; live mode also restarts once like that after a failure.

**Upscaling** cannot bring back detail the game did not render. For the sharpest picture run the game at the monitor's own resolution and leave upscaling off.

**AI (learned) upscale mode** — `--upscale ai` (or "AI learned" in the window). After the Lanczos upscale, a learned sharpening stage picks one of 216 trained 9x9 filters per pixel from the local edge direction / strength (the idea of Google's RAISR). It is machine learning, **not** a DLSS-style neural network, and it was trained on synthetic scenes only (`tools/ai_upscale.py train`). Its four kernels (`native/shaders/aether_ai.hlsl`) are optional: if they fail to compile on a machine, or the scale factor is outside about x1.12 .. x4, the program silently uses Lanczos. `python3 tools/ai_upscale.py check --tool <ae_cpu_test>` runs the app's kernels (as C++) and the numpy specification on the same pictures and compares them. Lab result on held-out synthetic scenes at x2: Lanczos 33.1 dB, strongest classic sharpening 33.9 dB, AI 34.8 dB; on text / hard edges it is about equal to the classic sharpening. Not yet tested on a real game or a real GPU.

**AR** — سجّل لعبة بسرعة **60 إطارًا** (10–20 ثانية) ثم شغّل الأمر أعلاه. الأداة تُخفي كل إطار حقيقي ثانٍ وتولّده، وتقيس قربه من الإطار الحقيقي، وتكتب فيديو المقارنة المستخدم في الموقع.

**Measure and train on your own footage** — `tools/ai_dataset.py clip.mp4 --out data/eval` cuts real 60 fps clips into frame triplets (scene cuts and standing-still pictures are dropped, motion is graded small / medium / large) and sharp pictures; `tools/ai_eval.py data/eval --tool <ae_cpu_test> [--variant NAME=key=value,...] [--json ...] [--sheet worst.png]` generates the middle frame of every triplet from its two neighbours and reports PSNR / SSIM against the frame the game really drew, next to the plain average and frame repeat, per motion size, plus a picture of the weakest triplets; `tools/ai_upscale.py train --real-hr data/train/hr [--real-lr DIR] [--no-synth] --header my_weights.h` trains the learned upscale filters on real pictures instead of (or besides) the synthetic scenes, and `eval --real-hr` checks them on a different clip. Arabic guide: `tools/AI_REAL_DATA_AR.md`. Tested here only on a synthetic clip re-encoded to H.264 (code paths, scene-cut handling, bucket split); no real game footage was available, so no real-game numbers exist yet.

**Sharper generated frames** (on by default; `--no-sharp-warp` turns it off) — the generated frame used to sample the two real frames with bilinear filtering, which softens every sub-pixel-shifted pixel. It now uses a Catmull-Rom bicubic limited to the range of the 2x2 neighbourhood (no ringing). Measured on synthetic triplets (real frame 1 vs the frame generated from frames 0 and 2, CPU build of the same kernels): clarity (Laplacian variance relative to the true frame) 69 -> 80 % on textured scenes and 56 -> 75 % on UI / hard-edge pictures at 960x540; PSNR +0.3 / +1.4 dB there; at 1920x1080 clarity 76 -> 83 % and 66 -> 83 %, PSNR +0.9 dB on hard edges and unchanged on textured scenes. The sharp geometric self-test scene is unchanged (32.90 vs 32.93 dB). Cost: 16 instead of 4 texture reads per source frame per generated pixel. Not yet measured on a real GPU or a real game.

Tried and **not** shipped: a small convolutional network (3-4 layers, 8-16 channels, trained in numpy on the same synthetic data) reached only about +0.1 dB over the 216-filter AI mode at 16 times the arithmetic; and a learned post-filter for generated frames gave no PSNR gain (it only raised clarity a few points). The bicubic warp fixes the blur at its source instead.

**Large motion, frame edges, occlusions, HUD, cost split (v0.1.5)** — measured with `tools/bench_motion.py` (synthetic scenes rendered from a continuous-time model, so the exact in-between frame is known; the engine is the CPU build of the same HLSL kernels; generated frames at t = 1/4, 1/3, 1/2, 2/3, 3/4 of each pair are scored; 960x540, flow factor 2). Old = v0.1.4 behaviour, new = this version. PSNR against the exact frame:

| scene | old | new |
|---|---|---|
| pure pan 24 / 36 / 48 / 64 px per source frame | 38.8 / 38.3 / 29.7 / 25.1 dB | 48.6 / 49.4 / 38.6 / 43.4 dB |
| frame-edge strip (content entering / leaving) | 25.5 dB | 36.1 dB |
| repeating stripes (20 px period at 9 px / 24 px at 11 px), grid, fence | 34.0 / 33.5 / 28.0 / 29.3 dB | 56.1 / 46.5 / 29.8 / 29.4 dB |
| band around objects crossing the background (halo / ghost zone), normal / fast objects | 24.9 / 24.9 dB, mean abs. error 8.8 / 8.7 | 25.9 / 25.6 dB, mean abs. error 5.9 / 5.6 |
| HUD (opaque + half transparent) over a moving background, HUD +/-26 px | 31.3 / 24.3 dB | 33.1 / 27.1 dB |
| mean over all 18 scenes | 32.2 dB | 38.9 dB |

What changed: (1) the motion pyramid goes one level deeper (5 levels at 480x270 instead of 4) -- the largest single gain for large motion and repeating patterns; (2) a flow whose target lies outside the other frame is not splatted any more and a sample that falls outside the real frame gets no blend weight, so content entering or leaving at the frame edge comes from the frame that actually has it and the hole is filled from the valid neighbours (this was the reason edges and big pans collapsed); (3) multi-hypothesis flow selection (`flow_cand`): after the coarse-to-fine solver upsamples to a level, every pixel may adopt the flow of a neighbour 4 or 12 px away if that matches the other frame better (on every level, the finest included), which stops a fast object from dragging the flow of the background next to it (share of background pixels with flow within 1 px of the truth, by distance from a fast object, `occl` scene: 0-4 px 2 % -> 12 %, 4-8 px 4 % -> 45 %, 8-20 px 21 % -> 80 %; the error of the picture around the object drops by about a third, less than the flow itself -- real halo behaviour in a game is not measured here); (4) the HUD detector asks for exactly identical pixels (tolerance 0, `--static-thr N` to relax it for a dithered HUD) because tolerance 3 froze isolated "identical" pixels of moving content, and it grows the mask only around dense clusters of identical pixels so the soft rim of a glyph is part of the HUD; the mask no longer distorts the background behind and around it.

**HUD text fix (v0.1.7).** Thin HUD text (an ammo counter over a moving background) used to be warped with the background and came out as ghost copies. Two changes: a pixel counts as "persistently static" only if it was identical in this source pair *and* in the previous one (the engine keeps one small RGBA8 history texture; a coincidence in moving content never lasts two pairs), which allows the soft rim of a glyph to join the mask next to just 2 such pixels instead of 8; and a generated pixel never samples a real-frame pixel inside the mask (it takes the other frame), so nothing drags a ghost of the text along the motion. Measured on the synthetic game-like scene (CPU engine, 12 pairs): PSNR of the ammo-text region 24.4 -> 32.9 dB, whole frame 34.0 -> 34.7 dB; the 18-scene motion benchmark does not regress (largest change -0.06 dB; the two game scenes with a HUD gain +1.0 and +0.3 dB). Not measured on a real game or a real GPU. A simpler fix (cluster size 2 without the history) was tried and rejected: it froze moving content (-7 dB on the `edge` scene, -4 dB on `grid`). Two ideas did not help and are not in the code: ignoring HUD pixels inside the motion solver, and growing the mask from edge pixels (it froze moving grass).

**Cost split.** The flow projection (splat + push-pull + occlusion cues, 24 dispatches) used to be rebuilt for every generated frame. It is now built once per source pair at t = 1/2 by the first generated frame; every other generated frame derives its flows from it in one small pass (`proj_advect`: the point that is at p at time t was at p + (1/2 - t)v at time 1/2) and then warps/blends. Quality is unchanged on average (all 82 scored frames, mean over frames: 38.19 dB with the reuse vs 38.07 dB with a projection built for every t; the worst single frame is 0.4 dB lower; self-test at t = 1/4 and 3/4: 35.04 vs 35.22 dB). Counted per source pair on the CPU build (dispatches are exact; MB = texel bytes read + written, no cache model, a hardware-independent proxy -- *not* GPU milliseconds), 960x540:

| | x2 | x3 | x4 | x8 |
|---|---|---|---|---|
| dispatches old -> new | 335 -> 328 (-2 %) | 361 -> 331 (-8 %) | 387 -> 332 (-14 %) | 491 -> 340 (-31 %) |
| texel traffic old -> new, mean of `occl` and `pan24` | 2324 -> 2161 MB (-7 %) | 2570 -> 2358 (-8 %) | 2817 -> 2497 (-11 %) | 3803 -> 3169 (-17 %) |
| texel traffic old -> new, texture-rich worst case (`occl`) | 2324 -> 2393 (+3 %) | 2570 -> 2590 (+1 %) | 2817 -> 2729 (-3 %) | 3803 -> 3401 (-11 %) |

The analysis uses fewer Lucas-Kanade steps (one on the finest level, three on the coarser ones, because the candidate selection supplies the good start) but runs the candidate selection on every level: 2077 -> 1682 MB on `pan24`, 2077 -> 2146 MB (+3 %) on the texture-rich `occl`. The first generated frame costs 12 % more (247 -> 276 MB); analysis + first generated frame, i.e. the work before the first generated picture can be shown, is between -16 % and +4 % of the old one (the budget allowed up to +60 %; it was not needed). Every later generated frame needs 2 instead of 26 dispatches and 168 instead of 247 MB (the full-resolution warp, 138 MB, is what is left). So x3 is about equal in the worst case and cheaper on average, x4 is cheaper in both, and the gap widens with the multiplier. Run `ae_cpu_test --f0 a.ppm --f1 b.ppm --factor 2 --multi 4` to see the table for any pair; the self-test prints the same split.

**Latency.** The unavoidable part is unchanged: the newer real frame is shown (N-1)/N of a source period after it arrived (x2: P/2). What changed is only the GPU work before the first generated frame can be shown (traffic proxy: -16 % to +4 % depending on the scene, so "slightly lower" holds on average but not on every picture). The OSD shows "extra delay + GPU ms" (the GPU part is measured on the card), and the log now has a line per second `pacing: N scheduled frames, K late, mean start lateness, worst` -- the measured delay of every frame against its schedule. Nothing was measured on a real GPU yet.

Limits: synthetic scenes only; no real game or GPU measurement; the occlusion halo itself improved far less than the flow underneath it; `game16g4` (about 190 px between real frames) is still around 19 dB.

## Licence / الترخيص

**EN** — MIT License: you may use, copy, modify, share and sell it; keep the copyright notice; no warranty. Full text: [`LICENSE`](LICENSE). Third-party components and trademarks: [`NOTICE.txt`](NOTICE.txt). This is a plain statement, not legal advice.

**AR** — ترخيص MIT: يحق لك استخدامه ونسخه وتعديله ومشاركته وبيعه بشرط إبقاء إشعار حقوق النشر، ودون أي ضمان. النص الكامل في [`LICENSE`](LICENSE). المكوّنات الخارجية والعلامات التجارية في [`NOTICE.txt`](NOTICE.txt). هذا توضيح بسيط وليس استشارة قانونية.
