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

**AI (learned) upscale mode** — `--upscale ai` (or "AI learned" in the window). After the Lanczos upscale, a learned sharpening stage picks one of 216 trained 9x9 filters per pixel from the local edge direction / strength (the idea of Google's RAISR). It is machine learning, **not** a DLSS-style neural network, and it was trained on synthetic scenes only (`tools/ai_upscale.py train`). Its four kernels (`native/shaders/aether_ai.hlsl`) are optional: if they fail to compile on a machine, or the scale factor is outside about x1.12 .. x4, the program silently uses Lanczos. `python3 tools/ai_upscale.py check --tool <ae_cpu_test>` runs the app's kernels (as C++) and the numpy specification on the same pictures and compares them. Lab result on held-out synthetic scenes at x2: Lanczos 33.1 dB, strongest classic sharpening 33.9 dB, AI 34.8 dB; on text / hard edges it is about equal to the classic sharpening. Not yet tested on a real game or a real GPU.

**AR** — سجّل لعبة بسرعة **60 إطارًا** (10–20 ثانية) ثم شغّل الأمر أعلاه. الأداة تُخفي كل إطار حقيقي ثانٍ وتولّده، وتقيس قربه من الإطار الحقيقي، وتكتب فيديو المقارنة المستخدم في الموقع.

**Sharper generated frames** (on by default; `--no-sharp-warp` turns it off) — the generated frame used to sample the two real frames with bilinear filtering, which softens every sub-pixel-shifted pixel. It now uses a Catmull-Rom bicubic limited to the range of the 2x2 neighbourhood (no ringing). Measured on synthetic triplets (real frame 1 vs the frame generated from frames 0 and 2, CPU build of the same kernels): clarity (Laplacian variance relative to the true frame) 69 -> 80 % on textured scenes and 56 -> 75 % on UI / hard-edge pictures at 960x540; PSNR +0.3 / +1.4 dB there; at 1920x1080 clarity 76 -> 83 % and 66 -> 83 %, PSNR +0.9 dB on hard edges and unchanged on textured scenes. The sharp geometric self-test scene is unchanged (32.90 vs 32.93 dB). Cost: 16 instead of 4 texture reads per source frame per generated pixel. Not yet measured on a real GPU or a real game.

Tried and **not** shipped: a small convolutional network (3-4 layers, 8-16 channels, trained in numpy on the same synthetic data) reached only about +0.1 dB over the 216-filter AI mode at 16 times the arithmetic; and a learned post-filter for generated frames gave no PSNR gain (it only raised clarity a few points). The bicubic warp fixes the blur at its source instead.

## Licence / الترخيص

**EN** — MIT License: you may use, copy, modify, share and sell it; keep the copyright notice; no warranty. Full text: [`LICENSE`](LICENSE). Third-party components and trademarks: [`NOTICE.txt`](NOTICE.txt). This is a plain statement, not legal advice.

**AR** — ترخيص MIT: يحق لك استخدامه ونسخه وتعديله ومشاركته وبيعه بشرط إبقاء إشعار حقوق النشر، ودون أي ضمان. النص الكامل في [`LICENSE`](LICENSE). المكوّنات الخارجية والعلامات التجارية في [`NOTICE.txt`](NOTICE.txt). هذا توضيح بسيط وليس استشارة قانونية.
