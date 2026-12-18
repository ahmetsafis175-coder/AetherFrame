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

## Licence / الترخيص

**EN** — MIT License: you may use, copy, modify, share and sell it; keep the copyright notice; no warranty. Full text: [`LICENSE`](LICENSE). Third-party components and trademarks: [`NOTICE.txt`](NOTICE.txt). This is a plain statement, not legal advice.

**AR** — ترخيص MIT: يحق لك استخدامه ونسخه وتعديله ومشاركته وبيعه بشرط إبقاء إشعار حقوق النشر، ودون أي ضمان. النص الكامل في [`LICENSE`](LICENSE). المكوّنات الخارجية والعلامات التجارية في [`NOTICE.txt`](NOTICE.txt). هذا توضيح بسيط وليس استشارة قانونية.
