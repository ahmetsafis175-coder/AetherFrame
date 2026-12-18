## AETHERFRAME @VERSION@ (early build / نسخة مبكرة)

**EN** — Download **AETHERFRAME-Setup-@VERSION@.exe**, run it, open AETHERFRAME. Prefer no installer? Use the **portable zip**.
Windows may show "Windows protected your PC" (the file is not code-signed yet): **More info → Run anyway**.

**AR** — حمّل **AETHERFRAME-Setup-@VERSION@.exe** وشغّله ثم افتح AETHERFRAME. إن لم ترد مُثبّتًا استعمل **النسخة المحمولة (zip)**.
قد يعرض ويندوز «Windows protected your PC» لأن الملف غير موقَّع رقميًا بعد: **More info ثم Run anyway**.

### New in this build / الجديد
- **Two graphics cards (Intel + NVIDIA laptops):** the graphics card is now picked automatically (the strongest one). If your screen belongs to the other card, AETHERFRAME captures there, copies each frame through system memory and does all the work on the strong card (a few ms extra). Written, logic unit-tested, **never run on a real two-GPU laptop**.
- **Ctrl+Alt+F7** starts / stops scaling the game that is in front, with no countdown. The cloud build now writes a short error summary and an HLSL per-kernel compile check, so a failed build is easy to report.
- **Flow Scale** (100/50/33/25/20 %) and a **Performance mode**; **upscaling** (Nearest / Bilinear / Bicubic / Lanczos) with a limited **sharpen**; multipliers **x2 to x8** or a **target FPS**; game-window capture with a countdown; per-game profiles; an on-screen stats panel (**Ctrl+Alt+F8**); an automatic quality controller (starts in Performance mode on cards with 4 GB or less).
- **Delay:** zero is impossible with interpolation. Fixed xN adds P × (1 − 1/N) (x2: half a source frame), adaptive adds about one source frame. We keep the present queue at one frame; the Windows compositor's own delay is outside our control.
- **1080p native:** upscaling is optional; at 1080p with it off the program only generates frames. The self-test now measures 1080p on your card and prints what a 30 / 45 / 60 FPS game would become on a shared card. The engine contains no neural network yet, so this is not DLSS-level.
- Upscaling is our own classic algorithms, not DLSS / FSR. All the Windows-side code (capture crop, overlay, quality controller, profiles) has **never run on real hardware**; speed on a real card is unmeasured.
- **جديد:** Flow Scale ووضع الأداء، ورفع الدقة مع شحذ محدود، ومضاعفة ×2 حتى ×8 أو معدل مستهدف، والتقاط نافذة اللعبة بعد عدّ تنازلي، وملف لكل لعبة، ولوحة إحصائيات (Ctrl+Alt+F8)، ومراقب جودة تلقائي. «صفر تأخير» مستحيل مع الاستيفاء؛ نضيف P × (1 − 1/N) في المضاعفة الثابتة ونحو P في المتكيّفة. كل ما في جهة ويندوز لم يُجرَّب على عتاد حقيقي، والسرعة على كرت حقيقي غير مقاسة.

### What is verified / ما الذي تم التحقق منه
- The same 26 kernels were verified on the CPU against the reference implementation (frame generation matches to 0.01 dB); the upscaler, pacing, quality-controller and profile logic have unit tests and ASan/UBSan runs.
- Build-server self-test on Microsoft's software renderer (WARP): **@SELFTEST_STATUS@**. Speed on that run means nothing (no real GPU).
- **Not yet verified:** real-GPU speed (e.g. 1080p at 60), behaviour inside real games, anti-cheat compatibility.
- Works with windowed / borderless games. Not exclusive fullscreen. No HDR yet.
- Something wrong? Press **Open the log folder** in the program and send `log.txt` (it records the graphics card, checks, errors and speed). **Test the display (no game)** checks the engine and the window without a game.
- ملف السجل: زر «افتح مجلد السجل» ثم أرسل `log.txt` عند أي مشكلة. وزر «اختبر العرض (بلا لعبة)» يفحص المحرك والنافذة بلا لعبة.

<details><summary>Self-test report (software renderer)</summary>

```
@SELFTEST_REPORT@
```

</details>

SHA-256 checksums are in `SHA256SUMS.txt`.
