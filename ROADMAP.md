# خطة التطوير / Roadmap

آخر تحديث: 2026-12-28. للمتابعة في أي وقت: اكتب «اكمل»، ويبدأ العمل من أول بند غير منجز.
To continue at any time: say "continue"; work resumes at the first open item.

## متى نعتبر البرنامج «نهائيًا»؟ / Definition of done
1. يعمل على Windows 11 مع Quadro M4000M دون انهيار لمدة 30 دقيقة في Minecraft وRoblox وGTA V.
2. زمن المعالجة المقاس على الكرت يتسع داخل زمن الإطار (مثلًا أقل من 16 ms للعبة 40 إطار/ث).
3. لا تشويش واضح في نص الواجهة ومؤشر التصويب أثناء اللعب.
4. الأرقام المعروضة (FPS، التأخير، الحرارة) صحيحة.

## بانتظارك أنت (لا يمكن إنجازه بدون جهازك) / Needs the user's PC
- [ ] تثبيت آخر إصدار ثم «اختبر كرت الشاشة» وإرسال selftest.txt
- [ ] «اختبر العرض (بلا لعبة)» وإرسال log.txt وصورة للنافذة
- [ ] تجربة لعبة (Ctrl+Alt+F7) ووصف ما تراه أو تسجيل مقطع قصير

## يمكن إنجازه قبل ذلك / Can be done without it
- [x] حماية نص الواجهة (0.1.13)
- [x] حماية مؤشر التصويب شبه الشفاف (0.1.16)
- [ ] تحسين المشاهد الأضعف في القياس (أنماط متكررة، حواف الأجسام السريعة)
- [ ] تقليل عدد مراحل الحساب لكرت M4000M دون خسارة جودة
- [x] احتساب تكلفة ضبابية الإطارات الحقيقية في متحكم الجودة (0.1.18)
- [ ] واجهة بصفحات (Home / Frame Generation / Upscaling / Monitor / Settings)
- [ ] التقاط عبر Windows Graphics Capture

## نتائج تجارب (لم تُعتمد) / Experiments, not adopted
CPU benchmark, 2026-12-28. Decide again once GPU times from the M4000M are known.
- `minCoarse=8` + `candD2=18`: mean PSNR +0.26 dB, worst scene -0.7 dB, 72 more GPU passes.
- `candD1=8` + `candD2=24`: +0.21 dB, one repeating-pattern scene -2 dB.
- `itersCoarse=2`: 66 fewer passes, but the screen-edge scene loses up to 4.5 dB.
- `candMask=126` (Performance candidate): 20 % less memory traffic, -0.24 dB.

## لا يمكن تحقيقه / Not achievable
تأخير صفري، أو جودة تساوي DLSS (تحتاج متجهات حركة من داخل اللعبة وكرت RTX).
