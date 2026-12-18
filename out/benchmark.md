# AETHERFRAME benchmark (measured)

Test content: synthetic game-like scenes on **held-out photo textures**; ground truth = the real in-between frame.

Speed = camera speed in px per 60-fps frame at 640x360 (the 30-fps input moves twice that between frames).

## 30 -> 60 FPS interpolation

| speed | method | PSNR dB | SSIM | ms/frame |
|---|---|---|---|---|
| 3 | Repeat frame | 21.73 | 0.6765 | 0 |
| 3 | Linear blend | 25.58 | 0.7798 | 0 |
| 3 | AETHER (engine only) | 32.75 | 0.9611 | 62 |
| 3 | AETHER + AetherNet | 32.67 | 0.9611 | 492 |
| 3 | OpenCV DIS flow (baseline) | 32.48 | 0.9618 | 45 |
| 8 | Repeat frame | 16.92 | 0.3444 | 0 |
| 8 | Linear blend | 19.13 | 0.3824 | 0 |
| 8 | AETHER (engine only) | 25.12 | 0.8388 | 63 |
| 8 | AETHER + AetherNet | 25.30 | 0.8374 | 487 |
| 8 | OpenCV DIS flow (baseline) | 25.60 | 0.8572 | 45 |
| 14 | Repeat frame | 15.22 | 0.2472 | 0 |
| 14 | Linear blend | 17.06 | 0.2552 | 0 |
| 14 | AETHER (engine only) | 21.17 | 0.6744 | 62 |
| 14 | AETHER + AetherNet | 21.44 | 0.6733 | 493 |
| 14 | OpenCV DIS flow (baseline) | 22.01 | 0.7215 | 45 |

## Upscaling 2x (downscale ground truth by 2, then upscale back)

| method | PSNR dB | SSIM | sharpness vs original |
|---|---|---|---|
| Bilinear | 29.68 | 0.9477 | 0.13 |
| Bicubic | 31.42 | 0.9675 | 0.23 |
| Lanczos | 31.81 | 0.9683 | 0.24 |
| Lanczos + CAS 0.5 | 32.00 | 0.9651 | 0.37 |
| Lanczos + CAS 0.8 | 31.67 | 0.9571 | 0.44 |

## Time per generated frame at 640x360 on this machine (CPU, NumPy/OpenCV)

| stage | ms |
|---|---|
| flow (both directions) | 29 |
| projection + warp + cues | 35 |
| AetherNet inference (NumPy/CPU) | 436 |
