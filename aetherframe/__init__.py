"""AETHERFRAME - standalone AI frame generation and upscaling engine.

Phase 1 (this package): reference engine in Python/NumPy/OpenCV.
  flow.py    own pyramidal optical-flow estimator (AetherFlow)
  interp.py  frame generator: flow projection, occlusion handling, warp, blend
  net.py     AetherNet - our own small neural network, trained from scratch (pure NumPy)
  upscale.py upscaler + contrast-adaptive sharpening
  synth.py   procedural game-like scene generator (ground-truth data for training/benchmarks)
"""

__version__ = "1.1.0-phase1"
