"""Parity check: native engine (HLSL kernels executed on the CPU) vs the Python reference engine vs ground truth.

  python3 -I tools/parity.py [--seeds 101 102] [--pairs 2] [--speeds 3 8 14] [--factor 2]
Run from the AETHERFRAME root so that `aetherframe` is importable (adds it to sys.path itself).
"""
import argparse, os, subprocess, sys, tempfile, time
import numpy as np, cv2

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from aetherframe.synth import Scene, TEST_TEXTURES            # noqa: E402
from aetherframe.interp import FrameGenerator                 # noqa: E402
from aetherframe.flow import AetherFlow                       # noqa: E402
from aetherframe.metrics import psnr                          # noqa: E402

EXE = os.environ.get("AE_CPU_TEST", os.path.join(ROOT, "native", "build", "ae_cpu_test"))   # path of the built ae_cpu_test


def read_flow(path):
    with open(path, "rb") as f:
        w, h, c = np.fromfile(f, np.int32, 3)
        return np.fromfile(f, np.float32).reshape(h, w, c)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[101, 102])
    ap.add_argument("--pairs", type=int, default=2)
    ap.add_argument("--speeds", type=int, nargs="+", default=[3, 8, 14])
    ap.add_argument("--factor", type=int, default=2)
    a = ap.parse_args()
    gen_py = FrameGenerator(AetherFlow(global_init=False), 1.0 / a.factor)
    gen_py_gi = FrameGenerator("aether", 1.0 / a.factor)
    rows = []
    tmp = tempfile.mkdtemp(prefix="aeparity-")
    for sp in a.speeds:
        res = {k: [] for k in ("native", "python-noglobal", "python", "repeat", "blend")}
        epe = []
        for sd in a.seeds:
            n = 2 * a.pairs
            fr = Scene(sd, speed=sp, textures=TEST_TEXTURES, n_frames=n + 2).render(n + 2)
            for i in range(0, n, 2):
                f0, gt, f1 = fr[i], fr[i + 1], fr[i + 2]
                p0, p1, po, pf = (os.path.join(tmp, x) for x in ("f0.ppm", "f1.ppm", "out.ppm", "flow"))
                cv2.imwrite(p0, f0); cv2.imwrite(p1, f1)
                r = subprocess.run([EXE, "--f0", p0, "--f1", p1, "--t", "0.5", "--factor", str(a.factor), "--out", po, "--flows", pf],
                                   capture_output=True, text=True)
                if r.returncode:
                    print(r.stdout, r.stderr); sys.exit("harness failed")
                out = cv2.imread(po)
                res["native"].append(psnr(out, gt))
                res["python-noglobal"].append(psnr(gen_py.interpolate(f0, f1, 0.5), gt))
                res["python"].append(psnr(gen_py_gi.interpolate(f0, f1, 0.5), gt))
                res["repeat"].append(psnr(f0, gt))
                res["blend"].append(psnr(((f0.astype(np.float32) + f1) * 0.5 + 0.5).astype(np.uint8), gt))
                fl = gen_py.estimate_flows(f0, f1)
                nf = read_flow(pf + ".f01.bin")[..., :2]
                epe.append(float(np.linalg.norm(nf - fl.f01, axis=2).mean()))
        rows.append((sp, {k: float(np.mean(v)) for k, v in res.items()}, float(np.mean(epe))))
        last = r.stdout
    print("PSNR dB (mean over %d pairs), speed = px per 60 fps frame" % (len(a.seeds) * a.pairs))
    print("%6s %9s %16s %9s %9s %9s %12s" % ("speed", "native", "python-noglobal", "python", "repeat", "blend", "flowEPE(px)"))
    for sp, d, e in rows:
        print("%6d %9.2f %16.2f %9.2f %9.2f %9.2f %12.4f" % (sp, d["native"], d["python-noglobal"], d["python"], d["repeat"], d["blend"], e))
    print("\nlast harness run:\n" + last)


if __name__ == "__main__":
    main()
