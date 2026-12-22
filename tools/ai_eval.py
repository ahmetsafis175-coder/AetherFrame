#!/usr/bin/env python3
"""Measure AETHERFRAME's frame generation on REAL footage.

  python3 tools/ai_dataset.py my_clip.mp4 --out data/eval                      # cut triplets (f0, f1, f2) first
  python3 tools/ai_eval.py data/eval --tool /path/to/ae_cpu_test               # then compare

For every triplet the app is given f0 and f2 and asked for the picture half way between them; f1 (the frame the game
really drew) is the truth. The same is done for two trivial methods (average of f0 and f2, repeat f0) so that the numbers
mean something: "ours" has to be clearly above both, and the gap on LARGE motion is what the benchmark tracks.

  --variant NAME=key=value,key=value    run the same triplets again with other settings, e.g. the old v0.1.4 behaviour:
      --variant old=maxLevels=5,minCoarse=20,itersFine=2,itersCoarse=4,candMask=0,staticDilate=0,staticThr=3,edgeMargin=0,reuseProjection=0
  --json FILE      write every number          --sheet FILE   write a picture of the worst triplets (f0 | truth | ours | error x4)

What this does NOT measure: delay (needs the real program and a camera or a photodiode), GPU time on your card,
or how it feels. It runs the same kernels as the GPU build, on the CPU (so a triplet takes seconds).
"""
import argparse, concurrent.futures as cf, glob, json, os, subprocess, sys, tempfile, time
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from aetherframe.metrics import psnr, ssim   # noqa: E402


def load_triplets(root, per_bucket):
    items = []
    for d in sorted(glob.glob(os.path.join(root, "triplets", "*"))):
        m = os.path.join(d, "meta.json")
        if os.path.exists(m):
            meta = json.load(open(m))
            meta["dir"] = d
            items.append(meta)
    if not items:
        sys.exit("no triplets under %s/triplets - run tools/ai_dataset.py first" % root)
    out = []
    for b in ("small", "medium", "large"):
        sel = [x for x in items if x["bucket"] == b]
        if len(sel) > per_bucket:
            idx = np.linspace(0, len(sel) - 1, per_bucket).round().astype(int)
            sel = [sel[i] for i in sorted(set(idx))]
        out += sel
    return out


def run_tool(tool, f0, f2, out, factor, sets):
    cmd = [tool, "--f0", f0, "--f1", f2, "--t", "0.5", "--factor", str(factor), "--out", out, "--no-cut"]
    for s in sets:
        cmd += ["--set", s]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not os.path.exists(out):
        raise RuntimeError("the tool failed on %s: %s" % (f0, (r.stderr or r.stdout)[-300:]))
    return cv2.imread(out)


def one(item, tool, factor, variants, tmp):
    n = os.path.basename(item["dir"])
    f = [cv2.imread(os.path.join(item["dir"], "f%d.png" % k)) for k in range(3)]
    p0, p2 = os.path.join(tmp, n + "_0.ppm"), os.path.join(tmp, n + "_2.ppm")
    cv2.imwrite(p0, f[0])
    cv2.imwrite(p2, f[2])
    t0 = time.time()
    res = {"ours": run_tool(tool, p0, p2, os.path.join(tmp, n + "_o.ppm"), factor, [])}
    for name, sets in variants:
        res[name] = run_tool(tool, p0, p2, os.path.join(tmp, "%s_%s.ppm" % (n, name)), factor, sets)
    res["average of f0 and f2"] = ((f[0].astype(np.uint16) + f[2].astype(np.uint16) + 1) // 2).astype(np.uint8)
    res["repeat f0"] = f[0]
    m = {k: (psnr(v, f[1]), ssim(v, f[1])) for k, v in res.items()}
    os.remove(p0); os.remove(p2)
    return n, item, f, res, m, time.time() - t0


def sheet(rows, path):
    tiles = []
    for n, item, f, res, m, _ in rows:
        w = 420
        sc = lambda im: cv2.resize(im, (w, int(im.shape[0] * w / im.shape[1])), interpolation=cv2.INTER_AREA)
        err = np.clip(np.abs(res["ours"].astype(np.int16) - f[1].astype(np.int16)) * 4, 0, 255).astype(np.uint8)
        row = np.hstack([sc(f[0]), sc(f[1]), sc(res["ours"]), sc(err)])
        cv2.putText(row, "%s  [%s, %.0f px]  ours %.1f dB" % (n, item["bucket"], item["motion_px_p90"], m["ours"][0]), (6, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
        tiles.append(row)
    top = np.hstack([np.full((22, 420, 3), 30, np.uint8)] * 4)
    for i, t in enumerate(("f0 (given)", "f1 (truth)", "ours", "error x4")):
        cv2.putText(top, t, (i * 420 + 6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(path, np.vstack([top] + tiles))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data")
    ap.add_argument("--tool", default=os.environ.get("AE_CPU_TEST", ""))
    ap.add_argument("--per-bucket", type=int, default=20, help="triplets per motion size (small / medium / large)")
    ap.add_argument("--factor", type=int, default=2)
    ap.add_argument("--variant", action="append", default=[], metavar="NAME=key=value,key=value")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2)))
    ap.add_argument("--json")
    ap.add_argument("--sheet")
    ap.add_argument("--worst", type=int, default=4)
    a = ap.parse_args()
    if not a.tool or not os.path.exists(a.tool):
        sys.exit("give --tool /path/to/ae_cpu_test (build it from native/, or take it from the release's tools folder)")
    variants = []
    for v in a.variant:
        name, _, kv = v.partition("=")
        if not name or not kv:
            sys.exit("--variant needs NAME=key=value[,key=value]")
        variants.append((name, [s for s in kv.split(",") if s]))
    items = load_triplets(a.data, a.per_bucket)
    print("%d triplets (%s)" % (len(items), ", ".join("%s %d" % (b, sum(x["bucket"] == b for x in items)) for b in ("small", "medium", "large"))), flush=True)
    rows = []
    with tempfile.TemporaryDirectory() as tmp, cf.ThreadPoolExecutor(a.jobs) as ex:
        futs = [ex.submit(one, it, a.tool, a.factor, variants, tmp) for it in items]
        for k, fu in enumerate(futs, 1):
            rows.append(fu.result())
            if k % 10 == 0 or k == len(futs):
                print("  %d / %d" % (k, len(futs)), flush=True)
    methods = ["ours"] + [v[0] for v in variants] + ["average of f0 and f2", "repeat f0"]
    report = {"triplets": len(rows), "buckets": {}}
    print()
    print("%-9s %4s  " % ("motion", "n") + "  ".join("%-26s" % m[:26] for m in methods))
    for b in ("small", "medium", "large", "ALL"):
        sel = [r for r in rows if b == "ALL" or r[1]["bucket"] == b]
        if not sel:
            continue
        cells, rep = [], {}
        for mname in methods:
            p = np.mean([r[4][mname][0] for r in sel]); s = np.mean([r[4][mname][1] for r in sel])
            cells.append("%5.2f dB  SSIM %.4f      " % (p, s))
            rep[mname] = {"psnr": round(float(p), 3), "ssim": round(float(s), 5)}
        wins = sum(r[4]["ours"][0] > r[4]["average of f0 and f2"][0] for r in sel)
        rep["triplets_where_ours_beats_average"] = "%d/%d" % (wins, len(sel))
        report["buckets"][b] = rep
        print("%-9s %4d  " % (b, len(sel)) + "  ".join(c[:26].ljust(26) for c in cells) + "   ours beats average in %d/%d" % (wins, len(sel)))
    gap = {b: report["buckets"][b]["ours"]["psnr"] - report["buckets"][b]["average of f0 and f2"]["psnr"] for b in report["buckets"]}
    print("\nours minus plain average (dB):", ", ".join("%s %+.2f" % (b, g) for b, g in gap.items()))
    worst = sorted(rows, key=lambda r: r[4]["ours"][0] - r[4]["average of f0 and f2"][0])[:a.worst]
    print("\nweakest triplets (ours vs the plain average):")
    for r in worst:
        print("  %-32s %-6s motion %5.1f px   ours %.2f dB   average %.2f dB" % (r[0], r[1]["bucket"], r[1]["motion_px_p90"], r[4]["ours"][0], r[4]["average of f0 and f2"][0]))
    print("\nmean time per triplet on this CPU: %.1f s" % np.mean([r[5] for r in rows]))
    print("These are numbers for THIS footage on the CPU build of the kernels. They say nothing about delay or about GPU speed.")
    report["weakest"] = [r[0] for r in worst]
    if a.json:
        json.dump(report, open(a.json, "w"), indent=1)
        print("wrote", a.json)
    if a.sheet:
        sheet(worst, a.sheet)
        print("wrote", a.sheet)


if __name__ == "__main__":
    main()
