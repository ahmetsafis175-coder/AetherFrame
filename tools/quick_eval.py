import sys, time, numpy as np
from aetherframe.synth import Scene, TEST_TEXTURES, TRAIN_TEXTURES
from aetherframe.interp import FrameGenerator
from aetherframe.metrics import psnr
def run(gen_kwargs, speeds=(3,8,14), textures=TRAIN_TEXTURES, seeds=(21,22), n=10):
    out={}
    for sp in speeds:
        v=[]
        for sd in seeds:
            fr = Scene(sd, speed=sp, textures=textures, n_frames=n+2).render(n+2)
            g = FrameGenerator(**gen_kwargs)
            for i in range(0,n,2):
                v.append(psnr(g.interpolate(fr[i],fr[i+2],0.5), fr[i+1]))
        out[sp]=round(float(np.mean(v)),2)
    return out
if __name__=="__main__":
    print(run(dict(flow="aether", flow_scale=0.5)))
