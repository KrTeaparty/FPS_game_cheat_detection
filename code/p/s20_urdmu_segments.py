"""S20: UR-DMU number of training segments — ours (16) vs the official setting.

Official UR-DMU (henrryzh1/UR-DMU @ 40cfdf5, ucf_main.py / xd_main.py) trains with num_segments = 200 and
options.py default 32; everything else equals ours (lr 1e-4 x 3000, batch 64, Adam wd 5e-5, memory 60/60, top-k t//16+1).
Our clips have a median of 26 stride-8 windows, so 200 segments repeat windows. Same split / seeds / selection as s5
(ft1_s8, pd, seed 2025), then the same re-scoring as s10. Results appear in s6/s9 under heads UR_DMU_seg32 / UR_DMU_seg200.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import s5_heads as s5  # noqa: E402
from model import WSAD  # noqa: E402
from train import AD_Loss  # noqa: E402
import s10_rescore  # noqa: E402
from v3_common import vtag  # noqa: E402

for nseg in (32, 200):
    s5.HEADS[f"UR_DMU_seg{nseg}"] = (nseg, lambda: WSAD(1024, "Train", 60, 60, 16), lambda: AD_Loss(16), "max")

if __name__ == "__main__":
    root = os.path.join(s5.V3_DIR, "models", "heads")
    for nseg in (32, 200):
        s5.run(vtag("ft1_s8"), "pd", f"UR_DMU_seg{nseg}", 2025, root)
        s10_rescore.rescore(f"{vtag('ft1_s8')}__pd__UR_DMU_seg{nseg}__seed2025")
