import json, sys
from pathlib import Path
runs = sys.argv[1].split(","); seeds = [int(x) for x in sys.argv[2].split(",")]
keys = ["success", "mouth_cinched", "lifted_over_bin", "bag_in_zone", "trash_contained", "both_open"]
for r in runs:
    ms = [json.loads(p.read_text()) for s in seeds if (p := Path(r) / "ep_shards" / f"meta_s{s:04d}.json").exists()]
    rates = {k: sum(m[k] for m in ms) / max(1, len(ms)) for k in keys}
    print(f"{r:40s} n={len(ms):3d} " + " ".join(f"{k[:6]}={v*100:5.1f}%" for k, v in rates.items()))
    if "-v" in sys.argv:
        for m in ms:
            print(f"   s={m['seed']:3d} ok={int(m['success'])} zone={int(m['bag_in_zone'])} d={m['dist_tgt_m']:.3f} z={m['bag_z_min']:.3f} v={m['bag_speed']:.3f} trash={int(m['trash_contained'])} open={int(m['both_open'])} ret={m['retract_min_m']:.3f}")
