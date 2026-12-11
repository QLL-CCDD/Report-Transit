"""Kinematic reach census (no sim): left-arm grasp + present chain of the #1016 expert on an x-y grid (8 yaws per cell)."""
import json, math, sys, time
sys.path.insert(0, "/root/autodl-tmp/qll/issue1016")
exec(open("/root/autodl-tmp/qll/issue1016/reach_expert.py").read().split("if __name__")[0])
import numpy as np
xs = np.arange(0.14, 0.601, 0.04)
ys = np.arange(-0.32, 0.321, 0.04)
yaws = np.linspace(-math.pi, math.pi, 8, endpoint=False)
out = []
t0 = time.time()
for x in xs:
    for y in ys:
        ok = 0
        for yaw in yaws:
            try:
                ok += bool(ex._grasp_plan(H(float(x), float(y), float(yaw)), want=1)[1])
            except Exception as e:
                pass
        out.append({"x": round(float(x), 3), "y": round(float(y), 3), "ok": ok, "n": len(yaws)})
    print(f"x={x:.2f} done {time.time()-t0:.0f}s", flush=True)
json.dump(out, open(sys.argv[1], "w"))
