"""Writes the sewn-patch test specs (family dev, test-only, not committed) into the given directory."""
import sys, pathlib

TPL = """schema: bimanual_task/v1
authoring: 2
name: {name}
family: dev
split: train
interaction: bimanual_wring
physics: bimanual_d7
episode_length_s: 120.0
semantic:
  instruction: "Sewn rigid box on a cloth patch (test)."
  interaction: bimanual_wring
  mover_object: towel
  target_object: towel
  encoding: {{verb: bimanual_wring}}
objects:
  - name: towel
    role: mover
    deformable:
      mesh:
        grid: {{res: {res}, edge_m: {edge}}}
      colour: [0.16, 0.36, 0.66]
      params:
        solver: warp_xpbd
        grasp: friction
        warp_stretch_stiffness: 3000.0
        warp_bend_stiffness: 6.0e-6
        warp_n_cloth_sub: {n_sub}
        warp_n_iters: {n_iters}
        warp_damping_per_s: 3.0
        warp_z_table: 0.0008
        warp_mu_table: 0.65
        warp_self_collision: true
        warp_sc_stack_stable: true
        warp_self_hash_interval: 1
        warp_h_self: 0.0016
        warp_r_broad: 0.015
        warp_rest_min_dist: 0.006
        warp_use_cuda_graph: true
        center_x: 0.30
        center_y: 0.0
{sewn}    n_points: 64
  - name: sewn_box
    role: other
    n_points: 16
    mass: 0.005
    primitive: {{shape: box, size: [0.014, 0.014, 0.006], color: [0.9, 0.6, 0.1]}}
init:
  towel: {{x: 0.30, y: 0.0, z: 0.0008, yaw_rad: 0.0}}
  sewn_box: {{x: 0.30, y: 0.0, z: 0.0020, yaw_rad: 0.0}}
{plugins}terms:
  never:
    lifted_above: {{object: sewn_box, min_z_m: 5.0}}
success:
  all: [never]
"""
SEWN = """        sewn:
          - {{body: sewn_box, patch: {{square: {{center: [0.0, 0.0], half: 0.0105}}}}, stiffness: {k}, force_cap_n: {cap}, cap_vertex_factor: {cvf}{extra}}}
"""
PLUG = "plugins:\n  - sewn_rigid: {}\n"

def write(d, name, *, extra='', sewn=True, k=3000.0, cap=15.0, cvf=3.0, n_iters=2, n_sub=8, res=45, edge=0.22):
    txt = TPL.format(name=name, res=res, edge=edge, n_sub=n_sub, n_iters=n_iters,
                     sewn=SEWN.format(k=k, cap=cap, cvf=cvf, extra=extra) if sewn else "", plugins=PLUG if sewn else "")
    (d / f"{name}.yaml").write_text(txt)

d = pathlib.Path(sys.argv[1]); d.mkdir(parents=True, exist_ok=False)
write(d, "sewn_base")
write(d, "sewn_none", sewn=False)
write(d, "sewn_cap3", cap=3.0)
write(d, "sewn_it4", n_iters=4)
write(d, "sewn_k1000", k=1000.0)
write(d, "sewn_noimp", extra=", implicit_body: false")
write(d, "sewn_d2", extra=", damping_s: 0.002")
write(d, "sewn_d5", extra=", damping_s: 0.005")
write(d, "sewn_d2noimp", extra=", damping_s: 0.002, implicit_body: false")
