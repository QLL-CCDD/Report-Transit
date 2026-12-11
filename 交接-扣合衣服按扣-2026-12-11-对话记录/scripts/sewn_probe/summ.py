import json,sys,glob,os
R=sys.argv[1]
for tag in sys.argv[2:]:
    p=os.path.join(R,tag,"result.json")
    if not os.path.exists(p): print(tag,"MISSING"); continue
    r=json.load(open(p)); print("==",tag,"N=",r["num_envs"],"sim_dt=%.5f"%r["sim_dt"],"iters",r["n_iters"])
    if "t1" in r:
        t=r["t1"]; print(" T1 finite",t["finite"],"box_vs_patch_mm max",round(t.get("box_vs_patch_drift_mm_max_over_t",{}).get("max",-1),4),"box_abs_mm max",round(t["box_abs_drift_mm_max_over_t"]["max"],4),"anchor_off_max_mm",round(t.get("anchor_offset_max_mm",-1),4),"react_max_N",t.get("reaction_max_N"),"zbox_min_mm",round(t["box_z_above_table_min_mm"],3),"cloth_zmin_mm",round(t["cloth_min_z_mm"],3))
    if "pull" in r:
        p_=r["pull"]; print(" PULL finite",p_["finite"],"react_norm_max",round(p_["reaction_norm_max_N"],3),"cloth_absmax_m",round(p_["cloth_abs_pos_max_m"],3),"box_speed_max",round(p_["box_speed_max_m_s"],2))
        for l in p_["levels"]:
            print("  F=%.1f off_x=%.3f offmax=%.2f box_dx=%.1f patch_dx=%.1f react_x=%.3f relerr=mean%.3f/max%.3f tau=%.4f speed_end=%.0f"%(l["F_N"],-l["anchor_offset_x_mm"]["mean"],l["anchor_offset_max_mm"]["mean"],l["box_dx_mm"]["mean"],l["patch_dx_mm"]["mean"],-l["reaction_x_N"]["mean"],l["rel_err_reaction_vs_F"]["mean"],l["rel_err_reaction_vs_F"]["max"],l["torque_neglected_Nm"]["mean"],l["box_speed_end_mm_s"]["mean"]))
        for l in p_["push_down"]:
            print("  down F=%.1f react_z=%.3f react_norm_max=%.3f box_dz=%.3f lateral=%.3f"%(l["F_N"],l["reaction_z_N"]["mean"],l["reaction_norm_max_N"],l["box_dz_mm"]["mean"],l["box_lateral_mm"]["mean"]))
    if "t6" in r: print(" T6",r["t6"])
