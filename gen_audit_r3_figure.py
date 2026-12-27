"""Generate audit comparison figure for DG-EULER-VORTEX-PAIR-2D R3 re-audit.

All rerun numbers are parsed programmatically from the cluster job log
(/root/tp-agent/cluster/jobs/cj16383.log) and the prior mission's
results.json - zero hand-copying.
"""
import json
import re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# --- parse independent rerun from cluster job log (output_tail JSON) ---
log = open("/root/tp-agent/cluster/jobs/cj16383.log").read()
d = json.loads(log)
tail = d["output_tail"]
# the tail contains the printed JSON block (measured/rel_error/pass/verdict/wall)
start = tail.index("{")
rerun_block = json.loads(tail[start:tail.rindex("}") + 1])
meas = rerun_block["measured"]
rerun = {
    "total_circulation": meas["total_circulation"],
    "separation": meas["separation"],
    "pos_vorticity_integral": meas["pos_vorticity_integral"],
    "neg_vorticity_integral": meas["neg_vorticity_integral"],
    "centroid_separation": meas["centroid_separation"],
    "omega_max": meas["omega_max"],
    "omega_min": meas["omega_min"],
}
rerun_wall = rerun_block["wall_seconds"]
rerun_verdict = rerun_block["verdict"]

# --- prior mission results (from repo, read-only) ---
prior_res = json.loads(open("benchmarks/DG-EULER-VORTEX-PAIR-2D/results.json").read())
pm = prior_res["measured"]
prior = {
    "total_circulation": pm["total_circulation"],
    "separation": pm["separation"],
    "pos_vorticity_integral": pm["pos_vorticity_integral"],
    "neg_vorticity_integral": pm["neg_vorticity_integral"],
    "centroid_separation": pm["centroid_separation"],
    "omega_max": pm["omega_max"],
    "omega_min": pm["omega_min"],
}
prior_wall = prior_res["wall_seconds"]

ref = {"total_circulation": 0.0, "separation": 0.5}
Gamma = 0.05
rel_tol = 0.01

err_circ_rerun = abs(rerun["total_circulation"] - ref["total_circulation"]) / Gamma
err_sep_rerun = abs(rerun["separation"] - ref["separation"]) / abs(ref["separation"])
err_circ_prior = abs(prior["total_circulation"] - ref["total_circulation"]) / Gamma
err_sep_prior = abs(prior["separation"] - ref["separation"]) / abs(ref["separation"])

fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))

ax = axes[0]
ax.bar(["ref", "rerun\ncj16383", "prior\nm35626"],
       [ref["separation"], rerun["separation"], prior["separation"]],
       color=["#888", "#2a7de1", "#e17d2a"], width=0.6)
ax.axhline(ref["separation"], color="k", ls="--", lw=0.8, alpha=0.5)
ax.set_title("Vortex-center separation @ t=1.0\n(ref 0.5; rerun rel err %.1e)" % err_sep_rerun, fontsize=9)
ax.set_ylabel("separation (dimensionless)")
ax.set_ylim(0.4, 0.6)
for i, v in enumerate([ref["separation"], rerun["separation"], prior["separation"]]):
    ax.text(i, v + 0.004, f"{v:.4f}", ha="center", fontsize=8)

ax = axes[1]
labels = ["rerun circ\nerr/Gamma", "prior circ\nerr/Gamma", "rerun sep\nrel err", "prior sep\nrel err"]
vals = [err_circ_rerun, err_circ_prior, max(err_sep_rerun, 1e-20), max(err_sep_prior, 1e-20)]
colors = ["#2a7de1", "#e17d2a", "#2a7de1", "#e17d2a"]
ax.bar(labels, vals, color=colors, width=0.6)
ax.axhline(rel_tol, color="r", ls="--", lw=1.2, label=f"tolerance {rel_tol}")
ax.set_yscale("log")
ax.set_ylim(1e-20, 0.1)
ax.set_title("Rel. error vs tolerance (circ. normalised by Gamma=0.05)", fontsize=9)
ax.set_ylabel("rel. error (log)")
ax.legend(fontsize=8)
for i, v in enumerate(vals):
    ax.text(i, v * 1.5, f"{v:.1e}", ha="center", fontsize=7)

plt.tight_layout()
out = "benchmarks/DG-EULER-VORTEX-PAIR-2D/figures/audit_r3_ref_vs_got.png"
plt.savefig(out, dpi=110)
print("saved", out)

summary = {
    "rerun": {"job_id": "cj16383", "wall_seconds": rerun_wall, "verdict": rerun_verdict, "got": rerun},
    "prior": {"mission_id": 35626, "wall_seconds": prior_wall, "got": prior},
    "ref": ref,
    "rel_error_rerun": {"total_circulation": err_circ_rerun, "separation": err_sep_rerun},
    "rel_error_prior": {"total_circulation": err_circ_prior, "separation": err_sep_prior},
    "tolerance": rel_tol,
    "pass": {"total_circulation": err_circ_rerun <= rel_tol, "separation": err_sep_rerun <= rel_tol},
}
with open("/tmp/audit_r3_summary.json", "w") as f:
    json.dump(summary, f, indent=2)
print(json.dumps(summary, indent=2))
