#!/usr/bin/env python3
"""Figures for the independent audit of DG-SOLID-ROT-COSBELL-100-P2 (m29603).

All numbers are read from run artifacts (no hand-copy):
  <runs>/n*_p*/results.json   -- audit reruns of the declared entry point
  validation/solid_body_rotation_2d/results.json -- stored ladder (pre-2026-11-25 solver)
  audit_checks.json            -- independent recomputation (own analytic ref + own quadrature)

Usage:
  python3 benchmarks/DG-SOLID-ROT-COSBELL-100-P2/audit_figures.py \
      --runs runs_audit --audit audit_checks.json --out docs/m29603/figures
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[2]
CENTER = (0.5, 0.5)
BELL_CENTER = (0.5, 0.75)
DISK_RADIUS = 0.45


def load_runs(runs: Path) -> dict:
    out = {}
    for p in sorted(runs.glob("n*_p*/results.json")) + sorted(runs.glob("n*p*/results.json")):
        d = json.loads(p.read_text())
        out[(d["ncells"], d["degree"])] = d
    return out


def panel_fields(runs: Path, out: Path) -> None:
    npz = sorted(runs.glob("n100p2/fields.npz")) + sorted(runs.glob("n100_p2/fields.npz"))
    if not npz:
        return
    z = np.load(npz[0])
    xq, yq, u0, u1, uex = z["xq"], z["yq"], z["u0"], z["u1"], z["uex"]
    nx, nq = xq.shape
    ny = yq.shape[0]
    X = xq[:, None, :, None] * np.ones((1, ny, 1, 1))
    Y = np.ones((nx, 1, 1, 1)) * yq[None, :, None, :]
    err = u1 - uex
    fig, ax = plt.subplots(1, 4, figsize=(13.0, 3.1), dpi=80)
    kw = dict(origin="lower", extent=(0, 1, 0, 1), cmap="viridis")
    im0 = ax[0].imshow(u0.reshape(nx * nq, ny * nq), **kw)
    ax[0].set_title("u0 (initial cosine bell)")
    ax[1].imshow(u1.reshape(nx * nq, ny * nq), **kw)
    ax[1].set_title("u(T=1) numerical")
    v = float(np.abs(err).max())
    im2 = ax[2].imshow(err.reshape(nx * nq, ny * nq), origin="lower", extent=(0, 1, 0, 1),
                       cmap="RdBu_r", vmin=-v, vmax=v)
    ax[2].set_title("u(T=1) - u_exact(T=1)")
    im3 = ax[3].imshow(np.abs(err).reshape(nx * nq, ny * nq), origin="lower",
                       extent=(0, 1, 0, 1), cmap="magma")
    ax[3].set_title("|error| (max %.2e)" % v)
    for a in ax:
        th = np.linspace(0, 2 * math.pi, 200)
        a.plot(CENTER[0] + DISK_RADIUS * np.cos(th), CENTER[1] + DISK_RADIUS * np.sin(th),
               "w--", lw=0.9)
        a.set_xlim(0, 1); a.set_ylim(0, 1); a.set_xticks([0, .5, 1]); a.set_yticks([0, .5, 1])
    fig.colorbar(im0, ax=ax[0], fraction=0.046); fig.colorbar(im2, ax=ax[2], fraction=0.046)
    fig.colorbar(im3, ax=ax[3], fraction=0.046)
    fig.suptitle("DG-SOLID-ROT-COSBELL-100-P2 audit rerun: fields at T=1 (dashed = gated disk r=0.45)",
                 fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "audit_fig1_fields.png")
    plt.close(fig)


def panel_conv(runs: dict, out: Path) -> None:
    stored = json.loads((REPO / "validation/solid_body_rotation_2d/results.json").read_text())
    fig, ax = plt.subplots(1, 2, figsize=(9.0, 3.4), dpi=80)
    for deg, col in ((1, "tab:orange"), (2, "tab:blue")):
        st = [(r["ncells"], r["metrics"]["relative_l1_disk"]) for r in stored["runs"]
              if r["degree"] == deg]
        au = sorted([(n, d["metrics"]["relative_l1_disk"]) for (n, dd), d in runs.items()
                     if dd == deg])
        if st:
            ax[0].plot(*zip(*st), "o--", color=col, alpha=.55, label=f"stored ladder P{deg} (pre-11-25 solver)")
        if au:
            ax[0].plot(*zip(*au), "s-", color=col, label=f"audit rerun P{deg} (current solver)")
    ax[0].axhline(0.05, color="k", ls=":", lw=1, label="gate 5%")
    n = np.array([16., 100.])
    for p, st in ((2, 1.8), (3, 2.55)):
        ax[0].plot(n, 0.8 * (n / 100.) ** (-p) * (7.28e-4 / (0.8 * (100 / 100.) ** (-p))),
                   color="grey", ls="-.", lw=.8)
    ax[0].set_xscale("log"); ax[0].set_yscale("log")
    ax[0].set_xlabel("ncells"); ax[0].set_ylabel("disk-relative L1 error")
    ax[0].legend(fontsize=6); ax[0].grid(alpha=.3)
    ax[0].set_title("convergence of the gated metric")

    # right panel: global vs disk (seam pollution) for the declared config
    key = (100, 2)
    if key in runs:
        m = runs[key]["metrics"]
        bars = ["rel L1 disk", "rel L1 global", "rel L2 disk", "projection L1 (t=0)"]
        vals = [m["relative_l1_disk"], m["relative_l1_global"], m["relative_l2_disk"],
                m["projection_relative_l1_disk"]]
        ax[1].bar(range(4), vals, color=["tab:blue", "tab:red", "tab:green", "tab:gray"])
        for i, v in enumerate(vals):
            ax[1].text(i, v, f"{v:.2e}", ha="center", va="bottom", fontsize=7)
        ax[1].set_yscale("log"); ax[1].set_xticks(range(4))
        ax[1].set_xticklabels(bars, rotation=20, ha="right", fontsize=7)
        ax[1].set_title("declared config 100x100 P2: metric spread")
        ax[1].grid(alpha=.3, axis="y")
    fig.tight_layout()
    fig.savefig(out / "audit_fig2_convergence.png")
    plt.close(fig)


def panel_crosscheck(audit: dict, out: Path) -> None:
    im = audit.get("independent_metrics")
    if not im:
        return
    pairs = [("rel L1 disk", "relative_l1_disk_independent"),
             ("rel L1 global", "relative_l1_global_independent"),
             ("peak retention", "peak_retention_independent"),
             ("mass drift", "mass_drift_rel_independent")]
    fig, ax = plt.subplots(figsize=(5.0, 3.0), dpi=80)
    vals = [im[k] for _, k in pairs]
    ax.bar(range(len(vals)), [abs(v) for v in vals], color="tab:blue")
    ax.set_yscale("log")
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels([n for n, _ in pairs], rotation=20, ha="right", fontsize=7)
    for i, v in enumerate(vals):
        ax.text(i, abs(v), f"{abs(v):.2e}", ha="center", va="bottom", fontsize=7)
    ax.set_title("independent recomputation (audit m29603)")
    ax.grid(alpha=.3, axis="y")
    fig.tight_layout()
    fig.savefig(out / "audit_fig3_crosscheck.png")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs_audit")
    ap.add_argument("--audit", default="audit_checks.json")
    ap.add_argument("--out", default="docs/m29603/figures")
    args = ap.parse_args()
    runs_dir = Path(args.runs)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = load_runs(runs_dir)
    panel_fields(runs_dir, out)
    panel_conv(runs, out)
    if Path(args.audit).exists():
        panel_crosscheck(json.loads(Path(args.audit).read_text()), out)
    for p in sorted(out.glob("*.png")):
        print(p, p.stat().st_size, "bytes")


if __name__ == "__main__":
    main()