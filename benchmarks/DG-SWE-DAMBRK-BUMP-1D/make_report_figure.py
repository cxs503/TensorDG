#!/usr/bin/env python3
"""Compact report figure for DG-SWE-DAMBRK-BUMP-1D (mission 31190).

Reads the case artifacts (results.json / convergence.json / sensitivity.json)
and produces one small PNG with the four panels needed by the report:

  1. bed topography + initial/final depth of the dam break,
  2. free surface of the dam break (the excursion is physics, not error),
  3. lake at rest over the same bed (the well-balanced property),
  4. resolution study: the conserved-mass error (this round) against the
     round-1 trapezoid metric.

The figure is kept small on purpose: the report endpoint rejects payloads
above ~250 KB, so the PNG is written with a reduced dpi and optimised.

Usage:
    PYTHONPATH=. python benchmarks/DG-SWE-DAMBRK-BUMP-1D/make_report_figure.py \
        --out benchmarks/DG-SWE-DAMBRK-BUMP-1D/fig_report.png
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os

import sys

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("dambreak_bump_run",
                                               os.path.join(_HERE, "run.py"))
_run = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_run)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(_HERE, "fig_report.png"))
    ap.add_argument("--dpi", type=int, default=100)
    args = ap.parse_args()

    with open(os.path.join(_HERE, "results.json")) as f:
        res = json.load(f)
    conv_path = os.path.join(_HERE, "convergence.json")
    conv = json.load(open(conv_path)) if os.path.exists(conv_path) else {}
    sens_path = os.path.join(_HERE, "sensitivity.json")
    sens = json.load(open(sens_path)) if os.path.exists(sens_path) else {}

    n = res["ncells"]
    npz_path = os.path.join(_HERE, "fields.npz")
    if os.path.exists(npz_path) and "--rerun" not in sys.argv:
        # use the cached fields of the case run (no re-computation needed)
        f = np.load(npz_path)
        x, h, eta, h0, zb = f["x"], f["h"], f["eta"], f["h0"], f["zb"]
        xl, lake_eta = f["lake_x"], f["lake_eta"]
        lake_eta0, lake_drift = float(f["lake_eta0"]), float(f["lake_drift"])
    else:
        db = _run.run_dam_break(n, res["degree"], res["final_time"], res["cfl"],
                                res["flux_kind"], res["limiter"], _run.DOMAIN)
        lake = _run.run_lake_at_rest(n, res["degree"], res["final_time"], res["cfl"],
                                     res["flux_kind"], res["limiter"], _run.DOMAIN,
                                     use_limiter=False)
        x = db["x"].cpu().numpy()
        zb = _run.bump_bed(db["x"]).cpu().numpy()
        h = db["h"].cpu().numpy()
        h0 = _run.initial_h(db["x"]).cpu().numpy()
        eta = (db["eta"]).cpu().numpy()
        xl = lake["x"].cpu().numpy()
        lake_eta = (lake["eta"]).cpu().numpy()
        lake_eta0, lake_drift = lake["eta0"], lake["drift"]

    fig, ax = plt.subplots(2, 2, figsize=(11, 6.2))

    a = ax[0, 0]
    a.plot(x, h0, "b--", lw=1.2, label=r"$h(x,0)$")
    a.plot(x, h, "r-", lw=1.6, label=r"$h(x,T)$")
    a.plot(x, zb, "k-", lw=1.0, label=r"$z_b$")
    a.fill_between(x, zb, h + zb, alpha=0.2, color="blue")
    a.axvline(_run.DIAPHRAGM, color="r", ls=":", lw=1)
    a.set_title("dam break over the bump: depth")
    a.set_xlabel("x [m]"); a.set_ylabel("h [m]"); a.legend(fontsize=7)

    a = ax[0, 1]
    a.plot(x, h0 + zb, "b--", lw=1.2, label=r"$\eta(x,0)$")
    a.plot(x, eta, "r-", lw=1.6, label=r"$\eta(x,T)$")
    a.plot(x, zb, "k-", lw=1.0, label=r"$z_b$")
    a.axvline(_run.DIAPHRAGM, color="r", ls=":", lw=1)
    a.set_title(r"free surface (excursion = physics, not error)")
    a.set_xlabel("x [m]"); a.set_ylabel(r"$\eta$ [m]"); a.legend(fontsize=7)

    a = ax[1, 0]
    a.plot(xl, lake_eta, "r-", lw=1.6, label=r"$\eta$ computed")
    a.axhline(lake_eta0, color="b", ls="--", lw=1.2, label=r"$\eta_0$ still water")
    a.plot(xl, _run.bump_bed(torch.as_tensor(xl)).cpu().numpy(), "k-", lw=1.0,
            label=r"$z_b$")
    a.set_title(f"lake at rest, same bed: drift = {lake_drift:.2e} m")
    a.set_xlabel("x [m]"); a.set_ylabel(r"$\eta$ [m]"); a.legend(fontsize=7)

    a = ax[1, 1]
    rows = conv.get("rows", [])
    if rows:
        a.semilogy([r["ncells"] for r in rows],
                   [max(r["mass_err_rel"], 1e-18) for r in rows], "o-",
                   label="mass error, this round (conserved modal mean)")
        a.semilogy([r["ncells"] for r in rows],
                   [max(r["mass_trapezoid_err_rel"], 1e-18) for r in rows], "s--",
                   label="round-1 metric (trapezoid over cell centres)")
    a.axhline(1e-2, color="k", ls="--", lw=1, label="tolerance 1 %")
    a.set_xlabel("ncells"); a.set_ylabel("rel. mass error")
    a.set_title("resolution study"); a.legend(fontsize=7)

    fig.suptitle(f"DG-SWE-DAMBRK-BUMP-1D  N={n}, P{res['degree']}, "
                 f"cfl={res['cfl']}, {res['flux_kind']}, {res['limiter']}",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(args.out, dpi=args.dpi, pil_kwargs={"optimize": True})
    plt.close(fig)
    size = os.path.getsize(args.out)
    print(f"written {args.out} ({size} bytes)")
    if sens.get("rows"):
        print("sensitivity rows:", json.dumps(
            [{"v": r["variant"], "err": r["mass_err_rel"]} for r in sens["rows"]],
            indent=1))


if __name__ == "__main__":
    main()
