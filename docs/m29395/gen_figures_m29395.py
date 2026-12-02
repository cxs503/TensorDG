"""Generate the two report figures for m29395 from committed artifacts only.

Every number is read from ``validation/repro_shu_osher/artifacts/certified/``
and ``validation/repro_shu_osher/artifacts/raw/`` -- nothing is transcribed.

Outputs (git-tracked, under docs/m29395/):
    docs/m29395/fig_m29395_certified_reference.png
    docs/m29395/fig_m29395_convergence_ladder.png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CERT = ROOT / "validation/repro_shu_osher/artifacts/certified"
RAW = ROOT / "validation/repro_shu_osher/artifacts/raw"
OUT = ROOT / "docs/m29395"


def load(name: str) -> tuple[np.ndarray, np.ndarray]:
    with np.load(RAW / name, allow_pickle=True) as d:
        return np.asarray(d["x"], float), np.asarray(d["rho"], float)


def main() -> None:
    study = json.loads((CERT / "certified_reference.json").read_text())
    with np.load(CERT / "certified_reference.npz") as d:
        x_ref = np.asarray(d["x"], float)
        rho_cert = np.asarray(d["rho_certified"], float)
        rho_raw = np.asarray(d["rho_raw_finest"], float)

    # ---------------- figure 1: certified reference vs DG legs ----------------
    fig, ax = plt.subplots(figsize=(9.0, 5.2), dpi=150)
    for n, c in ((800, "#bbbbbb"), (1600, "#888888"), (3200, "#555555")):
        x, rho = load(f"fv_cfl0p3_n{n}.npz")
        ax.plot(x, rho, color=c, lw=0.8, alpha=0.8,
                label=f"FV-WENO5/HLLC N={n}")
    ax.plot(x_ref, rho_raw, color="#1f77b4", lw=1.0, ls="--",
            label="FV N=6400 (raw finest)")
    ax.plot(x_ref, rho_cert, color="black", lw=1.8,
            label=f"certified (Richardson, p={study['observed_order_used']:.4f})")
    for name, style in (("dg_cfl0p4_limweno_n200_p1.npz", (":", "#d62728")),
                        ("dg_cfl0p4_limweno_n800_p2.npz", ("-", "#2ca02c"))):
        x, rho = load(name)
        ax.plot(x, rho, ls=style[0], color=style[1], lw=1.2,
                label=name.replace("dg_cfl0p4_limweno_", "DG ").replace(".npz", ""))
    ax.set_xlabel("x")
    ax.set_ylabel(r"$\rho$")
    ax.set_title("Shu-Osher t=1.8: certified reference (4-level FV ladder + Richardson) vs DG legs")
    ax.legend(fontsize=7.5, loc="upper right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "fig_m29395_certified_reference.png")
    plt.close(fig)

    # ---------------- figure 2: convergence + gated ladder ----------------
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.6), dpi=150)
    levels = study["levels"]
    diffs = [d["rel_l1_percent"] for d in study["differences"]]
    xs = [levels[i] for i in range(len(diffs))]
    a1.semilogy(xs, diffs, "o-", color="#1f77b4", lw=1.4,
                label="rel L1 difference (coarsest-grid metric)")
    a1.semilogy([levels[-2], levels[-1]], [diffs[-1] / 2.0, diffs[-1] / 4.0],
                "k--", lw=0.9, alpha=0.6,
                label=f"p={study['observed_order_used']:.3f} trend")
    a1.set_xlabel("cells N")
    a1.set_ylabel("rel L1 difference (%)")
    a1.set_title("FV ladder self-convergence (GCI band "
                 f"{study['gci_finest_percent']:.4f} %)")
    a1.legend(fontsize=7.5)
    a1.grid(alpha=0.3, which="both")

    legs = [l for l in study["dg_legs"] if "missing" not in l]
    ladder = [l for l in legs if l["cfl"] == 0.4]
    labels = [f"P{l['degree']}\nN={l['ncells']}" for l in ladder]
    vals = [l["rel_l1_percent"] for l in ladder]
    colors = ["#2ca02c" if v < 3.0 else "#ff7f0e" if v < 5.0 else "#d62728" for v in vals]
    a2.bar(range(len(vals)), vals, color=colors)
    a2.axhline(5.0, color="black", ls="--", lw=1.0, label="case gate 5 %")
    a2.axhline(15.0, color="red", ls=":", lw=1.0, label="owner line 15 %")
    a2.set_xticks(range(len(vals)))
    a2.set_xticklabels(labels, fontsize=7)
    a2.set_ylabel("rel L1 vs certified reference (%)")
    a2.set_title("DG ladder (CFL=0.4), worst "
                 f"{max(vals):.4f} %")
    a2.legend(fontsize=7.5)
    a2.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(OUT / "fig_m29395_convergence_ladder.png")
    plt.close(fig)
    print("figures written to", OUT)


if __name__ == "__main__":
    main()
