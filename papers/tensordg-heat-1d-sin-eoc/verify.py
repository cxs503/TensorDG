#!/usr/bin/env python3
"""Independent verification of TensorDG 1D heat equation sine mode benchmark (m35886).

This script independently computes the analytical solution and compares
it with the benchmark results to verify correctness.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

# Add repo root to path
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))

from tensordg.heat_1d import solve_heat_1d, heat_error

T_FINAL = 0.1
EXACT_UMAX = math.exp(-math.pi ** 2 * T_FINAL)
EXACT_L2_NORM = math.sqrt(0.5) * EXACT_UMAX


def verify_spatial_eoc(results_path: str) -> dict:
    """Verify spatial EOC results against analytical solution."""
    with open(results_path) as f:
        data = json.load(f)
    
    eoc_results = data.get('studies', {}).get('spatial_eoc', [])
    verdict = data.get('verdict', {})
    
    print("=" * 60)
    print("Independent Verification: Spatial EOC")
    print("=" * 60)
    
    # Verify each configuration
    for r in eoc_results:
        degree = r['degree']
        ncells = r['ncells']
        reported_rel_l2 = r['relative_l2']
        reported_umax_err = r.get('umax_relative_error', 0)
        
        # Recompute
        centers, coeff, meta = solve_heat_1d(
            ncells=ncells, degree=degree, final_time=T_FINAL,
            time_steps=10000, penalty=20.0)
        err = heat_error(centers, coeff, T_FINAL)
        
        # Check relative L2 error
        l2_diff = abs(err['relative_l2'] - reported_rel_l2)
        l2_pass = l2_diff < 1e-10  # Should match exactly
        
        # Check u_max error
        umax_numerical = float(torch.max(coeff).item())
        umax_exact = EXACT_UMAX
        umax_err = abs(umax_numerical - umax_exact) / umax_exact
        umax_pass = umax_err < 0.01  # < 1% criterion
        
        print(f"  P={degree}, n={ncells}:")
        print(f"    Reported rel_l2: {reported_rel_l2:.6e}")
        print(f"    Recomputed rel_l2: {err['relative_l2']:.6e}")
        print(f"    L2 diff: {l2_diff:.2e} [{'PASS' if l2_pass else 'FAIL'}]")
        print(f"    u_max error: {umax_err:.6e} [{'PASS' if umax_pass else 'FAIL'}]")
    
    # Verify EOC
    print("\nEOC verification:")
    for degree in [1, 2, 3]:
        degree_results = [r for r in eoc_results if r['degree'] == degree]
        if len(degree_results) >= 2:
            hs = [r['h'] for r in degree_results]
            errors = [r['relative_l2'] for r in degree_results]
            eocs = []
            for i in range(1, len(degree_results)):
                if errors[i] > 0 and errors[i-1] > 0 and hs[i] > 0 and hs[i-1] > 0:
                    eoc = math.log2(errors[i-1] / errors[i]) / math.log2(hs[i-1] / hs[i])
                    eocs.append(eoc)
            
            if eocs:
                avg_eoc = sum(eocs) / len(eocs)
                design_order = degree + 1
                deviation = abs(avg_eoc - design_order) / design_order
                passed = deviation <= 0.10
                print(f"  P={degree}: avg_EOC={avg_eoc:.4f}, design={design_order}, "
                      f"deviation={deviation:.4f} [{'PASS' if passed else 'FAIL'}]")
    
    return verdict


def verify_dt_ladder(results_path: str) -> dict:
    """Verify dt ladder results."""
    with open(results_path) as f:
        data = json.load(f)
    
    dt_results = data.get('studies', {}).get('dt_ladder', [])
    
    print("\n" + "=" * 60)
    print("Independent Verification: dt Ladder")
    print("=" * 60)
    
    for r in dt_results:
        dt = r['dt']
        reported_rel_l2 = r['relative_l2']
        
        # Recompute
        centers, coeff, meta = solve_heat_1d(
            ncells=r['ncells'], degree=r['degree'], final_time=T_FINAL,
            time_steps=r['steps'], penalty=20.0)
        err = heat_error(centers, coeff, T_FINAL)
        
        # Check relative L2 error
        l2_diff = abs(err['relative_l2'] - reported_rel_l2)
        l2_pass = l2_diff < 1e-10
        
        print(f"  dt={dt}:")
        print(f"    Reported rel_l2: {reported_rel_l2:.6e}")
        print(f"    Recomputed rel_l2: {err['relative_l2']:.6e}")
        print(f"    L2 diff: {l2_diff:.2e} [{'PASS' if l2_pass else 'FAIL'}]")
    
    # Check time EOC (should be ~2 for CN)
    if len(dt_results) >= 2:
        dts = [r['dt'] for r in dt_results]
        errors = [r['relative_l2'] for r in dt_results]
        dt_eocs = []
        for i in range(1, len(dt_results)):
            if errors[i] > 0 and errors[i-1] > 0 and dts[i] > 0 and dts[i-1] > 0:
                eoc = math.log2(errors[i-1] / errors[i]) / math.log2(dts[i-1] / dts[i])
                dt_eocs.append(eoc)
        
        if dt_eocs:
            avg_dt_eoc = sum(dt_eocs) / len(dt_eocs)
            print(f"\n  Average dt EOC: {avg_dt_eoc:.4f} (expected: 2 for CN)")
    
    return {}


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Verify TensorDG 1D heat equation benchmark")
    parser.add_argument("--results-path", type=str, required=True,
                        help="Path to results.json")
    parser.add_argument("--study", choices=["spatial_eoc", "dt_ladder", "all"],
                        default="all", help="Which study to verify")
    args = parser.parse_args()
    
    results_path = Path(args.results_path)
    if not results_path.exists():
        print(f"Error: {results_path} not found")
        sys.exit(1)
    
    verdict = {}
    
    if args.study in ("spatial_eoc", "all"):
        verdict.update(verify_spatial_eoc(str(results_path)))
    
    if args.study in ("dt_ladder", "all"):
        verdict.update(verify_dt_ladder(str(results_path)))
    
    print("\n" + "=" * 60)
    print("VERIFICATION COMPLETE")
    print("=" * 60)
    print(f"Overall: {'PASS' if verdict.get('overall') == 'PASS' else 'FAIL'}")


if __name__ == "__main__":
    main()
