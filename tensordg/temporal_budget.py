"""Optional temporal sub-budget in the 2-D Euler controller.

Keep the same observation and total field requirements. Limit the temporal
field discrepancy separately for studies of much smaller time effects.
"""

import math
from .vortex_budget import uniform, compare, change


def constrained(flow, goal_tol, field_tol, time_tol, *, start=8, rounds=12, limits=(48, 128)):
    if not (
        0 < time_tol <= field_tol
        and 0 < goal_tol
        and math.isfinite(goal_tol + field_tol)
        and type(rounds) is int
        and rounds > 0
    ):
        raise ValueError("positive finite budgets and rounds required")
    plan = uniform(flow, start, 2, 2)
    if plan.steps > limits[1] or start > limits[0]:
        raise ValueError("initial cap")
    status = "ROUND_CAP"
    records = []
    for j in range(rounds):
        # Request a score whenever *either* field bound could be violated.
        mesh, u, r, scores = compare(flow, plan, goal_tol, time_tol, "joint")
        a, b, c = r["values"]
        t, h = r["field_parts"]
        r["total_gate"] = max(2 * (abs(a - b) + abs(b - c)) / goal_tol, 2 * (t + h) / field_tol)
        r["time_gate"] = 2 * t / time_tol
        r["gate"] = max(r["total_gate"], r["time_gate"])
        r["importance"] = [
            max(abs(a - b) / goal_tol, t / time_tol),
            max(abs(b - c) / goal_tol, h / field_tol),
        ]
        records.append(r)
        if r["gate"] <= 1:
            status = "ESTIMATED"
            break
        if j + 1 == rounds:
            break
        plan = change(plan, flow, r, scores, "joint", limits)
        if plan is None:
            status = "PLAN_CAP"
            break
    return mesh, u, dict(status=status, history=records)


def coverage(flow, goal_tol, field_tol, *, weighted=True, start=8, limits=(48, 128), rounds=8):
    """High-order h control with a budget-dependent marking fraction.

    This ablation keeps time/degree at their high orders. The full split test
    is unmodified. The estimated unmarked share is only a proposal heuristic.
    """
    from .goal_ader import mark, bisect
    from .vortex_budget import Plan, minimum

    if not (0 < goal_tol < math.inf and 0 < field_tol < math.inf and rounds > 0):
        raise ValueError("invalid budgets")
    plan = uniform(flow, start, 3, 4)
    if start > limits[0] or plan.steps > limits[1]:
        raise ValueError("initial cap")
    records = []
    status = "ROUND_CAP"
    for k in range(rounds):
        mesh, u, r, scores = compare(
            flow, plan, goal_tol, field_tol, "direct" if weighted else "modal"
        )
        records.append(r)
        if r["gate"] <= 1:
            status = "ESTIMATED"
            break
        if k + 1 == rounds:
            break
        fraction = 1 - (0.8 / r["gate"]) ** 2
        r["fraction"] = fraction
        xx = bisect(plan.x, mark(scores.sum(1).tolist(), fraction))
        yy = bisect(plan.y, mark(scores.sum(0).tolist(), fraction))
        steps = max(plan.steps, minimum(xx, yy, flow.time))
        if max(len(xx), len(yy)) - 1 > limits[0] or steps > limits[1]:
            status = "PLAN_CAP"
            break
        r["action"] = "h"
        plan = Plan(xx, yy, ((3,) * (len(yy) - 1),) * (len(xx) - 1), steps, 4)
    return mesh, u, dict(status=status, history=records)
