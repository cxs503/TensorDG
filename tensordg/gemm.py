"""Shared differentiable dense axis contractions for DG tensor-product operators."""
import torch


def apply_axis(values: torch.Tensor, operator: torch.Tensor, axis: int) -> torch.Tensor:
    """Apply operator[out, in] along one axis, preserving all other axes.

    Uses one matrix multiplication over flattened independent fibers.
    Supports noncontiguous inputs and gradients through both operands.
    """
    if values.ndim == 0 or not -values.ndim <= axis < values.ndim:
        raise ValueError("invalid contraction axis")
    if operator.ndim != 2 or operator.shape[1] != values.shape[axis]:
        raise ValueError("operator must have shape (out, axis_size)")
    moved = values.movedim(axis, -1)
    # matmul broadcasts the shared operator over independent fibers.
    result = torch.matmul(moved, operator.transpose(0, 1))
    return result.movedim(-1, axis)


def tensor_product(values, operators, axes):
    """Apply separable operators without constructing a Kronecker matrix."""
    operators, axes = tuple(operators), tuple(axes)
    if len(operators) != len(axes):
        raise ValueError("operators and axes must have equal lengths")
    for operator, axis in zip(operators, axes):
        values = apply_axis(values, operator, axis)
    return values
