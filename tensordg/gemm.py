"""Shared differentiable dense axis contractions for DG tensor-product operators."""
import os
import torch


def apply_axis(values: torch.Tensor, operator: torch.Tensor, axis: int, *, backend: str | None = None) -> torch.Tensor:
    """Apply operator[out, in] along one axis, preserving all other axes.

    Uses one matrix multiplication over flattened independent fibers.
    Supports noncontiguous inputs and gradients through both operands.
    """
    if values.ndim == 0 or not -values.ndim <= axis < values.ndim:
        raise ValueError("invalid contraction axis")
    if operator.ndim != 2 or operator.shape[1] != values.shape[axis]:
        raise ValueError("operator must have shape (out, axis_size)")
    moved = values.movedim(axis, -1)
    backend = backend if backend is not None else os.environ.get("TENSORDG_GEMM_BACKEND", "matmul")
    if backend == "matmul":
        result = torch.matmul(moved, operator.transpose(0, 1))
    elif backend == "flatten":
        fibers = moved.reshape(-1, operator.shape[1])
        result = (fibers @ operator.T).reshape(*moved.shape[:-1], operator.shape[0])
    elif backend == "einsum":
        result = torch.einsum("...i,ki->...k", moved, operator)
    else:
        raise ValueError(f"unknown DG GEMM backend: {backend}")
    return result.movedim(-1, axis)


def tensor_product(values, operators, axes, *, backend=None):
    """Apply separable operators without constructing a Kronecker matrix."""
    operators, axes = tuple(operators), tuple(axes)
    if len(operators) != len(axes):
        raise ValueError("operators and axes must have equal lengths")
    for operator, axis in zip(operators, axes):
        values = apply_axis(values, operator, axis, backend=backend)
    return values
