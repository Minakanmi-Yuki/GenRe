"""Thin re-export wrapper for GtG 2.0 neighbor max-aggregation Triton kernels."""

from __future__ import annotations

from genre.kernels.gtg2 import (
    NeighborTable,
    maximum_neighbors,
    pairwise_sqdist_3d_cuda,
    prepare_neighbor_table,
    training_maximum_neighbors,
)

__all__ = [
    "NeighborTable",
    "maximum_neighbors",
    "pairwise_sqdist_3d_cuda",
    "prepare_neighbor_table",
    "training_maximum_neighbors",
]
