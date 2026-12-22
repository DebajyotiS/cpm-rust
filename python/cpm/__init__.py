"""Cellular Potts Model tissue simulator: Python configuration and analysis
layer over the Rust `cpm-core` engine.

`CPM` (`.model`) is the builder API for configuring and running a
simulation; `cells_for_density` (`.parameters`) is a helper for choosing a
cell count that targets a given confluence.
"""

from .model import CPM
from .morphogenesis import (
    DOMAIN_NAMES,
    PRESETS_2D,
    PRESETS_3D,
    T_CELL_3D,
    BooleanNetwork,
    Change,
    Field,
    Growth,
    Input,
    Merges,
    OdeNetwork,
    Output,
    Run,
    Snapshot,
    ThetaSpace,
    Tissue,
    grow,
    grow_many,
    start,
    summarise,
    summary_names,
)
from .parameters import cells_for_density
from .warnings import CPMInitializationWarning, CPMLowResolutionWarning

__all__ = [
    "CPM",
    "BooleanNetwork",
    "Change",
    "Field",
    "Input",
    "OdeNetwork",
    "Output",
    "Run",
    "start",
    "cells_for_density",
    "grow",
    "grow_many",
    "Growth",
    "Merges",
    "DOMAIN_NAMES",
    "Snapshot",
    "PRESETS_2D",
    "PRESETS_3D",
    "T_CELL_3D",
    "ThetaSpace",
    "Tissue",
    "summarise",
    "summary_names",
    "CPMInitializationWarning",
    "CPMLowResolutionWarning",
]
