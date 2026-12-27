"""Extensions for ESVT-GAN: robustness to incomplete MRI, nested outputs, uncertainty-aware margins,
atlas proximity, mesh validation/export, adaptive inference and statistics.

See README.md for how each module maps to the manuscript.
"""
from . import adaptive, atlas, degradation, losses, mesh, metrics, nested, stats, uncertainty  # noqa: F401

__version__ = "0.1.0"
