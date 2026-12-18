"""
TAMS - Tracking Algorithm for Mesoscale Convective Systems
"""

__version__ = "0.1.8"

from . import data, util
from .core import (
    Ellipse,
    calc_ellipse_eccen,
    classify,
    contour,
    data_in_contours,
    eccentricity,
    fit_ellipse,
    identify,
    overlap,
    project,
    run,
    track,
)
from .options import get_options, set_options
from .util import _plot_tracked_deprecated as plot_tracked
from .util import get_logger

__all__ = (
    "Ellipse",
    "calc_ellipse_eccen",
    "classify",
    "contour",
    "data",
    "data_in_contours",
    "eccentricity",
    "fit_ellipse",
    "get_logger",
    "get_options",
    "identify",
    "overlap",
    "plot_tracked",
    "project",
    "run",
    "set_options",
    "track",
    "util",
)
