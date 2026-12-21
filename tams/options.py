from __future__ import annotations

import logging
import os
from copy import deepcopy
from pathlib import Path
from typing import Any, Literal, TypedDict

_SPECIAL_GEO_METHODS = frozenset({"geodesic", "spherely"})


def _validate_geo_method(value: Any, *, allow_none: bool = False) -> Any:
    """Validate an ``area_method`` or ``distance_method`` option value."""
    if value is None:
        if allow_none:
            return None
        raise ValueError("geo method cannot be None")

    if isinstance(value, str):
        low = value.lower()
        if low in _SPECIAL_GEO_METHODS:
            return low

    from pyproj import CRS
    from pyproj.exceptions import CRSError

    try:
        CRS.from_user_input(value)
    except (CRSError, TypeError, ValueError) as e:
        allowed = "'geodesic', 'spherely', or a CRS recognized by pyproj/GeoPandas"
        if allow_none:
            allowed = "None, " + allowed
        raise ValueError(f"Invalid method {value!r}; expected {allowed}") from e

    return value


def _resolve_geo_method(method: Any, *, kind: Literal["area", "distance"] = "area") -> Any:
    """Resolve an explicit method override or fall back to ``OPTIONS``."""
    if method is not None:
        return _validate_geo_method(method)
    if kind == "distance":
        m = OPTIONS["distance_method"]
        return OPTIONS["area_method"] if m is None else m
    return OPTIONS["area_method"]


class Options(TypedDict):
    area_method: Any
    """Method or CRS used for area calculations (and default for :func:`tams.util.centroid`).
    Any CRS recognized by GeoPandas/:class:`~pyproj.crs.CRS` (default ``'EPSG:6933'``,
    WGS 84 / NSIDC EASE-Grid 2.0 Global, equal-area), ``'geodesic'`` (ellipsoidal
    geodesic via GeoPandas ``geodesic_calculation`` when available or :class:`pyproj.Geod`),
    or ``'spherely'`` (spherical via the optional `spherely` package).
    """

    distance_method: Any
    """Method or CRS used for distance calculations.
    ``'geodesic'`` (default; ellipsoidal geodesic via :class:`pyproj.Geod`),
    ``'spherely'``, any CRS recognized by GeoPandas/:class:`~pyproj.crs.CRS`,
    or ``None`` to inherit ``area_method``.
    """

    cache_location: str | Path | None
    """Path to the cache directory.
    ``None`` (default) -> ``pooch.os_cache('tams')``
    """

    logger_level: int | str | None
    """Logging level for the ``'tams'`` logger.
    ``None`` -> ``logging.NOTSET``.
    """

    logger_handler: str | Path | None
    """Logging handler for the ``'tams'`` logger.
    Special string values are ``'stderr'`` and ``'stdout'``;
    others are treated as file paths.
    ``None`` -> no handler (default).
    """


OPTIONS: Options = {
    "area_method": "EPSG:6933",
    "distance_method": "geodesic",
    "cache_location": None,
    "logger_level": logging.WARNING,
    "logger_handler": None,
}


class set_options:
    """Globally or temporarily (context manager) set options.

    Parameters
    ----------
    area_method : str, int, or pyproj.CRS, optional
        Method or CRS used for area calculations (and default for
        :func:`tams.util.centroid`).
        Default is ``'EPSG:6933'`` (WGS 84 / NSIDC EASE-Grid 2.0 Global,
        equal-area).
        Also accepts any CRS accepted by :meth:`pyproj.crs.CRS.from_user_input`
        (e.g., an EPSG string/int, PROJ/WKT string, or :class:`~pyproj.crs.CRS`),
        ``'geodesic'`` (ellipsoidal geodesic on the CRS ellipsoid), or
        ``'spherely'`` (spherical, requires optional `spherely` package).
    distance_method : str, int, pyproj.CRS, or None, optional
        Method or CRS used for distance calculations.
        Default is ``'geodesic'`` (ellipsoidal geodesic on the CRS ellipsoid).
        Also accepts ``'spherely'``, any CRS accepted by
        :meth:`pyproj.crs.CRS.from_user_input`, or ``None`` to inherit `area_method`.
    cache_location : str or Path, optional
        ``None`` (default) -> ``pooch.os_cache('tams')``.
    logger_level : int or str, optional
        ``None`` -> ``logging.NOTSET``.
    logger_handler : {'stderr', 'stdout'} or str or Path, optional
        ``None`` -> no handler (default).

    Examples
    --------
    >>> import tams
    >>> tams.set_options(area_method="geodesic")
    >>> with tams.set_options(cache_location="."):
    ...     ds = tams.data.open_example("msg-tb")
    >>> with tams.set_options(logger_level="DEBUG", logger_handler="stderr"):
    ...     ces = tams.identify(ds["tb"])
    """

    def __init__(self, **kwargs):
        validated = {}
        self.old = {}
        for k, v in kwargs.items():
            if k not in OPTIONS:
                raise ValueError(f"Unknown option: {k}")
            if k == "area_method":
                v = _validate_geo_method(v)
            elif k == "distance_method":
                v = _validate_geo_method(v, allow_none=True)
            validated[k] = v
            self.old[k] = OPTIONS[k]
        self._update(validated)

    def _update(self, dct):
        from .util import set_logger_handler, set_logger_level

        for k, v in dct.items():
            OPTIONS[k] = v
            if k == "logger_level":
                if v is None:
                    set_logger_level(logging.NOTSET)
                else:
                    set_logger_level(v)
                os.environ["TAMS_WORKER_LOGGER_LEVEL"] = str(v) if v is not None else ""
            elif k == "logger_handler":
                if v == "stderr":
                    set_logger_handler(stderr=True)
                elif v == "stdout":
                    set_logger_handler(stdout=True)
                else:
                    set_logger_handler(file=v)
                os.environ["TAMS_WORKER_LOGGER_HANDLER"] = str(v) if v is not None else ""
            OPTIONS[k] = v

    def __enter__(self):
        return

    def __exit__(self, *args):
        self._update(self.old)


def get_options():
    """Get current options (a copy, edits have no effect)."""
    return deepcopy(OPTIONS)
