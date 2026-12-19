"""
Utility functions supporting TAMS workflows.

Includes general geometry (including antimeridian), pandas, plotting, and
logging helpers. Unlike the :ref:`core routines <core>`, the functions here
are accessed through :mod:`tams.util` rather than the top-level :mod:`tams`
namespace.
"""

from __future__ import annotations

import logging
import os
import sys
import warnings
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from typing import Any

    import geopandas
    import pandas
    import shapely
    from cartopy.mpl.geoaxes import GeoAxes
    from matplotlib.axes import Axes
    from matplotlib.colors import Colormap


def reunite_antimeridian(
    geom: shapely.Polygon | shapely.MultiPolygon,
) -> shapely.Polygon | shapely.MultiPolygon:
    """Reunite a geometry split across the antimeridian into continuous
    longitude coordinates (shifting Western-hemisphere parts by +360°)
    when doing so narrows its longitude span.

    Parts touching ±180° are dissolved back together along the antimeridian
    seam via :func:`shapely.union_all`. Non-crossing geometries are
    returned unchanged.

    See Also
    --------
    split_antimeridian
        The inverse operation, splitting continuous geometries back into ``[-180, 180]``.

    Notes
    -----
    .. versionadded:: 0.2.0
    """
    from shapely import MultiPolygon, Polygon, affinity, union_all

    if not isinstance(geom, MultiPolygon) or geom.is_empty:
        return geom

    minx, _, maxx, _ = geom.bounds
    if (maxx - minx) <= 180.0:
        return geom

    shifted_parts = [
        affinity.translate(p, xoff=360.0) if p.bounds[2] <= 0.0 else p for p in geom.geoms
    ]
    shifted = MultiPolygon(shifted_parts)
    s_minx, _, s_maxx, _ = shifted.bounds
    if (s_maxx - s_minx) < (maxx - minx):
        merged = union_all(shifted_parts)
        assert isinstance(merged, (Polygon, MultiPolygon))
        return merged

    return geom


def _wrap_x_bounds(
    geom: shapely.Polygon | shapely.MultiPolygon,
    *,
    x_max: float,
    y_max: float,
) -> shapely.Polygon | shapely.MultiPolygon:
    """Clip a polygon/multipolygon extending beyond ``[-x_max, x_max]`` into three
    horizontal bands, wrap overflow bands by ``±2 * x_max``, and merge parts cleanly.
    """
    from shapely import MultiPolygon, Polygon, affinity, box, union_all

    if geom.is_empty:
        return geom

    minx, _, maxx, _ = geom.bounds
    if minx >= -x_max and maxx <= x_max:
        return geom

    def _extract_polys(g) -> list[Polygon]:
        if g.is_empty:
            return []
        if isinstance(g, Polygon):
            return [g]
        if isinstance(g, MultiPolygon):
            return [p for p in g.geoms if not p.is_empty]
        return [p for p in getattr(g, "geoms", ()) if isinstance(p, Polygon) and not p.is_empty]

    parts: list[Polygon] = []
    if minx < -x_max:
        for p in _extract_polys(geom.intersection(box(-3.0 * x_max, -y_max, -x_max, y_max))):
            parts.append(affinity.translate(p, xoff=2.0 * x_max))
    for p in _extract_polys(geom.intersection(box(-x_max, -y_max, x_max, y_max))):
        parts.append(p)
    if maxx > x_max:
        for p in _extract_polys(geom.intersection(box(x_max, -y_max, 3.0 * x_max, y_max))):
            parts.append(affinity.translate(p, xoff=-2.0 * x_max))

    if not parts:
        return geom
    if len(parts) == 1:
        return parts[0]
    merged = union_all(parts)
    assert isinstance(merged, (Polygon, MultiPolygon))
    return merged


def split_antimeridian(
    geom: shapely.Polygon | shapely.MultiPolygon,
) -> shapely.Polygon | shapely.MultiPolygon:
    """Split a polygon or multipolygon extending beyond ``[-180, 180]`` longitude
    at the antimeridian (``±180°``) and wrap overflow parts back into ``[-180, 180]``.

    Geometries already within ``[-180, 180]`` are returned unchanged.

    See Also
    --------
    reunite_antimeridian
        The inverse operation, reuniting split antimeridian geometries.

    Notes
    -----
    .. versionadded:: 0.2.0
    """
    return _wrap_x_bounds(geom, x_max=180.0, y_max=91.0)


def centroid(
    g: geopandas.GeoDataFrame | geopandas.GeoSeries,
    *,
    crs: str | None = "EPSG:32663",
) -> geopandas.GeoSeries:
    """Compute antimeridian-aware centroids of geometries in `g`.

    Geometries split across the antimeridian are temporarily reunited via
    :func:`reunite_antimeridian` before computing centroids, with resulting
    longitudes wrapped back into ``[-180, 180)``.

    Parameters
    ----------
    g
        GeoDataFrame or GeoSeries of geometries.
    crs
        Projected CRS to compute centroids in before transforming back to `g.crs`.
        Default is ``'EPSG:32663'`` (WGS 84 / World Equidistant Cylindrical).
        Pass ``None`` or ``'none'`` to compute centroids directly in `g.crs`
        without reprojecting (suppressing GeoPandas' geographic-CRS warning).

    Returns
    -------
    :
        GeoSeries of :class:`~shapely.Point` centroids with the same index and CRS as `g`.

    Notes
    -----
    .. versionadded:: 0.2.0
    """
    import geopandas as gpd
    from shapely import Point, affinity

    s = g.geometry if isinstance(g, gpd.GeoDataFrame) else g
    if s.empty:
        return gpd.GeoSeries([], index=s.index, crs=s.crs)

    skip_crs = crs is None or (isinstance(crs, str) and crs.lower() == "none")

    if s.crs is not None and not s.crs.is_geographic:
        return s.centroid if skip_crs else s.to_crs(crs).centroid.to_crs(s.crs)

    reunited_list = [reunite_antimeridian(geom) if geom is not None else None for geom in s]
    is_reunited = [r is not orig for r, orig in zip(reunited_list, s)]

    if skip_crs:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                category=UserWarning,
                message=r"Geometry is in a geographic CRS\. Results from 'centroid' are likely incorrect\.",
            )
            cen = gpd.GeoSeries(reunited_list, index=s.index, crs=s.crs).centroid
    else:
        crs0 = s.crs
        if not any(is_reunited):
            return s.to_crs(crs).centroid.to_crs(crs0)

        # Shift reunited geometries by -180° so ±180° sits at 0° before projecting,
        # avoiding PROJ longitude wrapping at ±180°.
        work = [
            affinity.translate(r, xoff=-180.0) if flag else r
            for r, flag in zip(reunited_list, is_reunited)
        ]
        cen = gpd.GeoSeries(work, index=s.index, crs=crs0).to_crs(crs).centroid.to_crs(crs0)

    if any(is_reunited):
        xoff = 180.0 if not skip_crs else 0.0
        cen = gpd.GeoSeries(
            [
                (
                    Point(((pt.x + xoff + 180.0) % 360.0) - 180.0, pt.y)
                    if (flag and pt is not None and not pt.is_empty)
                    else pt
                )
                for pt, flag in zip(cen, is_reunited)
            ],
            index=s.index,
            crs=s.crs,
        )

    return cen


def sort_ew(cs: geopandas.GeoDataFrame) -> geopandas.GeoDataFrame:
    """Sort the frame east to west descending, using the centroid lon value."""
    # TODO: optional reset_index ?
    return cs.assign(x=centroid(cs, crs=None).x).sort_values("x", ascending=False).drop(columns="x")


def cmap_section(
    cmap: str | Colormap,
    start: float = 0.0,
    stop: float = 1.0,
    num: int = 256,
) -> Colormap:
    """Sample a portion of a colormap to make a new one.

    Parameters
    ----------
    cmap : str or Colormap
        Input colormap name or object.
    start, stop
        Normalized bounds in ``[0, 1]`` with ``start < stop``.
    num
        Number of color samples in the new colormap.

    Returns
    -------
    Colormap
        New :class:`~matplotlib.colors.ListedColormap` sampled from `cmap`.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    if not 0 <= start < stop <= 1:
        raise ValueError(
            "invalid start/stop values. "
            "Must be in [0, 1] and start < stop "
            f"(got {start=}, {stop=})."
        )

    cmap_ = plt.get_cmap(cmap)

    base_name = getattr(cmap_, "name", "cmap")

    return ListedColormap(
        cmap_(np.linspace(start, stop, num)),
        name=f"{base_name}_{start}_{stop}",
    )


def plot_tracked(
    cs: geopandas.GeoDataFrame,
    *,
    alpha: float = 0.25,
    background: str = "countries",
    label: str = "id",
    add_colorbar: bool = False,
    cmap: str | Colormap | None = None,
    cbar_kwargs: dict | None = None,
    ax: Axes | GeoAxes | None = None,
    size: float = 4,
    aspect: float | None = None,
) -> None:
    """Plot CEs at a range of times (colors) with CE group ID (MCS ID) identified.

    Parameters
    ----------
    cs
        Tracked CEs (with MCS ID column).
    alpha
        Alpha applied when plotting the CEs.
    background : {"map", "countries", "none"}
        "map" uses Mercator projection Cartopy's stock image.
        "countries" uses Mercator projection and adds Cartopy coastlines and country borders.
        "none" plots without projection or background.
        This setting is only relevant if `ax` is not provided.
    label : {"id", "none"}
        "id": label each CE with its MCS ID.
        "none": don't label CEs.
    add_colorbar
        Add colorbar with time info.
        Only allowed if there is more than one unique time.
    cmap : str or Colormap, optional
        Colormap, used to indicate the time of each CE
        relative to the min and max time in the frame.
        The default is the 0.2--0.85 section of ``'GnBu'`` (using :func:`cmap_section`),
        such that the earliest CEs are light green.
        Note that the upper bound will be used if there is only one unique time.
    cbar_kwargs
        Keyword arguments to pass to ``plt.colorbar``.
    ax : Axes or GeoAxes, optional
        Axes to plot on. If not provided, a new figure is created.
        The figure size used is ``(size * aspect, size)``.
    size
        Height of the figure (in inches) if `ax` is not provided.
    aspect
        Figure width : height.
        If not provided, it is estimated using the ``total_bounds`` of `cs`.

    Notes
    -----
    .. versionchanged:: 0.2.0
       Access via the top-level :mod:`tams` namespace (:func:`tams.plot_tracked`) is deprecated;
       use :func:`tams.util.plot_tracked` instead.
    """

    import matplotlib.pyplot as plt
    import pandas as pd
    from matplotlib import patheffects

    valid_backgrounds = {"map", "countries", "none"}
    if background not in valid_backgrounds:
        raise ValueError(f"`background` must be one of {valid_backgrounds}")

    valid_labels = {"id", "none"}
    if label not in valid_labels:
        raise ValueError(f"`label` must be one of {valid_labels}")

    if aspect is None:
        # TODO: maybe better to use `.envelope`
        x0, y0, x1, y1 = cs.total_bounds
        aspect = (x1 - x0) / (y1 - y0)
        # ^ estimate for controlling figure size like in xarray
        # https://xarray.pydata.org/en/stable/user-guide/plotting.html#controlling-the-figure-size

    blob_kwargs = dict(alpha=alpha, lw=1.5)
    text_kwargs = dict(
        fontsize=14,
        zorder=10,
        path_effects=[patheffects.withStroke(linewidth=2, foreground="0.2")],
    )
    if ax is None:
        if background in {"map", "countries"}:
            try:
                import cartopy.crs as ccrs
            except ImportError as e:
                raise RuntimeError("cartopy required") from e

            proj = ccrs.Mercator()
            fig = plt.figure(figsize=(size * aspect, size))
            ax = fig.add_subplot(projection=proj)
            if TYPE_CHECKING:
                assert isinstance(ax, GeoAxes)
            ax.set_extent([x0, x1, y0, y1])
            ax.gridlines(draw_labels=True)

            if background == "map":
                # TODO: a more high-res image
                ax.stock_img()
            else:  # countries
                import cartopy.feature as cfeature

                ax.add_feature(cfeature.BORDERS, linewidth=0.7, edgecolor="0.3")
                ax.coastlines()

        else:  # none
            _, ax = plt.subplots()

            ax.set(xlabel="lon [°E]", ylabel="lat [°N]")

    try:
        import cartopy.crs as ccrs
        from cartopy.mpl.geoaxes import GeoAxes
    except ImportError:
        pass
    else:
        if isinstance(ax, GeoAxes):
            tran = ccrs.PlateCarree()

            blob_kwargs.update(transform=tran)
            text_kwargs.update(transform=tran)

    t = pd.Series(sorted(cs.time.unique()))
    tmin, tmax = t.iloc[0], t.iloc[-1]
    dt = t.diff().min()
    if tmin == tmax and add_colorbar:
        raise ValueError("adding colorbar when there is only one unique time is not supported")

    if cmap is None:
        cmap = cmap_section("GnBu", 0.2, 0.85)

    cmap_obj = plt.get_cmap(cmap)

    def get_color(t_):
        if tmin == tmax:
            return cmap_obj(1.0)
        else:
            x = (t_ - tmin) / (tmax - tmin)
            return cmap_obj(x)

    # Plot blobs at each time
    for t_, g in cs.groupby("time"):
        color = get_color(t_)
        blob_kwargs.update(facecolor=color, edgecolor=color)
        text_kwargs.update(color=color)

        g.plot(ax=ax, **blob_kwargs)

        # Label blobs with assigned ID
        if label == "id":
            cen = centroid(g, crs=None)
            for id_, x, y in zip(g.mcs_id, cen.x, cen.y):
                ax.text(x, y, id_, **text_kwargs)  # type: ignore[arg-type]

    if add_colorbar:
        import matplotlib as mpl

        cbar_kwargs_default = {
            "orientation": "horizontal",
            "label": f"hours since {cs.time.min():%Y-%m-%d %H:%M}",
            "shrink": 0.7,
            "aspect": 40,
        }
        if cbar_kwargs is None:
            cbar_kwargs = {}
        cbar_kwargs = {**cbar_kwargs_default, **cbar_kwargs}

        cmap = mpl.colors.ListedColormap([get_color(t_) for t_ in t])
        hours = ((t - tmin).dt.total_seconds() / 3600).values
        hours = np.append(hours, hours[-1] + dt.total_seconds() / 3600)
        m = mpl.cm.ScalarMappable(cmap=cmap, norm=mpl.colors.BoundaryNorm(hours, cmap.N))
        plt.colorbar(m, ax=ax, **cbar_kwargs)


def _plot_tracked_deprecated(*args, **kwargs):
    """Plot CEs at a range of times (colors) with CE group ID (MCS ID) identified.

    .. deprecated:: 0.2.0
       Use :func:`tams.util.plot_tracked` instead.
    """
    warnings.warn(
        "`tams.plot_tracked` is deprecated and will be removed from the top-level "
        "`tams` namespace in a future version. Use `tams.util.plot_tracked` instead.",
        FutureWarning,
        stacklevel=2,
    )
    return plot_tracked(*args, **kwargs)


def the_unique(s: pandas.Series | pandas.Index, *, dropna: bool = False) -> Any:
    """Return the single unique value in `s`, or raise :class:`ValueError`.

    Parameters
    ----------
    s
        Series or Index expected to contain exactly one unique value.
    dropna
        If ``True``, drop null values before checking uniqueness.
        Default is ``False`` (matching :meth:`pandas.Series.unique`).

    Returns
    -------
    :data:`~typing.Any`
        The single unique value in `s`.

    Raises
    ------
    ValueError
        If `s` has zero unique values (empty, or all null when ``dropna=True``)
        or more than one unique value.

    Notes
    -----
    .. versionchanged:: 0.2.0
       Promoted from private ``_the_unique`` and added the ``dropna`` parameter.
    """
    if dropna:
        s = s.dropna()
    u = s.unique()
    n = len(u)
    if n == 1:
        return u[0]
    if n == 0:
        detail = "empty after dropping nulls" if dropna else "empty"
        raise ValueError(f"expected 1 unique value, got 0 ({detail})")
    preview = f"{u[:3].tolist()!r}..." if n > 3 else repr(u.tolist())
    raise ValueError(f"expected 1 unique value, got {n}: {preview}")


def get_logger() -> logging.Logger:
    """Get the ``'tams'`` logger."""
    logger = logging.getLogger("tams")

    return logger


def set_logger_level(level: int | str) -> None:
    """Set the logging level for the ``'tams'`` logger.

    Parameters
    ----------
    level
        Logging level, e.g., ``0`` (unset), ``logging.DEBUG``, ``'INFO'``, ``logging.WARNING``.
    """
    logger = get_logger()
    logger.setLevel(level)


def set_logger_handler(
    *,
    stderr: bool = False,
    stdout: bool = False,
    file: str | Path | None = None,
) -> None:
    """Set logging handler(s) for the ``'tams'`` logger.
    By default, resets to no handlers.

    Parameters
    ----------
    stderr
        Log to standard error.
    stdout
        Log to standard output.
    file : str or Path, optional
        Log to this file path.

    Examples
    --------
    To stderr:

    >>> set_logger_handler(stderr=True)

    To file:

    >>> set_logger_handler(file="tams.log")

    Reset to nothing:

    >>> set_logger_handler()
    """
    logger = get_logger()

    if stderr and stdout:
        raise ValueError("only one of `stderr` and `stdout` can be True")

    for h in logger.handlers:
        logger.removeHandler(h)

    fmt_file = "%(levelname)s:%(asctime)s - %(message)s"
    fmt_console = f"%(name)s:{fmt_file}"

    handler: logging.Handler
    if stderr:
        handler = logging.StreamHandler(sys.stderr)
        formatter = logging.Formatter(fmt_console)
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    elif stdout:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(fmt_console)
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    if file is not None:
        handler = logging.FileHandler(file)
        formatter = logging.Formatter(fmt_file)
        handler.setFormatter(formatter)
        logger.addHandler(handler)


def get_worker_logger() -> logging.Logger:
    """Get logger for a worker process, adapting to the joblib backend.

    Special cases:

    * serial execution: the ``'tams'`` logger will be returned, unmodified

      - :func:`get_logger`

    * Dask: the ``'distributed.worker'`` logger will be returned, unmodified

      - ``client.get_worker_logs()``

    * Ray: the ``'ray'`` logger will be returned, unmodified

      - https://docs.ray.io/en/latest/ray-observability/user-guides/configure-logging.html

    Otherwise (joblib loky, multiprocessing, threading backends),
    the ``'tams.worker'`` logger will be returned,
    configured to indicate process and/or thread ID in the log messages,
    and handler/level consistent with the TAMS options.

    Configure Dask or Ray logging beforehand.
    This can be as simple as::

        logging.getLogger('distributed.worker').setLevel(logging.DEBUG)

    or::

        logging.getLogger('ray').setLevel(logging.DEBUG)
    """
    from multiprocessing import current_process
    from threading import current_thread

    # For Dask or Ray, just return their logger,
    # rely on their native logging.
    try:
        from dask.distributed import get_client

        _ = get_client()
        return logging.getLogger("distributed.worker")
    except (ImportError, ValueError):
        pass
    try:
        import ray

        if ray.is_initialized():
            return logging.getLogger("ray")
    except (ImportError, ValueError):
        pass

    # Standard joblib backends or serial execution
    fmt_file = "%(levelname)s:%(asctime)s - %(message)s"
    this_process = current_process()
    this_thread = current_thread()
    if this_process.name != "MainProcess":
        # Joblib process-based (loky or multiprocessing)
        fmt_file = "%(processName)s:" + fmt_file
    elif this_thread.name != "MainThread":
        # Threading
        fmt_file = "%(threadName)s:" + fmt_file
    else:
        # Serial
        return get_logger()

    # For joblib, use worker logger
    logger = logging.getLogger("tams.worker")
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
    logger.propagate = False

    # Set handler
    handler_setting = os.getenv("TAMS_WORKER_LOGGER_HANDLER", "").strip()
    if handler_setting != "":
        h: logging.Handler
        if handler_setting == "stderr":
            h = logging.StreamHandler(sys.stderr)
            fmt = f"%(name)s:{fmt_file}"
        elif handler_setting == "stdout":
            h = logging.StreamHandler(sys.stdout)
            fmt = f"%(name)s:{fmt_file}"
        else:
            h = logging.FileHandler(handler_setting)
            fmt = fmt_file
        h.setFormatter(logging.Formatter(fmt))
        logger.addHandler(h)

    # Set log level
    level_setting: int | str = os.getenv("TAMS_WORKER_LOGGER_LEVEL", "").strip()
    try:
        level_setting = int(level_setting)
    except ValueError:
        pass
    if level_setting == "":
        logger.setLevel(logging.NOTSET)
    else:
        logger.setLevel(level_setting)

    # Log worker info
    this_pid = os.getpid()
    main_pid = os.getppid()
    logger.debug(f"{this_pid=}, {main_pid=}, {this_process.name=}, {this_thread.name=}")

    return logger
