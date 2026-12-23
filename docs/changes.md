# Release notes

## v0.2.0 (unreleased)

### Changes

- `tams.data.download_examples()` has been removed ({pull}`69`).
  Example data files now download automatically
  when you use {func}`tams.data.open_example` or {func}`tams.data.load_example`,
  and to the user cache directory instead of into the package.
  These functions provide a unified interface to access the example datasets,
  as opposed to the separate `load_example_*` functions previously available.
  This functionality requires [pooch](https://www.fatiando.org/pooch/), in addition to [gdown](https://github.com/wkentaro/gdown).
- `tams.load_mpas_precip()` has been removed ({pull}`70`).
  This function name was confusing because "precip" here
  was a reference to the
  [PRECIP field campaign](http://precip.org/) (summer 2022).
  It was specifically designed to load postprocessed outputs
  from near-real-time runs associated with that campaign.
- `tams.contours()` has been renamed to {func}`tams.contour`
  and now returns a {class}`~geopandas.GeoDataFrame` of contour lines
  (instead of a list of arrays of line segment coordinates; {pull}`74`).
- {func}`tams.identify` now returns a single of list of {class}`~geopandas.GeoDataFrame`s
  instead of also returning the identified cores ({pull}`84`).
  In these frames, the `core` column contains the cold cores within each CE
  (renamed from `cs219`), with area `area_core_km2` (renamed from `area219_km2`).
  "235" and "219" language was generally removed
  in favor of the more general "CE" and "core" terminology,
  since different thresholds can be used.
  Scalar geometries of the `core` column are now either
  {class}`~shapely.MultiPolygon`, {class}`~shapely.Polygon`, or `None` (no cores)
  instead of always being {class}`~shapely.MultiPolygon`.
- In {func}`tams.identify`, the `size_filter` Boolean parameter is deprecated
  (use `size_threshold=0` instead to disable size filtering; {pull}`84`).
- `tams.calc_ellipse_eccen()` has been renamed to {func}`tams.eccentricity` ({pull}`85`).
  The old function name can still be used, but it is deprecated and warns.
- The minimum GeoPandas version is now
  [1.0.0](https://geopandas.org/en/stable/docs/changelog.html#version-1-0-0-june-24-2024)
  ({pull}`87`).
- Accessing `plot_tracked` from the top-level {mod}`tams` namespace
  ({func}`tams.plot_tracked`) is deprecated and emits a `FutureWarning`;
  use {func}`tams.util.plot_tracked` instead ({pull}`106`).
- Utility functions in {mod}`tams.util` are now documented in the API reference
  ({pull}`106`).
- `tams.util._the_unique` has been promoted to public ({func}`tams.util.the_unique`)
  with a new `dropna` option ({pull}`106`).
- Default area calculations now use `'EPSG:6933'` (WGS 84 / NSIDC EASE-Grid 2.0 Global,
  equal-area) instead of `'EPSG:32663'`, default MCS travel distance calculations in
  {func}`tams.run` now use ellipsoidal geodesic distance via `pyproj.Geod`, and
  {func}`tams.util.centroid` now defaults to the configured `area_method`
  (falling back to `'EPSG:6933'` when `area_method='geodesic'`; {pull}`107`).
  To reproduce v0.1.x area and distance behavior, use
  `tams.set_options(area_method='EPSG:32663', distance_method='EPSG:32663')`.
- {func}`tams.project` now performs a latitude-dependent zonal shift on the input
  geometry's CRS ellipsoid for geographic CRSs (or planar _x_-translation for
  projected CRSs) rather than a constant-longitude `'EPSG:32663'` shift
  (independent of `area_method` / `distance_method`; {pull}`107`).
- The eccentricity calculation ({func}`tams.eccentricity`)
  now fits the ellipse in a local WGS 84 Azimuthal Equidistant projection (`method='aeqd'`)
  centered on the polygon rather than raw `(lon, lat)` degrees,
  avoiding latitude distortion (pass `method='none'` for v0.1 planar behavior; {pull}`107`).

### New features

- The existing example datasets were updated to improve compression,
  and additional datasets have been added,
  including the MOSA test cases and a sample IMERG dataset ({pull}`70`).
  A pre-identified CE dataset ({class}`~geopandas.GeoDataFrame`),
  stored as GeoParquet (requires `pyarrow` to load),
  has been added for use in tracking examples ({pull}`105`).
  See {ref}`example_datasets` for details.
- Contouring ({func}`tams.contour`) now drops non-closed contours by default
  and computes whether the contour encloses higher or lower values
  (to account for holes in CE polygons; {pull}`74`).
- Convex hulling can be disabled in {func}`tams.identify` ({pull}`74`).
- Logger level and handler can be controlled using {func}`tams.set_options`
  and should still work even when using `parallel=True`.
  The logs now include more information about the contouring,
  including reasons for exclusion ({pull}`74`, {pull}`98`).
- Create idealized datasets for testing using {mod}`tams.idealized` ({pull}`80`).
- {func}`tams.fit_ellipse` can be used to obtain the ellipse fit parameters
  used for the eccentricity calculation ({pull}`85`).
  It returns a named tuple ({class}`~tams.Ellipse`).
- Specify `cmap` in {func}`tams.util.plot_tracked` ({pull}`89`).
- Identify CEs crossing the antimeridian (±180° longitude) by passing
  `is_global=True` to {func}`tams.identify` ({pull}`106`).
  Crossing CEs are returned as split {class}`~shapely.MultiPolygon` geometries
  in `[-180, 180]` longitude[^split-lon] (requiring input longitudes in `[-180, 180)`),
  with a warning noting caveats for planar GeoPandas operations.
  Affected TAMS routines handle split CEs automatically.
- Antimeridian-aware geometry helpers {func}`tams.util.centroid`,
  {func}`tams.util.reunite_antimeridian`, and {func}`tams.util.split_antimeridian`
  have been added ({pull}`106`).
- Area and distance calculation methods can now be configured globally or temporarily
  via `area_method` and `distance_method` in {func}`tams.set_options` (accepting any
  CRS recognized by GeoPandas/`pyproj`, `'geodesic'`, or optional `'spherely'`),
  and accessed directly through {func}`tams.util.area` and {func}`tams.util.distance`
  ({pull}`107`).
- Create and split 2-D Shapely shapes (squares, rectangles, circles, ellipses,
  arcs, sectors, cones, and circle-cones) using {mod}`tams.shapes`, and project
  local-plane shapes to WGS 84 (with antimeridian splitting) using
  {func}`tams.util.local_crs` and {func}`tams.util.to_geographic` ({pull}`108`).
  See {doc}`/examples/shapes` for examples.

[^split-lon]:
    Unlike periodic input grids (`[-180, 180)`), split polygon vertices
    span closed `[-180, 180]` because the eastern cut edge lies on `+180°` and the
    western cut edge lies on `-180°`.
