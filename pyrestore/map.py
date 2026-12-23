"""Spatial statistics and the interactive map.

Global Moran's I says whether an indicator is spatially clustered; it is always reported with its
permutation p-value. Local Moran's I (LISA) marks clusters of low or high values after a
false-discovery-rate correction; these are places to look at, not findings.
"""
from __future__ import annotations

import warnings
from typing import Any

_LISA_LABELS = {1: "High-High", 2: "Low-High", 3: "Low-Low", 4: "High-Low"}


def local_moran(
    gdf: Any,
    value_col: str,
    k: int = 8,
    seed: int = 42,
    p_threshold: float = 0.05,
    p_adjust: str = "fdr_bh",
) -> tuple[Any, float, float]:
    """Compute Local Moran's I for ``value_col``.

    Adds columns: ``local_I``, ``lisa_q`` (1=HH,2=LH,3=LL,4=HL), ``lisa_p``, ``lisa_label``, the
    ``candidate_low_cluster`` flag (significant Low-Low) and the ``candidate_high_cluster`` flag
    (significant High-High). Both flags use the same adjusted p-value and threshold. Returns
    ``(gdf, global_moran_I, global_moran_p)`` — the global p-value is a permutation-based pseudo
    p-value (999 permutations, esda).
    """
    import numpy as np
    from esda.moran import Moran, Moran_Local
    from libpysal.weights import KNN

    gdf = gdf.copy()
    if value_col not in gdf.columns:
        raise KeyError(f"value column {value_col!r} not found")
    if not 0.0 < p_threshold < 1.0:
        raise ValueError("p_threshold must be between 0 and 1")
    if p_adjust not in {"none", "fdr_bh"}:
        raise ValueError("p_adjust must be 'none' or 'fdr_bh'")
    if k < 1 or len(gdf) <= k:
        raise ValueError(f"local Moran requires at least k+1 rows (n={len(gdf)}, k={k})")
    if gdf.crs is None:
        raise ValueError("local Moran requires a declared CRS")
    y = np.asarray(gdf[value_col], dtype=float)
    if not np.isfinite(y).all():
        raise ValueError(f"value column {value_col!r} contains non-finite values")
    if np.unique(y).size < 2 or float(np.var(y)) <= np.finfo(float).eps:
        raise ValueError(f"value column {value_col!r} has zero variance; Moran statistics are undefined")
    if gdf.geometry.isna().any() or gdf.geometry.is_empty.any():
        raise ValueError("local Moran requires non-empty geometry for every row")

    weights_gdf = gdf
    if gdf.crs.is_geographic:
        projected_crs = gdf.estimate_utm_crs()
        if projected_crs is None:
            raise ValueError("could not estimate a projected CRS for spatial weights")
        weights_gdf = gdf.to_crs(projected_crs)
    unique_locations = len(
        set(zip(weights_gdf.geometry.x, weights_gdf.geometry.y, strict=True))
    )
    if unique_locations <= k:
        raise ValueError(
            f"local Moran needs more than k={k} unique locations; found {unique_locations}"
        )

    w = KNN.from_dataframe(weights_gdf, k=k)
    w.transform = "r"

    # esda's permutation pseudo-p is combined with the quadrant below; only significant Low-Low
    # observations become candidates. Avoid version-specific ``alternative`` parameters so the
    # locked environment and supported esda releases share the same call contract.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="The alternative hypothesis for conditional randomization is changing.*",
            category=DeprecationWarning,
        )
        ml = Moran_Local(y, w, permutations=999, seed=seed)
    # Supported esda versions expose the historical directed pseudo-p but do not all accept an
    # ``alternative`` constructor argument. Doubling gives a conservative two-sided pseudo-p and
    # keeps behavior stable across those versions.
    raw_local_p = np.minimum(1.0, 2.0 * ml.p_sim)
    adjusted_p = _adjust_pvalues(raw_local_p, method=p_adjust)
    sig = adjusted_p < p_threshold
    gdf["local_I"] = ml.Is
    gdf["lisa_q"] = ml.q
    gdf["lisa_p"] = raw_local_p
    gdf["lisa_p_adj"] = adjusted_p
    gdf["lisa_label"] = [
        (_LISA_LABELS[q] if s else "Not significant")
        for q, s in zip(ml.q, sig, strict=True)
    ]
    gdf["candidate_low_cluster"] = (ml.q == 3) & sig
    gdf["candidate_high_cluster"] = (ml.q == 1) & sig

    # ``Moran`` uses NumPy's global random state for permutations.
    random_state = np.random.get_state()
    try:
        np.random.seed(seed)
        global_moran = Moran(y, w, permutations=999)
    finally:
        np.random.set_state(random_state)
    return gdf, float(global_moran.I), float(global_moran.p_sim)


def _adjust_pvalues(values: Any, method: str) -> Any:
    """Return raw or Benjamini-Hochberg adjusted local permutation p-values."""
    import numpy as np

    p = np.asarray(values, dtype=float)
    if method == "none":
        return p
    order = np.argsort(p)
    ranked = p[order]
    adjusted_ranked = ranked * len(p) / np.arange(1, len(p) + 1)
    adjusted_ranked = np.minimum.accumulate(adjusted_ranked[::-1])[::-1]
    adjusted = np.empty_like(adjusted_ranked)
    adjusted[order] = np.clip(adjusted_ranked, 0.0, 1.0)
    return adjusted


def _popup_html(row: Any, value_col: str, label: str = "", rows: list[tuple[str, str]] | None = None) -> str:
    """Pop-up text for one observation: identity, score, further ``(label, column)`` rows, local spatial result."""
    import html

    lines = []
    if "capture_id" in row and row["capture_id"] == row["capture_id"]:
        lines.append(f"<b>{html.escape(str(row['capture_id']))}</b>")
    lines.append(f"{html.escape(label or value_col)} = {row[value_col]:.2f}")
    lines += [f"{html.escape(text)} = {row[column]:.2f}" for text, column in (rows or [])]
    if "lisa_q" in row and row["lisa_q"] in _LISA_LABELS:
        lines.append(f"LISA quadrant: {_LISA_LABELS[row['lisa_q']]}")
    if "lisa_p_adj" in row and row["lisa_p_adj"] == row["lisa_p_adj"]:
        lines.append(f"FDR-adjusted p = {float(row['lisa_p_adj']):.3f}")
    if "lisa_label" in row and isinstance(row["lisa_label"], str):
        lines.append(f"Screening result: {html.escape(row['lisa_label'])}")
    return "<br>".join(lines)


def make_map(
    gdf: Any,
    value_col: str,
    out_html: str,
    candidate_col: str = "candidate_low_cluster",
    boundary: Any | None = None,
    boundary_name: str = "Administrative boundary",
    legend_title: str = "",
    rows: list[tuple[str, str]] | None = None,
    note_html: str = "",
) -> str:
    """Render an interactive screening map.

    ``boundary`` is optional because a new study area may use any administrative geography. When
    supplied, it is reprojected to WGS 84 and drawn beneath the observations so the map retains a
    recognisable spatial frame without depending on a commercial basemap. ``legend_title`` names the
    score in the legend and the pop-ups (default: the column name), ``rows`` lists further
    ``(label, column)`` pairs for the pop-ups, and ``note_html`` is a note shown at the bottom left.
    """
    import branca.colormap as cm
    import folium

    points_wgs84 = gdf.to_crs("EPSG:4326")
    center = [float(points_wgs84.geometry.y.mean()), float(points_wgs84.geometry.x.mean())]
    m = _base_map(center, 11)
    _map_furniture(m)
    extent_frames = [points_wgs84.total_bounds]
    if boundary is not None:
        boundary_wgs84 = boundary.to_crs("EPSG:4326")
        extent_frames.append(boundary_wgs84.total_bounds)
        folium.GeoJson(
            boundary_wgs84.__geo_interface__,
            name=boundary_name,
            style_function=lambda _feature: {
                "color": "#4d4d4d",
                "weight": 1.5,
                "fillColor": "#f2f2f2",
                "fillOpacity": 0.08,
            },
        ).add_to(m)

    # A fixed 0–1 scale gives the same colour the same meaning in every city.
    from .plotstyle import SEQUENTIAL_STOPS

    cmap = cm.LinearColormap(
        SEQUENTIAL_STOPS,
        vmin=0.0,
        vmax=1.0,
        caption=f"{legend_title or value_col} (fixed 0-1 scale)",
    )

    pts = folium.FeatureGroup(name=f"Screening score ({value_col})")
    for _, r in points_wgs84.iterrows():
        folium.CircleMarker(
            [r.geometry.y, r.geometry.x],
            radius=4,
            color="#ffffff",  # white outline keeps neighbouring points apart
            weight=0.8,
            fill=True,
            fill_color=cmap(r[value_col]),
            fill_opacity=0.9,
            popup=folium.Popup(_popup_html(r, value_col, legend_title, rows), max_width=320),
        ).add_to(pts)
    pts.add_to(m)

    if candidate_col in gdf.columns:
        high = candidate_col == "candidate_high_cluster"
        label = "Candidate high-score cluster" if high else "Candidate low-score cluster"
        quadrant = "High-High" if high else "Low-Low"
        candidates = folium.FeatureGroup(name=f"{label}s (significant {quadrant})")
        for _, r in points_wgs84[points_wgs84[candidate_col]].iterrows():
            folium.CircleMarker(
                [r.geometry.y, r.geometry.x],
                radius=5,
                color="black",
                weight=1,
                fill=False,
                popup=label,
            ).add_to(candidates)
        candidates.add_to(m)

    west = min(bounds[0] for bounds in extent_frames)
    south = min(bounds[1] for bounds in extent_frames)
    east = max(bounds[2] for bounds in extent_frames)
    north = max(bounds[3] for bounds in extent_frames)
    m.fit_bounds([[south, west], [north, east]], padding=(18, 18))
    cmap.add_to(m)
    folium.LayerControl().add_to(m)
    _note_box(m, note_html)
    m.save(out_html)
    return out_html


def _base_map(location: list[float], zoom: int) -> Any:
    """A folium map on OpenStreetMap tiles, which need no API key. A page opened from a local file sends no
    referrer, and tile.openstreetmap.org refuses such requests, so that page takes its tiles from
    tile.openstreetmap.de. The base map needs an internet connection either way."""
    import folium
    from branca.element import MacroElement, Template

    fmap = folium.Map(location=location, zoom_start=zoom, tiles=None, control_scale=False)
    tiles = MacroElement()
    tiles._template = Template(
        "{% macro script(this, kwargs) %}"
        "L.tileLayer('https://tile.openstreetmap.' + (location.protocol === 'file:' ? 'de' : 'org')"
        " + '/{z}/{x}/{y}.png', {maxZoom: 19, attribution: '&copy; "
        "<a href=\"https://www.openstreetmap.org/copyright\">OpenStreetMap</a> contributors'})"
        ".addTo({{ this._parent.get_name() }});"
        "{% endmacro %}"
    )
    fmap.add_child(tiles)
    return fmap


def _note_box(fmap: Any, note_html: str) -> None:
    """A note at the bottom left of the map, for example on the data and their licence."""
    import folium

    if note_html:
        note = (
            "<div style='position:fixed;bottom:12px;left:10px;z-index:9999;background:white;padding:6px 9px;"
            f"border:1px solid #999;font-family:Arial,sans-serif;font-size:12px;max-width:430px'>{note_html}</div>"
        )
        fmap.get_root().html.add_child(folium.Element(note))


def _map_furniture(fmap: Any, *, fade_basemap: bool = True) -> None:
    """Add a metric scale bar and a north arrow to a folium map; optionally fade the base map."""
    import folium
    from branca.element import MacroElement, Template

    scale = MacroElement()
    scale._template = Template(
        "{% macro script(this, kwargs) %}"
        "L.control.scale({imperial: false, metric: true, position: 'bottomright'})"
        ".addTo({{ this._parent.get_name() }});"
        "{% endmacro %}"
    )
    fmap.add_child(scale)
    north = (
        "<div style='position:fixed;bottom:66px;right:12px;z-index:9999;background:white;border:1px solid #999;"
        "padding:2px 7px 3px;font-family:Arial,sans-serif;font-size:13px;line-height:1.05;text-align:center'>"
        "<span style='font-size:15px'>&#9650;</span><br><b>N</b></div>"
    )
    fmap.get_root().html.add_child(folium.Element(north))
    if fade_basemap:
        style = "<style>.leaflet-tile-pane{filter:grayscale(85%) brightness(106%);opacity:0.72}</style>"
        fmap.get_root().header.add_child(folium.Element(style))


def photo_map(
    table: Any,
    value_col: str,
    out_html: str,
    *,
    image_dir: str,
    image_col: str = "image_path",
    id_col: str = "capture_id",
    rows: list[tuple[str, str]] | None = None,
    credit: str = "",
    link_col: str | None = None,
    outline: list[tuple[float, float]] | None = None,
    outline_label: str = "",
    legend_title: str = "",
    note_html: str = "",
    vmin: float = 0.0,
    vmax: float = 1.0,
    open_popup: str | None = None,
) -> str:
    """Write an interactive map with one point per photo and the photo itself in the pop-up.

    ``table`` needs ``lon``, ``lat``, ``value_col``, ``id_col`` and ``image_col`` (path relative to
    ``image_dir``). Points are coloured with the viridis scale between ``vmin`` and ``vmax``; the
    legend prints that range, so a narrowed range is never mistaken for the full 0-1 scale.
    ``rows`` lists extra ``(label, column)`` pairs shown under the photo. ``credit`` and
    ``link_col`` put the photo credit and a link to its source in every pop-up. ``outline`` is an
    optional polygon given as ``(lat, lon)`` pairs, for example a park boundary. The base map is
    OpenStreetMap, drawn faded so the points stand out. ``open_popup`` names one ``id_col`` value
    whose pop-up is already open when the page loads. Returns the path of the HTML file.
    """
    import base64
    import html
    import io
    import os

    import branca.colormap as cm
    import folium
    from PIL import Image

    from .plotstyle import SEQUENTIAL_STOPS

    if not vmax > vmin:
        raise ValueError("vmax must be larger than vmin")
    colours = SEQUENTIAL_STOPS
    scale = cm.LinearColormap(colours, vmin=vmin, vmax=vmax)
    fmap = _base_map([table["lat"].mean(), table["lon"].mean()], 15)
    _map_furniture(fmap)
    if outline:
        folium.Polygon(outline, color="#1a1a1a", weight=1.5, dash_array="6 4", fill=True, fill_color="#009E73",
                       fill_opacity=0.10, tooltip=outline_label or None).add_to(fmap)
    opened = None
    for row in table.to_dict("records"):
        image = Image.open(os.path.join(image_dir, str(row[image_col]))).convert("RGB")
        image.thumbnail((260, 260))
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=70)
        encoded = base64.b64encode(buffer.getvalue()).decode()
        lines = "".join(
            f"<tr><td>{html.escape(label)}</td><td style='text-align:right'>{row[column]:.2f}</td></tr>"
            for label, column in (rows or [])
        )
        link = f" <a href='{html.escape(str(row[link_col]))}' target='_blank'>source</a>" if link_col else ""
        popup = (
            "<div style='font-family:Arial,sans-serif;font-size:12px;width:270px'>"
            f"<img src='data:image/jpeg;base64,{encoded}' width='260'><br><b>{html.escape(str(row[id_col]))}</b>"
            "<table style='font-size:12px;border-collapse:collapse;width:100%'>"
            f"<tr><td><b>{html.escape(legend_title or value_col)}</b></td>"
            f"<td style='text-align:right'><b>{row[value_col]:.2f}</b></td></tr>{lines}</table>"
            f"{html.escape(credit)}{link}</div>"
        )
        value = min(max(float(row[value_col]), vmin), vmax)
        marker = folium.CircleMarker(
            [row["lat"], row["lon"]], radius=7, color="#ffffff", weight=1.5, fill=True,
            fill_color=scale(value), fill_opacity=1.0,
            popup=folium.Popup(popup, max_width=290), tooltip=f"{row[id_col]}: {row[value_col]:.2f}",
        ).add_to(fmap)
        if open_popup is not None and str(row[id_col]) == str(open_popup):
            opened = marker
    full_scale = vmin == 0.0 and vmax == 1.0
    range_note = "" if full_scale else (
        f"<div style='margin-top:5px;color:#555'>Colour range {vmin:.2f} to {vmax:.2f}, "
        "set for this area; scores are on a 0 to 1 scale.</div>"
    )
    legend = (
        "<div style='position:fixed;top:10px;right:10px;z-index:9999;background:white;padding:8px 10px;"
        "border:1px solid #999;font-family:Arial,sans-serif;font-size:12px;width:230px'>"
        f"<div style='margin-bottom:7px'><b>{html.escape(legend_title or value_col)}</b></div>"
        f"<div style='height:12px;background:linear-gradient(to right,{','.join(colours)})'></div>"
        "<div style='display:flex;justify-content:space-between;margin-top:4px'>"
        f"<span>{vmin:.2f}</span><span>{(vmin + vmax) / 2:.2f}</span><span>{vmax:.2f}</span></div>"
        f"{range_note}</div>"
    )
    fmap.get_root().html.add_child(folium.Element(legend))
    _note_box(fmap, note_html)
    fmap.fit_bounds([[table["lat"].min(), table["lon"].min()], [table["lat"].max(), table["lon"].max()]],
                    padding=(30, 30))
    if opened is not None:
        # Opened after the view is set, so the map moves to show the whole pop-up.
        from branca.element import MacroElement, Template

        opener = MacroElement()
        opener._template = Template(
            "{% macro script(this, kwargs) %}" + opened.get_name() + ".openPopup();{% endmacro %}"
        )
        fmap.add_child(opener)
        fmap.get_root().header.add_child(
            folium.Element("<style>.leaflet-popup{opacity:1 !important;transition:none !important}</style>")
        )
    fmap.save(str(out_html))
    return str(out_html)
