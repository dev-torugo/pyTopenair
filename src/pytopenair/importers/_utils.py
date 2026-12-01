"""Shared download, network-registry, and geospatial helpers for importers."""

from __future__ import annotations

from collections.abc import Iterable
import math
import os
from typing import Any, Sequence

import numpy as np
import pandas as pd
import requests

from pytopenair.importers._r_io import parse_r_bytes

UKAQ_NETWORKS: list[dict[str, str]] = [
    {
        "source": "aurn",
        "url": "https://uk-air.defra.gov.uk/openair/R_data/",
        "abbr": "AURN",
    },
    {
        "source": "aqe",
        "url": "https://www.airqualityengland.co.uk/assets/openair/R_data/",
        "abbr": "AQE",
    },
    {
        "source": "saqn",
        "url": "https://www.scottishairquality.scot/openair/R_data/",
        "abbr": "SCOT",
    },
    {
        "source": "waqn",
        "url": "https://airquality.gov.wales/sites/default/files/openair/R_data/",
        "abbr": "WAQ",
    },
    {
        "source": "ni",
        "url": "https://www.airqualityni.co.uk/openair/R_data/",
        "abbr": "NI",
    },
    {
        "source": "local",
        "url": "https://uk-air.defra.gov.uk/openair/LMAM/R_data/",
        "abbr": "LMAM",
    },
]

UKAQ_SOURCES: tuple[str, ...] = tuple(row["source"] for row in UKAQ_NETWORKS)
_NETWORK_BY_SOURCE: dict[str, dict[str, str]] = {row["source"]: row for row in UKAQ_NETWORKS}

SOURCE_ALIASES: dict[str, str] = {
    "kcl": "imperial",
    "saqd": "saqn",
    "niaqn": "ni",
    "lmam": "local",
}


def as_list(x: Any) -> list[Any]:
    """Coerce a scalar or sequence (except str/bytes) to a list."""
    if x is None:
        return []
    if isinstance(x, (str, bytes)) or not isinstance(x, Iterable):
        return [x]
    return list(x)


def ukaq_network_info(source: str | Sequence[str], what: str = "url") -> str | list[str]:
    """Look up the base URL or file abbreviation of one or more UK networks."""
    if what not in ("url", "abbr"):
        raise ValueError(f"`what` must be 'url' or 'abbr', got {what!r}.")
    if isinstance(source, str):
        return _NETWORK_BY_SOURCE[source][what]
    return [_NETWORK_BY_SOURCE[s][what] for s in source]


def normalise_source(source: str | Sequence[str]) -> list[str]:
    """Lower-case network names and resolve aliases."""
    out: list[str] = []
    for s in as_list(source):
        sl = str(s).lower()
        out.append(SOURCE_ALIASES.get(sl, sl))
    return out


def fetch_url_bytes(url: str, timeout: float = 30.0) -> bytes | None:
    """Download bytes from a URL or read from a local path; return ``None`` on error."""
    try:
        if not url.startswith(("http://", "https://")):
            if os.path.exists(url):
                with open(url, "rb") as fh:
                    return fh.read()
            return None
        resp = requests.get(url, timeout=timeout)
        if resp.status_code != 200:
            return None
        return resp.content
    except Exception:
        return None


def read_remote_file(url: str) -> Any:
    """Read a remote ``.rds``, ``.RData``, ``.parquet``, or ``.csv`` file; return ``None`` on failure."""
    raw = fetch_url_bytes(url)
    if raw is None:
        return None
    try:
        return parse_r_bytes(raw, url)
    except Exception:
        return None


def read_remote_object(url: str) -> Any:
    """Read the single object in a remote ``.RData``/``.rds`` file, raising if unreadable."""
    env = read_remote_file(url)
    if env is None:
        raise RuntimeError(f"Could not read {url!r}.")
    if isinstance(env, dict):
        if not env:
            raise RuntimeError(f"Empty RData archive at {url!r}.")
        return next(iter(env.values()))
    return env


def arg_match(values: Sequence[str], allowed: Sequence[str], arg_name: str = "arg") -> list[str]:
    """Validate that every item in ``values`` belongs to ``allowed``."""
    allowed_set = set(allowed)
    bad = [v for v in values if v not in allowed_set]
    if bad:
        raise ValueError(
            f"Invalid `{arg_name}` value(s) {bad!r}. Must be one of {list(allowed)!r}."
        )
    return list(values)


def bng_to_wgs84(easting: float, northing: float) -> tuple[float, float]:
    """Convert British National Grid (EPSG:27700) to WGS84 (lat, lng)."""
    try:
        import pyproj  # type: ignore[import-not-found]

        transformer = pyproj.Transformer.from_crs("EPSG:27700", "EPSG:4326", always_xy=True)
        lng, lat = transformer.transform(easting, northing)
        return float(lat), float(lng)
    except ImportError:
        pass

    # Airy 1830 ellipsoid -> OSGB36 lat/lon -> Helmert -> WGS84
    a, b = 6377563.396, 6356256.909
    f0 = 0.9996012717
    lat0 = math.radians(49.0)
    lon0 = math.radians(-2.0)
    n0, e0 = -100000.0, 400000.0
    e2 = 1.0 - (b * b) / (a * a)
    n = (a - b) / (a + b)
    n2, n3 = n * n, n * n * n

    lat = lat0
    m = 0.0
    while True:
        lat = (northing - n0 - m) / (a * f0) + lat
        ma = (1.0 + n + (5.0 / 4.0) * n2 + (5.0 / 4.0) * n3) * (lat - lat0)
        mb = (3.0 * n + 3.0 * n2 + (21.0 / 8.0) * n3) * math.sin(lat - lat0) * math.cos(lat + lat0)
        mc = ((15.0 / 8.0) * n2 + (15.0 / 8.0) * n3) * math.sin(2.0 * (lat - lat0)) * math.cos(2.0 * (lat + lat0))
        md = (35.0 / 24.0) * n3 * math.sin(3.0 * (lat - lat0)) * math.cos(3.0 * (lat + lat0))
        m = b * f0 * (ma - mb + mc - md)
        if abs(northing - n0 - m) < 1e-5:
            break

    cos_lat = math.cos(lat)
    sin_lat = math.sin(lat)
    nu = a * f0 / math.sqrt(1.0 - e2 * sin_lat * sin_lat)
    rho = a * f0 * (1.0 - e2) / ((1.0 - e2 * sin_lat * sin_lat) ** 1.5)
    eta2 = nu / rho - 1.0
    tan_lat = math.tan(lat)
    tan2 = tan_lat * tan_lat
    tan4 = tan2 * tan2
    sec_lat = 1.0 / cos_lat
    de = easting - e0

    vii = tan_lat / (2.0 * rho * nu)
    viii = tan_lat / (24.0 * rho * nu**3) * (5.0 + 3.0 * tan2 + eta2 - 9.0 * tan2 * eta2)
    ix = tan_lat / (720.0 * rho * nu**5) * (61.0 + 90.0 * tan2 + 45.0 * tan4)
    x = sec_lat / nu
    xi = sec_lat / (6.0 * nu**3) * (nu / rho + 2.0 * tan2)
    xii = sec_lat / (120.0 * nu**5) * (5.0 + 28.0 * tan2 + 24.0 * tan4)
    xiia = sec_lat / (5040.0 * nu**7) * (61.0 + 662.0 * tan2 + 1320.0 * tan4 + 720.0 * tan4 * tan2)

    lat_osgb = lat - vii * de**2 + viii * de**4 - ix * de**6
    lon_osgb = lon0 + x * de - xi * de**3 + xii * de**5 - xiia * de**7

    # Helmert OSGB36 -> WGS84
    nu_o = a / math.sqrt(1.0 - e2 * math.sin(lat_osgb) ** 2)
    x1 = nu_o * math.cos(lat_osgb) * math.cos(lon_osgb)
    y1 = nu_o * math.cos(lat_osgb) * math.sin(lon_osgb)
    z1 = (1.0 - e2) * nu_o * math.sin(lat_osgb)

    tx, ty, tz = 446.448, -125.157, 542.060
    s = -20.4894 * 1e-6
    rx = math.radians(0.1502 / 3600.0)
    ry = math.radians(0.2470 / 3600.0)
    rz = math.radians(0.8421 / 3600.0)

    x2 = tx + (1.0 + s) * x1 - rz * y1 + ry * z1
    y2 = ty + rz * x1 + (1.0 + s) * y1 - rx * z1
    z2 = tz - ry * x1 + rx * y1 + (1.0 + s) * z1

    a_w, b_w = 6378137.0, 6356752.3141
    e2_w = 1.0 - (b_w * b_w) / (a_w * a_w)
    p = math.hypot(x2, y2)
    lat_w = math.atan2(z2, p * (1.0 - e2_w))
    for _ in range(10):
        nu_w = a_w / math.sqrt(1.0 - e2_w * math.sin(lat_w) ** 2)
        lat_w = math.atan2(z2 + e2_w * nu_w * math.sin(lat_w), p)
    lon_w = math.atan2(y2, x2)
    return math.degrees(lat_w), math.degrees(lon_w)


def haversine_km(lat1: np.ndarray, lon1: np.ndarray, lat2: float, lon2: float) -> np.ndarray:
    """Great-circle distance in km (matching spherical Earth radius used by S2)."""
    r = 6371.01
    phi1 = np.radians(lat1.astype(np.float64))
    phi2 = math.radians(float(lat2))
    dphi = phi2 - phi1
    dlam = np.radians(float(lon2) - lon1.astype(np.float64))
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlam / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.minimum(1.0, np.sqrt(a)))
