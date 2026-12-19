"""Score supply chain sites against an earthquake, typed in or fetched live."""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

from .dataset import Site, haversine_km
from .model import DisruptionModel, alert_level

USGS_URL = "https://earthquake.usgs.gov/fdsnws/event/1/query"
MAX_DISTANCE_KM = 300.0          # the model has seen nothing farther away
MIN_MAGNITUDE = 6.0              # ... and nothing smaller
_USER_AGENT = "sc-disruption-prediction/0.1 (open research tool)"


class NetworkError(Exception):
    """The earthquake service could not be reached or answered with an error."""


@dataclass(frozen=True)
class Earthquake:
    usgs_id: str
    time_utc: datetime | None
    magnitude: float
    latitude: float
    longitude: float
    depth_km: float
    place: str = ""


@dataclass(frozen=True)
class SitePrediction:
    site: Site
    distance_km: float
    probability: float
    level: str


def score_sites(model: DisruptionModel, sites: list[Site], quake: Earthquake, *,
                operating_only: bool = True) -> list[SitePrediction]:
    """Disruption probability for every site within 300 km, most at risk first."""
    if quake.magnitude < MIN_MAGNITUDE:
        raise ValueError(f"the model was trained on earthquakes of magnitude {MIN_MAGNITUDE:g} or more; "
                         f"it cannot score magnitude {quake.magnitude:g}")
    out = []
    for site in sites:
        if operating_only and site.status != "operating":
            continue
        distance = haversine_km(site.latitude, site.longitude, quake.latitude, quake.longitude)
        if distance > MAX_DISTANCE_KM:
            continue
        p = model.predict(quake.magnitude, distance, quake.depth_km)
        out.append(SitePrediction(site, round(distance, 1), p, alert_level(p)))
    return sorted(out, key=lambda s: (-s.probability, s.site.site_id))


def fetch_recent(*, days: int = 30, min_magnitude: float = MIN_MAGNITUDE, base_url: str = USGS_URL,
                 timeout: float = 60.0, today: date | None = None) -> list[Earthquake]:
    """Earthquakes worldwide from the last ``days`` days, newest first, from the USGS catalogue."""
    if days < 1:
        raise ValueError("days must be at least 1")
    if not base_url.lower().startswith(("http://", "https://")):
        raise NetworkError(f"not an http(s) URL: {base_url}")
    end = today or datetime.now(timezone.utc).date()
    query = urllib.parse.urlencode({
        "format": "geojson", "eventtype": "earthquake", "orderby": "time",
        "starttime": (end - timedelta(days=days)).isoformat(),
        "endtime": (end + timedelta(days=1)).isoformat(),
        "minmagnitude": max(min_magnitude, MIN_MAGNITUDE),
    })
    request = urllib.request.Request(f"{base_url}?{query}",
                                     headers={"User-Agent": _USER_AGENT, "Accept": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            answer = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise NetworkError(f"{base_url}: HTTP {exc.code}") from None
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise NetworkError(f"{base_url}: {getattr(exc, 'reason', exc)}") from None
    except json.JSONDecodeError:
        raise NetworkError(f"{base_url}: the answer was not JSON") from None

    quakes = []
    for feature in answer.get("features", []):
        properties, coordinates = feature.get("properties", {}), feature.get("geometry", {}).get("coordinates", [])
        if properties.get("mag") is None or len(coordinates) < 2:
            continue
        stamp = properties.get("time")
        quakes.append(Earthquake(
            usgs_id=str(feature.get("id", "")),
            time_utc=None if stamp is None else datetime.fromtimestamp(stamp / 1000, tz=timezone.utc),
            magnitude=float(properties["mag"]),
            latitude=float(coordinates[1]), longitude=float(coordinates[0]),
            depth_km=float(coordinates[2]) if len(coordinates) > 2 and coordinates[2] is not None else 10.0,
            place=str(properties.get("place") or ""),
        ))
    return quakes
