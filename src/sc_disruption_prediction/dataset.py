"""Build the labelled table the models learn from.

One row is one (site, earthquake) pair: an earthquake of magnitude 6.0 or
more within 300 km of a supply chain site. The label says whether that
earthquake is the documented trigger of a disruption at that site.

Labelling rules, fixed before any model was fitted:

* **Coverage.** The disruption record runs from 2011 to 2025, so only
  earthquakes in that period are used. Earlier or later earthquakes could
  never be labelled as triggers and would be false negatives by construction.
* **Trigger.** For each documented earthquake disruption at a site, the
  trigger is the largest earthquake near that site from one day before to
  three days after the recorded start date (the record uses local dates, the
  catalogue uses UTC).
* **Aftermath.** Other earthquakes at the same site, from the start of that
  window (which catches foreshocks) to 90 days after the trigger, are
  dropped: the site was already disrupted or about to be, so they are
  neither clean positives nor clean negatives.
* **Closed sites.** Rows after a site stopped operating are dropped.

A label of 0 means "no disruption documented in the record", which is weaker
than "no disruption happened". The record is not a census, so some negatives
are really unrecorded disruptions. That noise works against the models.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from statistics import median

COVERAGE_START = date(2011, 1, 1)
COVERAGE_END = date(2025, 12, 31)
TRIGGER_DAYS_BEFORE = 1
TRIGGER_DAYS_AFTER = 3
AFTERMATH_DAYS = 90


class DataError(Exception):
    """An input file is missing or does not have the expected shape."""


@dataclass(frozen=True)
class Site:
    site_id: str
    site_name: str
    operator: str
    country: str
    product_group: str
    status: str
    related_events: tuple[str, ...]
    latitude: float
    longitude: float


@dataclass(frozen=True)
class Quake:
    site_id: str
    usgs_id: str
    time_utc: datetime
    magnitude: float
    depth_km: float | None
    distance_km: float


@dataclass(frozen=True)
class Row:
    site_id: str
    usgs_id: str
    time_utc: datetime
    magnitude: float
    distance_km: float
    depth_km: float
    label: int
    event_id: str = ""


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = (math.sin((p2 - p1) / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return 2 * 6371.0088 * math.asin(min(1.0, math.sqrt(a)))


def _read(path: Path, needed: tuple[str, ...]) -> list[dict]:
    if not path.exists():
        raise DataError(f"file not found: {path}")
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        missing = [c for c in needed if c not in (reader.fieldnames or [])]
        if missing:
            raise DataError(f"{path.name} is missing column(s): {', '.join(missing)}")
        return list(reader)


def load_sites(path: str | Path) -> list[Site]:
    rows = _read(Path(path), ("site_id", "site_name", "operator", "country", "product_group", "status",
                              "related_events", "latitude", "longitude"))
    sites = []
    for row in rows:
        if not row["latitude"].strip() or not row["longitude"].strip():
            raise DataError(f"site {row['site_id']} has no coordinates")
        sites.append(Site(
            site_id=row["site_id"].strip(), site_name=row["site_name"].strip(), operator=row["operator"].strip(),
            country=row["country"].strip(), product_group=row["product_group"].strip(),
            status=row["status"].strip(),
            related_events=tuple(e.strip() for e in row["related_events"].split(";") if e.strip()),
            latitude=float(row["latitude"]), longitude=float(row["longitude"]),
        ))
    return sites


def load_quakes(path: str | Path) -> list[Quake]:
    rows = _read(Path(path), ("site_id", "usgs_id", "time_utc", "magnitude", "depth_km", "distance_km"))
    return [Quake(
        site_id=row["site_id"], usgs_id=row["usgs_id"],
        time_utc=datetime.strptime(row["time_utc"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc),
        magnitude=float(row["magnitude"]),
        depth_km=float(row["depth_km"]) if row["depth_km"].strip() else None,
        distance_km=float(row["distance_km"]),
    ) for row in rows]


def load_disruptions(path: str | Path) -> dict[str, date]:
    """Earthquake disruptions in the record: {event_id: start date}. Needs an exact day."""
    rows = _read(Path(path), ("event_id", "event_name", "start_date", "cause_category"))
    events = {}
    for row in rows:
        if row["cause_category"].strip() != "natural_disaster" or "earthquake" not in row["event_name"].lower():
            continue
        parts = row["start_date"].strip().split("-")
        if len(parts) == 3:
            events[row["event_id"].strip()] = date(int(parts[0]), int(parts[1]), int(parts[2]))
    return events


def _utc(day: date) -> datetime:
    return datetime(day.year, day.month, day.day, tzinfo=timezone.utc)


def build_rows(sites: list[Site], quakes: list[Quake], disruptions: dict[str, date]) -> tuple[list[Row], dict]:
    """Apply the labelling rules. Returns the rows and a count of what was kept and dropped."""
    depths = [q.depth_km for q in quakes if q.depth_km is not None]
    fallback_depth = float(median(depths)) if depths else 10.0
    by_site: dict[str, list[Quake]] = {}
    for q in quakes:
        by_site.setdefault(q.site_id, []).append(q)

    counts = {"site_earthquake_pairs": len(quakes), "outside_coverage": 0, "aftermath": 0,
              "site_not_operating": 0, "disruptions_without_a_matching_earthquake": 0}
    rows: list[Row] = []
    for site in sites:
        mine = sorted(by_site.get(site.site_id, []), key=lambda q: q.time_utc)
        triggers: dict[str, str] = {}          # usgs_id -> event_id
        blackout: list[tuple[datetime, datetime]] = []
        last_event: date | None = None
        for event_id in site.related_events:
            start = disruptions.get(event_id)
            if start is None:
                continue
            last_event = max(last_event, start) if last_event else start
            window = [q for q in mine
                      if _utc(start) - timedelta(days=TRIGGER_DAYS_BEFORE) <= q.time_utc
                      <= _utc(start) + timedelta(days=TRIGGER_DAYS_AFTER)]
            if not window:
                counts["disruptions_without_a_matching_earthquake"] += 1
                continue
            trigger = max(window, key=lambda q: (q.magnitude, -q.time_utc.timestamp()))
            triggers[trigger.usgs_id] = event_id
            blackout.append((_utc(start) - timedelta(days=TRIGGER_DAYS_BEFORE),
                             trigger.time_utc + timedelta(days=AFTERMATH_DAYS)))
        # A site that is no longer operating stops producing valid negatives after its last recorded event.
        stopped = None
        if site.status != "operating":
            ends = [d for e in site.related_events
                    for d in ([disruptions[e]] if e in disruptions else [])]
            stopped = _utc(max(ends)) if ends else _utc(COVERAGE_START)

        for q in mine:
            if not _utc(COVERAGE_START) <= q.time_utc < _utc(COVERAGE_END) + timedelta(days=1):
                counts["outside_coverage"] += 1
                continue
            is_trigger = q.usgs_id in triggers
            if not is_trigger and any(a <= q.time_utc <= b for a, b in blackout):
                counts["aftermath"] += 1
                continue
            if not is_trigger and stopped is not None and q.time_utc >= stopped:
                counts["site_not_operating"] += 1
                continue
            rows.append(Row(
                site_id=site.site_id, usgs_id=q.usgs_id, time_utc=q.time_utc, magnitude=q.magnitude,
                distance_km=q.distance_km,
                depth_km=q.depth_km if q.depth_km is not None else fallback_depth,
                label=int(is_trigger), event_id=triggers.get(q.usgs_id, ""),
            ))
    rows.sort(key=lambda r: (r.time_utc, r.site_id))
    counts["rows"] = len(rows)
    counts["positives"] = sum(r.label for r in rows)
    counts["distinct_earthquakes"] = len({r.usgs_id for r in rows})
    counts["sites_with_rows"] = len({r.site_id for r in rows})
    return rows, counts


def load_training_rows(data_dir: str | Path) -> tuple[list[Row], dict, list[Site]]:
    """Read the three bundled files and build the labelled table."""
    directory = Path(data_dir)
    sites = load_sites(directory / "sites.csv")
    rows, counts = build_rows(sites, load_quakes(directory / "earthquakes.csv"),
                              load_disruptions(directory / "events_snapshot.csv"))
    return rows, counts, sites


def save_rows(rows: list[Row], path: str | Path) -> None:
    file = Path(path)
    file.parent.mkdir(parents=True, exist_ok=True)
    with file.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["site_id", "usgs_id", "time_utc", "magnitude", "distance_km", "depth_km",
                         "disrupted", "event_id"])
        for r in rows:
            writer.writerow([r.site_id, r.usgs_id, r.time_utc.strftime("%Y-%m-%dT%H:%M:%SZ"), f"{r.magnitude:g}",
                             f"{r.distance_km:g}", f"{r.depth_km:g}", r.label, r.event_id])
