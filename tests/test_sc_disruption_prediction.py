from __future__ import annotations

import json
import threading
from datetime import date, datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import pytest

from sc_disruption_prediction import (
    DisruptionModel,
    Earthquake,
    Row,
    Site,
    alert_level,
    build_rows,
    features,
    fetch_recent,
    forward_test,
    leave_earthquakes_out,
    load_training_rows,
    per_event,
    score_sites,
)
from sc_disruption_prediction.cli import main
from sc_disruption_prediction.dataset import DataError, Quake, haversine_km, load_sites
from sc_disruption_prediction.evaluate import FOLDS, fold_of
from sc_disruption_prediction.predict import NetworkError

REPO = Path(__file__).resolve().parents[1]
UTC = timezone.utc


def site(site_id: str = "fab", *, events: tuple[str, ...] = (), status: str = "operating",
         lat: float = 35.0, lon: float = 139.0) -> Site:
    return Site(site_id, site_id.title(), "Op", "JP", "logic_foundry", status, events, lat, lon)


def quake(usgs_id: str, when: str, magnitude: float = 6.5, distance: float = 100, depth: float | None = 20,
          site_id: str = "fab") -> Quake:
    return Quake(site_id, usgs_id, datetime.fromisoformat(when).replace(tzinfo=UTC), magnitude, depth, distance)


def row(magnitude: float, distance: float, label: int, usgs_id: str, when: str = "2015-01-01") -> Row:
    return Row("fab", usgs_id, datetime.fromisoformat(when).replace(tzinfo=UTC), magnitude, distance, 20.0, label,
               "E" if label else "")


# ---------------------------------------------------------- labelling rules


def test_trigger_is_the_largest_earthquake_in_the_window():
    quakes = [quake("fore", "2016-04-14T12:00", 6.2, 12), quake("main", "2016-04-15T16:00", 7.0, 10),
              quake("after", "2016-04-20T00:00", 6.1, 15), quake("later", "2016-12-01T00:00", 6.3, 80),
              quake("before", "2015-06-01T00:00", 6.4, 200)]
    rows, counts = build_rows([site(events=("E1",))], quakes, {"E1": date(2016, 4, 14)})
    by_id = {r.usgs_id: r for r in rows}
    assert by_id["main"].label == 1 and by_id["main"].event_id == "E1"
    # the foreshock and the aftershock fall in the aftermath window and are dropped, not labelled 0
    assert "fore" not in by_id and "after" not in by_id and counts["aftermath"] == 2
    # earthquakes well before, and more than 90 days after, are clean negatives
    assert by_id["before"].label == 0 and by_id["later"].label == 0
    assert counts["positives"] == 1 and counts["rows"] == 3


def test_utc_and_local_dates_are_reconciled():
    # recorded locally as 6 February; the catalogue has it late on 5 February UTC
    rows, _ = build_rows([site(events=("E1",))], [quake("q", "2016-02-05T19:57", 6.4, 38)], {"E1": date(2016, 2, 6)})
    assert rows[0].label == 1


def test_only_the_covered_period_is_used():
    quakes = [quake("old", "2005-01-01"), quake("in", "2018-01-01"), quake("new", "2026-03-01")]
    rows, counts = build_rows([site()], quakes, {})
    assert [r.usgs_id for r in rows] == ["in"] and counts["outside_coverage"] == 2


def test_closed_sites_stop_producing_negatives():
    quakes = [quake("a", "2019-01-01"), quake("b", "2022-01-01")]
    rows, counts = build_rows([site(events=("FIRE",), status="closed")], quakes, {"FIRE": date(2020, 10, 20)})
    assert [r.usgs_id for r in rows] == ["a"] and counts["site_not_operating"] == 1


def test_unmatched_disruption_and_missing_depth():
    rows, counts = build_rows([site(events=("E1",))], [quake("q", "2018-01-01", depth=None), quake("r", "2019-01-01", depth=40)],
                              {"E1": date(2014, 5, 5)})
    assert counts["disruptions_without_a_matching_earthquake"] == 1 and counts["positives"] == 0
    assert rows[0].depth_km == 40.0                     # missing depth takes the median of the known ones


def test_site_file_errors(tmp_path):
    with pytest.raises(DataError, match="not found"):
        load_sites(tmp_path / "none.csv")
    bad = tmp_path / "sites.csv"
    bad.write_text("site_id,site_name\na,b\n", encoding="utf-8")
    with pytest.raises(DataError, match="missing column"):
        load_sites(bad)


# -------------------------------------------------------------------- model


def synthetic_rows(n: int = 400, seed: int = 0) -> list[Row]:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        magnitude, distance = float(rng.uniform(6.0, 8.0)), float(rng.uniform(5, 300))
        strength = 2.2 * (magnitude - 7.0) - 2.5 * (np.log10(distance) - 2.0)
        label = int(rng.random() < 1 / (1 + np.exp(-(strength - 1.0))))
        rows.append(row(magnitude, distance, label, f"q{i}", f"{2011 + i % 14}-01-01"))
    return rows


def test_features_and_alert_levels():
    assert features(7.0, 100, 20) == [7.0, 2.0, 20.0]
    assert features(7.0, 0.0, 20)[1] == 0.0                 # distance is floored at 1 km
    assert [alert_level(p) for p in (0.0, 0.149, 0.15, 0.499, 0.5, 1.0)] == [
        "unlikely", "unlikely", "possible", "possible", "likely", "likely"]


def test_model_learns_the_right_direction_and_round_trips(tmp_path):
    model = DisruptionModel.fit(synthetic_rows())
    assert model.predict(7.5, 50, 20) > model.predict(6.5, 50, 20)       # bigger is worse
    assert model.predict(7.0, 20, 20) > model.predict(7.0, 200, 20)      # closer is worse
    assert 0 < model.predict(6.0, 300, 20) < model.predict(8.0, 10, 20) < 1
    ratios = model.odds_ratios()
    assert ratios["per +0.5 magnitude"] > 1 and ratios["per halving of distance"] > 1

    path = tmp_path / "m" / "model.json"
    model.save(path)
    again = DisruptionModel.load(path)
    assert again.predict(7.2, 80, 15) == pytest.approx(model.predict(7.2, 80, 15))
    assert json.loads(path.read_text())["features"] == ["magnitude", "log10_distance_km", "depth_km"]


def test_model_errors(tmp_path):
    with pytest.raises(ValueError, match="both"):
        DisruptionModel.fit([row(6.5, 100, 0, "a"), row(7.0, 50, 0, "b")])
    with pytest.raises(FileNotFoundError):
        DisruptionModel.load(tmp_path / "none.json")
    other = tmp_path / "other.json"
    other.write_text(json.dumps({"features": ["x"], "mean": [0], "scale": [1], "coefficients": [1], "intercept": 0}))
    with pytest.raises(ValueError, match="different features"):
        DisruptionModel.load(other)


# --------------------------------------------------------------- evaluation


def test_folds_never_split_an_earthquake_and_spread_the_positives():
    rows, _, _ = load_training_rows(REPO / "data")
    folds = fold_of(rows)
    assert set(folds.values()) == set(range(FOLDS))
    triggers = {r.usgs_id for r in rows if r.label}
    assert len(triggers) == 8 and sorted(folds[u] for u in triggers) == list(range(8))
    assert fold_of(rows) == folds                              # stable from run to run


def test_bundled_data_and_headline_results():
    rows, counts, sites = load_training_rows(REPO / "data")
    assert counts["rows"] == len(rows) == 490 and counts["positives"] == 21
    assert counts["disruptions_without_a_matching_earthquake"] == 0
    assert all(date(2011, 1, 1) <= r.time_utc.date() <= date(2025, 12, 31) for r in rows)
    assert all(r.magnitude >= 6.0 and r.distance_km <= 300.5 for r in rows)

    forward = forward_test(rows)
    assert forward["train_positives"] == 6 and forward["test_positives"] == 15
    grouped = leave_earthquakes_out(rows)
    for result in (forward, grouped):
        scores = {s.method: s for s in result["scores"]}
        logistic = scores["logistic regression"]
        # the learned model must rank unseen disruptions well, and better than both baselines
        assert logistic.roc_auc > 0.9
        assert logistic.roc_auc > scores["baseline: magnitude only"].roc_auc
        assert logistic.roc_auc > scores["baseline: M7+ within 200 km"].roc_auc
        assert logistic.caught <= result["test_positives"] and logistic.false_alerts >= 0

    events = per_event(rows)
    assert len(events) == 21 and all(0 <= e["probability"] <= 1 for e in events)


def test_committed_model_and_table_are_up_to_date():
    rows, _, _ = load_training_rows(REPO / "data")
    fresh, stored = DisruptionModel.fit(rows), DisruptionModel.load(REPO / "model" / "disruption_model.json")
    assert stored.coefficients == pytest.approx(fresh.coefficients) and stored.intercept == pytest.approx(fresh.intercept)
    table = (REPO / "data" / "training_table.csv").read_text(encoding="utf-8").splitlines()
    assert len(table) == len(rows) + 1 and sum(line.split(",")[6] == "1" for line in table[1:]) == 21


# --------------------------------------------------------------- prediction


def test_score_sites_ranks_filters_and_refuses_small_earthquakes():
    model = DisruptionModel.fit(synthetic_rows())
    sites = [site("near", lat=35.0, lon=139.0), site("mid", lat=36.0, lon=139.0),
             site("far", lat=45.0, lon=139.0), site("shut", lat=35.0, lon=139.1, status="closed")]
    q = Earthquake("x", None, 7.5, 35.05, 139.0, 20.0)
    out = score_sites(model, sites, q)
    assert [p.site.site_id for p in out] == ["near", "mid"]              # far and closed sites are left out
    assert out[0].probability > out[1].probability
    assert out[1].distance_km == pytest.approx(haversine_km(36.0, 139.0, 35.05, 139.0), abs=0.1)
    assert len(score_sites(model, sites, q, operating_only=False)) == 3
    with pytest.raises(ValueError, match="magnitude 6"):
        score_sites(model, sites, Earthquake("x", None, 5.4, 35.0, 139.0, 10.0))


class _Usgs(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        url = urlparse(self.path)
        self.server.seen.append({k: v[0] for k, v in parse_qs(url.query).items()})
        if url.path != "/query":
            self.send_response(503)
            self.end_headers()
            return
        body = json.dumps({"features": [
            {"id": "us7000a", "properties": {"mag": 7.4, "time": 1712102287000, "place": "near Hualien"},
             "geometry": {"coordinates": [121.56, 23.82, 34.8]}},
            {"id": "us7000b", "properties": {"mag": 6.1, "time": 1712000000000, "place": "mid ocean"},
             "geometry": {"coordinates": [-30.0, 0.0, None]}},
            {"id": "us7000c", "properties": {"mag": None, "time": 1712000000000}, "geometry": {"coordinates": [0, 0, 1]}},
        ]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture(scope="module")
def usgs():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Usgs)
    httpd.seen = []
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", httpd.seen
    httpd.shutdown()
    httpd.server_close()


def test_live_fetch(usgs):
    base, seen = usgs
    quakes = fetch_recent(days=30, base_url=base + "/query", today=date(2024, 4, 10))
    assert [q.usgs_id for q in quakes] == ["us7000a", "us7000b"]           # the one with no magnitude is skipped
    first = quakes[0]
    assert (first.magnitude, first.latitude, first.longitude, first.depth_km) == (7.4, 23.82, 121.56, 34.8)
    assert first.time_utc == datetime(2024, 4, 2, 23, 58, 7, tzinfo=UTC)
    assert quakes[1].depth_km == 10.0                                       # missing depth gets a default
    assert seen[-1]["starttime"] == "2024-03-11" and seen[-1]["minmagnitude"] == "6.0"
    with pytest.raises(NetworkError, match="HTTP 503"):
        fetch_recent(base_url=base + "/down")
    with pytest.raises(NetworkError, match="not an http"):
        fetch_recent(base_url="file:///etc/passwd")
    with pytest.raises(ValueError):
        fetch_recent(days=0, base_url=base + "/query")


# ---------------------------------------------------------------------- cli


def test_cli_predict_explain_evaluate(capsys):
    assert main(["predict", "--magnitude", "7.4", "--latitude", "23.82", "--longitude", "121.56",
                 "--depth", "35", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert {"tsmc-hsinchu", "tsmc-taichung", "tsmc-tainan"} <= {p["site_id"] for p in out}
    assert out == sorted(out, key=lambda p: -p["probability"])
    assert all(p["prediction"] in ("likely", "possible", "unlikely") for p in out)

    assert main(["predict", "--magnitude", "9.0", "--latitude", "38.3", "--longitude", "142.4"]) == 0
    text = capsys.readouterr().out
    assert "Supply chain disruption prediction" in text and "likely" in text

    assert main(["predict", "--magnitude", "6.5", "--latitude", "-40", "--longitude", "-100"]) == 0
    assert "No listed supply chain site within 300 km" in capsys.readouterr().out

    assert main(["explain"]) == 0
    assert "multiplies the odds" in capsys.readouterr().out
    assert main(["evaluate", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert len(payload["per_event"]) == 21 and payload["forward_test"]["test_positives"] == 15


def test_cli_errors_and_live(usgs, capsys, tmp_path):
    base, _ = usgs
    assert main(["predict", "--magnitude", "5.0", "--latitude", "35", "--longitude", "139"]) == 2
    assert "cannot score magnitude 5" in capsys.readouterr().err
    assert main(["predict", "--magnitude", "7.0", "--latitude", "135", "--longitude", "139"]) == 2
    assert main(["--project-dir", str(tmp_path), "explain"]) == 2
    assert "not found" in capsys.readouterr().err

    assert main(["live", "--days", "30", "--url", base + "/query"]) == 0
    out = capsys.readouterr().out
    assert "2 earthquake(s)" in out and "near Hualien" in out and "TSMC" in out
    assert main(["live", "--url", base + "/down"]) == 2


def test_cli_train_rebuilds_in_a_copy(tmp_path, capsys):
    import shutil
    shutil.copytree(REPO / "data", tmp_path / "data")
    assert main(["--project-dir", str(tmp_path), "train"]) == 0
    assert "490 site-earthquake pairs (21 documented disruptions" in capsys.readouterr().out
    assert (tmp_path / "model" / "disruption_model.json").exists()
