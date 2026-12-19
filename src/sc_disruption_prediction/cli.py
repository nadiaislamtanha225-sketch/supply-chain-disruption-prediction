"""Command-line interface: ``sc-predict <command>``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .dataset import DataError, Site, load_sites, load_training_rows, save_rows
from .evaluate import forward_test, leave_earthquakes_out, per_event
from .model import LIKELY, POSSIBLE, DisruptionModel
from .predict import MIN_MAGNITUDE, USGS_URL, Earthquake, NetworkError, fetch_recent, score_sites

MODEL_FILE = "disruption_model.json"
TABLE_FILE = "training_table.csv"


def _root(args: argparse.Namespace) -> Path:
    if args.project_dir:
        return Path(args.project_dir)
    here = Path.cwd()
    return here if (here / "data" / "sites.csv").exists() else Path(__file__).resolve().parents[2]


_LABELS = {"memory_dram": "memory (DRAM)", "memory_nand": "memory (NAND)",
           "automotive_and_mcu": "automotive and MCU", "high_purity_quartz": "high-purity quartz"}


def _label(value: str) -> str:
    return _LABELS.get(value) or value.replace("_", " ")


def _percent(p: float) -> str:
    return "<1%" if p < 0.005 else f"{p:.0%}"


# ---------------------------------------------------------------- commands


def cmd_train(args: argparse.Namespace) -> int:
    root = _root(args)
    rows, counts, _ = load_training_rows(root / "data")
    save_rows(rows, root / "data" / TABLE_FILE)
    model = DisruptionModel.fit(rows)
    model.save(root / "model" / MODEL_FILE)
    print(f"Trained on {counts['rows']} site-earthquake pairs "
          f"({counts['positives']} documented disruptions, {counts['distinct_earthquakes']} earthquakes, "
          f"{counts['sites_with_rows']} sites)")
    print(f"  dropped: {counts['outside_coverage']} outside 2011-2025, {counts['aftermath']} in an aftermath "
          f"window, {counts['site_not_operating']} at sites no longer operating")
    print(f"wrote {root / 'model' / MODEL_FILE} and {root / 'data' / TABLE_FILE}")
    return 0


def _print_scores(result: dict) -> None:
    extra = ""
    if "train_rows" in result:
        extra = (f"  trained on {result['train_rows']} pairs ({result['train_positives']} disruptions), ")
    print(f"\n{result['protocol'].capitalize()}")
    print(f"{extra or '  '}tested on {result['test_rows']} pairs ({result['test_positives']} disruptions)")
    print(f"  {'METHOD':<30}{'ROC AUC':>9}{'AVG PRECISION':>15}{'BRIER':>8}{'ALERTS':>8}{'CAUGHT':>8}{'FALSE':>7}")
    for s in result["scores"]:
        brier = "" if s.brier is None else f"{s.brier:.3f}"
        alerts = "" if s.alerts is None else str(s.alerts)
        caught = "" if s.caught is None else f"{s.caught}/{result['test_positives']}"
        false = "" if s.false_alerts is None else str(s.false_alerts)
        print(f"  {s.method:<30}{s.roc_auc:>9.3f}{s.average_precision:>15.3f}{brier:>8}{alerts:>8}{caught:>8}{false:>7}")


def cmd_evaluate(args: argparse.Namespace) -> int:
    rows, _, _ = load_training_rows(_root(args) / "data")
    forward, grouped = forward_test(rows), leave_earthquakes_out(rows)
    if args.json:
        def plain(result: dict) -> dict:
            return {**{k: v for k, v in result.items() if k != "scores"},
                    "scores": [s.__dict__ for s in result["scores"]]}
        print(json.dumps({"forward_test": plain(forward), "leave_earthquakes_out": plain(grouped),
                          "per_event": per_event(rows)}, indent=2))
        return 0
    print("Can the model predict disruptions from earthquakes it has not seen?")
    _print_scores(forward)
    _print_scores(grouped)
    print(f"\n  ALERTS = pairs given a probability of {POSSIBLE:.0%} or more; CAUGHT = disruptions among them.")
    print("  ROC AUC: 0.5 is chance, 1.0 is perfect ranking. Average precision: the share of")
    print(f"  disruptions among the pairs ranked highest; chance level here is about "
          f"{grouped['test_positives'] / grouped['test_rows']:.2f}.")
    print("\nEach documented disruption, scored by a model that never saw its earthquake")
    print(f"  {'EVENT':<14}{'SITE':<24}{'MAGNITUDE':>10}{'DISTANCE':>10}{'PROBABILITY':>13}")
    for row in per_event(rows):
        print(f"  {row['event_id']:<14}{row['site_id']:<24}{row['magnitude']:>10.1f}"
              f"{row['distance_km']:>7.0f} km{_percent(row['probability']):>13}")
    return 0


def cmd_explain(args: argparse.Namespace) -> int:
    model = DisruptionModel.load(_root(args) / "model" / MODEL_FILE)
    info = model.info
    print("Disruption model: logistic regression on magnitude, log distance and depth")
    if info:
        print(f"  Trained on {info.get('rows')} site-earthquake pairs with {info.get('positives')} documented "
              f"disruptions, {info.get('first_earthquake')} to {info.get('last_earthquake')}")
    print("\nHow each input changes the odds of disruption")
    for name, ratio in model.odds_ratios().items():
        change = f"multiplies the odds by {ratio:.2f}" if abs(ratio - 1) >= 0.05 else "has almost no effect"
        print(f"  {name:<26}{change}")
    print("\nExamples (depth 20 km)")
    print(f"  {'MAGNITUDE':<11}" + "".join(f"{str(d) + ' km':>10}" for d in (25, 50, 100, 200, 300)))
    for magnitude in (6.0, 6.5, 7.0, 7.5, 8.0, 9.0):
        cells = "".join(f"{_percent(model.predict(magnitude, d, 20)):>10}" for d in (25, 50, 100, 200, 300))
        print(f"  {magnitude:<11.1f}{cells}")
    return 0


def _print_predictions(quake: Earthquake, predictions: list, show_all: bool) -> None:
    when = "" if quake.time_utc is None else f" on {quake.time_utc:%Y-%m-%d %H:%M} UTC"
    where = f" ({quake.place})" if quake.place else ""
    print(f"\nEarthquake of magnitude {quake.magnitude:g}{when}{where}, depth {quake.depth_km:g} km")
    if not predictions:
        print("  No listed supply chain site within 300 km.")
        return
    shown = predictions if show_all else [p for p in predictions if p.level != "unlikely"]
    if not shown:
        print(f"  {len(predictions)} listed site(s) within 300 km; disruption is unlikely at all of them "
              f"(highest probability {_percent(predictions[0].probability)}).")
        return
    print(f"  {'SITE':<44}{'DISTANCE':>9}{'PROBABILITY':>13}  {'PREDICTION':<10} PRODUCT GROUP")
    for p in shown:
        print(f"  {p.site.site_name[:42]:<44}{p.distance_km:>6.0f} km{_percent(p.probability):>13}  "
              f"{p.level:<10} {_label(p.site.product_group)}")
    hidden = len(predictions) - len(shown)
    if hidden:
        print(f"  ... and {hidden} more site(s) within 300 km where disruption is unlikely")


def _sites_and_model(args: argparse.Namespace) -> tuple[list[Site], DisruptionModel]:
    root = _root(args)
    return load_sites(root / "data" / "sites.csv"), DisruptionModel.load(root / "model" / MODEL_FILE)


def cmd_predict(args: argparse.Namespace) -> int:
    sites, model = _sites_and_model(args)
    if not -90 <= args.latitude <= 90 or not -180 <= args.longitude <= 180:
        raise ValueError("latitude must be within -90 to 90 and longitude within -180 to 180")
    quake = Earthquake("manual", None, args.magnitude, args.latitude, args.longitude, args.depth, args.place or "")
    predictions = score_sites(model, sites, quake)
    if args.json:
        print(json.dumps([{"site_id": p.site.site_id, "site_name": p.site.site_name, "distance_km": p.distance_km,
                           "probability": round(p.probability, 4), "prediction": p.level,
                           "product_group": p.site.product_group} for p in predictions], indent=2))
        return 0
    print("Supply chain disruption prediction")
    _print_predictions(quake, predictions, args.all)
    print(f"\nPrediction: likely = {LIKELY:.0%} or more, possible = {POSSIBLE:.0%} or more. "
          "A probability, not a certainty.")
    return 0


def cmd_live(args: argparse.Namespace) -> int:
    sites, model = _sites_and_model(args)
    quakes = fetch_recent(days=args.days, base_url=args.url)
    print(f"Supply chain disruption prediction: {len(quakes)} earthquake(s) of magnitude "
          f"{MIN_MAGNITUDE:g} or more worldwide in the last {args.days} day(s)")
    near = 0
    for quake in quakes:
        predictions = score_sites(model, sites, quake)
        if predictions:
            near += 1
            _print_predictions(quake, predictions, args.all)
    if quakes and not near:
        print("None was within 300 km of a listed supply chain site.")
    return 0


# ------------------------------------------------------------------ parser


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sc-predict",
        description="AI-based supply chain disruption prediction: which sites will an earthquake disrupt?",
    )
    parser.add_argument("--version", action="version", version=f"sc-predict {__version__}")
    parser.add_argument("--project-dir", metavar="DIR", help="folder holding data/ and model/ (default: here)")
    sub = parser.add_subparsers(dest="command", required=True, metavar="<command>")

    p = sub.add_parser("predict", help="predict which sites an earthquake will disrupt")
    p.add_argument("--magnitude", type=float, required=True)
    p.add_argument("--latitude", type=float, required=True)
    p.add_argument("--longitude", type=float, required=True)
    p.add_argument("--depth", type=float, default=10.0, help="depth in km (default 10)")
    p.add_argument("--place", help="free-text label for the report")
    p.add_argument("--all", action="store_true", help="list every site within 300 km")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_predict)

    p = sub.add_parser("live", help="score recent earthquakes from the USGS catalogue (uses the internet)")
    p.add_argument("--days", type=int, default=30, help="how far back to look (default 30)")
    p.add_argument("--all", action="store_true", help="list every site within 300 km")
    p.add_argument("--url", default=USGS_URL, help=argparse.SUPPRESS)
    p.set_defaults(func=cmd_live)

    p = sub.add_parser("evaluate", help="test the models on earthquakes they have not seen")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("explain", help="show what the trained model has learned")
    p.set_defaults(func=cmd_explain)

    p = sub.add_parser("train", help="rebuild the training table and refit the model")
    p.set_defaults(func=cmd_train)
    return parser


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (DataError, NetworkError, FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
