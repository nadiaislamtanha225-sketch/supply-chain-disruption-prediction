"""supply-chain-disruption-prediction: AI-based prediction of which supply
chain sites an earthquake will disrupt, learned from documented disruptions.

    >>> from sc_disruption_prediction import DisruptionModel
    >>> model = DisruptionModel.load("model/disruption_model.json")
    >>> model.predict(magnitude=7.4, distance_km=110, depth_km=35)
"""

__version__ = "0.1.0"

from .dataset import Row, Site, build_rows, haversine_km, load_sites, load_training_rows  # noqa: E402
from .evaluate import forward_test, leave_earthquakes_out, per_event  # noqa: E402
from .model import DisruptionModel, alert_level, features  # noqa: E402
from .predict import Earthquake, SitePrediction, fetch_recent, score_sites  # noqa: E402

__all__ = [
    "DisruptionModel", "Earthquake", "Row", "Site", "SitePrediction", "__version__", "alert_level",
    "build_rows", "features", "fetch_recent", "forward_test", "haversine_km", "leave_earthquakes_out",
    "load_sites", "load_training_rows", "per_event", "score_sites",
]
