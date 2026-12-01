"""nodal - multi-ISO electricity price forecasting and benchmark harness."""

from nodal.backtest import RollingOrigin
from nodal.models.baselines import SeasonalNaive

__version__ = "0.1.0"
__all__ = ["RollingOrigin", "SeasonalNaive"]
