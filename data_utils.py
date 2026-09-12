"""Input-data helpers used by the climate model variants."""
from pathlib import Path
import pandas as pd

DEFAULT_EMISSIONS_CSV = Path(__file__).resolve().parent / "global.1751_2017.csv"

def load_emissions(csv_path=DEFAULT_EMISSIONS_CSV, start_offset=50):
    """Load emissions exactly as in the original notebook exports."""
    frame = pd.read_csv(csv_path)
    values = pd.to_numeric(frame.iloc[:, 1], errors="coerce").dropna().to_numpy()
    return values[start_offset:] / 1e3
