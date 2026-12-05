import os
import warnings
from datetime import datetime


def parse_bool(value: str) -> bool:
    """
    Parses a boolean written as text in the arguments file (e.g. ``True``, ``false``, ``1``).
    """
    val = value.strip().lower()
    if val in ("true", "1", "yes", "y"):
        return True
    if val in ("false", "0", "no", "n", "none", ""):
        return False
    raise ValueError(f"Could not parse '{value}' as a boolean")


def syncat_path(start: datetime, end: datetime, folder: str, variant: str = "long") -> str:
    """
    Returns the file path of a forecast based on its start and end dates.

    Args:
        start: Start of the forecast window
        end: End of the forecast window
        folder: Folder where the forecast is written
        variant: ``long`` gives ``pymock_{start}_{end}.csv`` (as expected by floatCSEP),
            ``short`` gives ``pymock_{start}.csv``
    """
    if variant == "short":
        return os.path.join(folder, f"pymock_{start.date().isoformat()}.csv")

    return os.path.join(
        folder, f"pymock_{start.date().isoformat()}_{end.date().isoformat()}.csv"
    )


def load_cat(path: str) -> list:
    """
    Loads a catalog in the CSEP ascii format.

    Args:
        path: Path to the catalog file

    Returns:
        A list of events as [lon, lat, mag, datetime, depth, catalog_id, event_id]
    """
    catalog = []
    with open(path) as f_:
        for line in f_.readlines()[1:]:
            if not line.strip():
                continue
            line = line.split(",")
            event = [
                float(line[0]),
                float(line[1]),
                float(line[2]),
                datetime.fromisoformat(line[3].strip()),
                float(line[4]),
                int(line[5]),
                int(line[6]),
            ]
            catalog.append(event)

    return catalog


def write_forecast(start: datetime, end: datetime, forecast: list, folder: str = None) -> None:
    """
    Writes a catalog forecast in the CSEP ascii format:
    lon, lat, mag, time_string, depth, catalog_id, event_id
    """
    if folder is None:
        folder = "forecasts"
    os.makedirs(folder, exist_ok=True)
    with open(syncat_path(start, end, folder), "w") as file_:
        file_.write("lon,lat,mag,time_string,depth,catalog_id,event_id\n")
        for event in forecast:
            line = (
                f"{event[0]},{event[1]},{event[2]:.2f},"
                f"{event[3].isoformat()},{event[4]},{event[5]},{event[6]}\n"
            )
            file_.write(line)


def read_args(path: str) -> dict:
    """
    Parses an arguments file, written as one ``{argument} = {value}`` per line. Lines starting
    with ``#`` are comments. Unknown arguments are ignored with a warning.

    Args:
        path: Path to the arguments file

    Returns:
        A dictionary with the parsed arguments
    """
    map_dict = {
        "start_date": datetime.fromisoformat,
        "end_date": datetime.fromisoformat,
        "catalog": lambda x: os.path.join(os.path.dirname(path), x),
        "mag_min": float,
        "n_sims": int,
        "seed": int,
        "distribution": lambda x: x.strip().lower(),
        "lookback_days": float,
        "mag_compl": float,
        "apply_mc_to_lambda": parse_bool,
    }
    aliases = {"apply_mc_to_lookback": "apply_mc_to_lambda"}
    ignored = {"force"}

    params = {}
    with open(path) as f_:
        for line in f_.readlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            line_ = [i.strip() for i in line.split("=")]
            if len(line_) != 2:
                raise ValueError(f"Could not parse line '{line}' in {path}")
            k, v = line_
            k = aliases.get(k, k)
            if k not in map_dict:
                if k not in ignored:
                    warnings.warn(f"Unknown argument '{k}' in {path} is ignored")
                continue
            params[k] = map_dict[k](v)

    return params
