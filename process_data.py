"""
Ingest the data files in <season>/Input, clean each one, and write the results to
<season>/Output, for any season folder (e.g. 2026Fall, 2026Summer).

  * TSU_CR1000x_Data*.xlsx  : the header rows (field name, units, statistic) are
                              concatenated into one field name per column. An
                              optional logger line above them ("TOA5", ...) and the
                              RECORD column are dropped; only the first sheet is
                              read. Timestamps are converted from the logger's
                              fixed UTC-5 clock to local Central time.
  * Meteorology Data*.xlsx  : "M" (missing) values are replaced by time-based
                              linear interpolation of the measured values. Wind
                              direction is interpolated as a vector so that e.g.
                              350 deg -> 10 deg passes through 0, not 180.
                              "T" (trace precipitation) is set to 0.0.
  * *Exo2_Kor_Measurements.xlsx : DATE and TIME columns are joined into one
                              timestamp; file/site/user names, fault code and
                              instrument-status columns are dropped. Readings
                              taken out of the water (specific conductance ~0,
                              before deployment / after retrieval) are dropped.
  * *.txt (MiniDOT loggers) : "Unix Timestamp", "UTC_Date_&_Time" and "Battery"
                              columns are dropped.

All processed data are then placed on a common 5-minute grid and written to
<season>/Output/Combined_Data.csv. Values falling exactly on a grid time are used
as-is; all other slots are linearly interpolated in time from the neighbouring
measurements (gaps longer than MAX_GAP are left blank). The combined file covers
only the period when every source has data. Columns are prefixed with the source
name (e.g. "Cat Blue | Temperature (deg C)").

Optional per-season settings go in <season>/settings.json, e.g.
    {"start_date": "2026-10-30", "end_date": "2026-11-21",
     "cr1000x_clock_tz": "Etc/GMT+6"}
start_date / end_date limit the combined file to that date range.
cr1000x_clock_tz is the fixed time zone the CR1000x clock was set to that season
(default "Etc/GMT+5" = UTC-5; "Etc/GMT+6" = UTC-6, i.e. CST all year).

Usage:  python process_data.py <season folder>
        e.g.  python process_data.py 2026Summer
A relative folder name is looked up next to this script.
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
TIME_COL = "Timestamp"  # name of the shared timestamp column in the combined file
TRACE_PRECIP_VALUE = 0.0  # value substituted for "T" (trace) precipitation
INTERVAL = "5min"  # measurement interval of the combined file
# A 5-minute slot is only interpolated when the measurements on either side of it
# are at most this far apart; longer gaps (logger offline) are left blank.
MAX_GAP = pd.Timedelta("30min")
LOCAL_TZ = "America/Chicago"  # local time used by the met data and other loggers
# Fixed clock of the CR1000x logger. "Etc/GMT+5" means UTC-5 (the sign is
# reversed in these zone names). Set to LOCAL_TZ if the logger clock follows
# daylight saving time.
CR1000X_CLOCK_TZ = "Etc/GMT+5"


def season_paths(season: str):
    folder = Path(season)
    if not folder.is_absolute():
        folder = BASE / folder
    if not (folder / "Input").is_dir():
        raise SystemExit(f"No Input folder found in {folder}")
    return folder, folder / "Input", folder / "Output"


def load_settings(folder: Path) -> dict:
    path = folder / "settings.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


# ----------------------------------------------------------------------------
# TSU CR1000x
# ----------------------------------------------------------------------------
def process_cr1000x(path: Path) -> pd.DataFrame:
    raw = pd.read_excel(path, sheet_name=0, header=None)

    # header block: from the "TIMESTAMP" row to the first row holding a date
    first_col = raw[0]
    hdr_start = first_col[first_col.astype(str).str.strip() == "TIMESTAMP"].index[0]
    is_date = first_col.map(lambda v: isinstance(v, (pd.Timestamp, datetime)))
    data_start = is_date[is_date & (is_date.index > hdr_start)].index[0]
    header_rows = raw.loc[hdr_start:data_start - 1]

    names = []
    for col in raw.columns:
        parts = [str(v).strip() for v in header_rows[col]
                 if pd.notna(v) and str(v).strip()]
        names.append("_".join(parts) if parts else f"Column_{col}")
    names[0] = "TIMESTAMP"
    df = raw.loc[data_start:].reset_index(drop=True)
    df.columns = names
    df = df[pd.to_datetime(df["TIMESTAMP"], errors="coerce").notna()]  # blank rows
    df = df.drop(columns=[c for c in df.columns if c.split("_")[0] == "RECORD"])

    # The CR1000x clock does not change for daylight saving time: it stays on
    # UTC-5 (CDT) all year. Convert it to local Central time (CST/CDT) so it lines
    # up with the other files (shifts winter readings back 1 hour).
    ts = pd.to_datetime(df["TIMESTAMP"])
    df["TIMESTAMP"] = (ts.dt.tz_localize(CR1000X_CLOCK_TZ)
                         .dt.tz_convert(LOCAL_TZ).dt.tz_localize(None))
    for c in df.columns.drop("TIMESTAMP"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.reset_index(drop=True)


# ----------------------------------------------------------------------------
# Meteorology
# ----------------------------------------------------------------------------
def _interp(series: pd.Series, times: pd.DatetimeIndex) -> pd.Series:
    s = pd.Series(series.to_numpy(dtype=float), index=times)
    # interpolate on the time axis; extend nearest value to leading/trailing gaps
    s = s.interpolate(method="time", limit_direction="both")
    return pd.Series(s.to_numpy(), index=series.index)


def process_meteorology(path: Path) -> pd.DataFrame:
    df = pd.read_excel(path)
    tcol = "valid (local central time)"
    df[tcol] = pd.to_datetime(df[tcol])
    times = pd.DatetimeIndex(df[tcol])

    for c in df.columns:
        if c in (tcol, "station"):
            continue
        col = df[c].replace({"M": np.nan, "m": np.nan})
        if c.lower().startswith("p01m"):
            col = col.replace({"T": TRACE_PRECIP_VALUE, "t": TRACE_PRECIP_VALUE})
        col = pd.to_numeric(col, errors="coerce")
        if col.notna().sum() == 0:
            df[c] = col  # nothing measured: left blank (dropped from combined file)
            continue

        if c.lower().startswith("drct"):
            # circular interpolation via unit-vector components
            rad = np.deg2rad(col)
            u = _interp(np.sin(rad), times)
            v = _interp(np.cos(rad), times)
            deg = np.rad2deg(np.arctan2(u, v)) % 360
            df[c] = deg.round(1)
        else:
            df[c] = _interp(col, times)
    return df


# ----------------------------------------------------------------------------
# YSI EXO2 (KOR software export)
# ----------------------------------------------------------------------------
EXO_TIME_COL = "Timestamp"
# identification and instrument-status columns, not water measurements
DROP_EXO_COLS = ["FILE NAME", "SITE NAME", "USER ID", "FAULT CODE",
                 "CABLE PWR V", "BATTERY V", "WIPER POSITION VOLT"]
# a reading counts as in the water when specific conductance is above this
# fraction of the file's median specific conductance
EXO_IN_WATER_FRACTION = 0.1


def process_exo2(path: Path) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name=0)
    date_col = next(c for c in df.columns if str(c).upper().startswith("DATE"))
    time_col = next(c for c in df.columns if str(c).upper().startswith("TIME"))
    dates = pd.to_datetime(df[date_col]).dt.normalize()
    times = pd.to_timedelta(df[time_col].astype(str))
    df.insert(0, EXO_TIME_COL, dates + times)
    df = df.drop(columns=[date_col, time_col]
                 + [c for c in DROP_EXO_COLS if c in df.columns])
    for c in df.columns.drop(EXO_TIME_COL):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    # KOR exports newest first; put in time order
    df = df.sort_values(EXO_TIME_COL).reset_index(drop=True)

    # Drop readings taken while the sonde was out of the water (before deployment
    # and after retrieval): specific conductance then reads ~0 and the other
    # sensors read air values.
    spcond = next((c for c in df.columns if str(c).upper().startswith("SPCOND")), None)
    if spcond is not None:
        in_water = df[spcond] > EXO_IN_WATER_FRACTION * df[spcond].median()
        if (~in_water).any():
            print(f"  Exo2: {(~in_water).sum()} out-of-water readings dropped "
                  f"({spcond} below {EXO_IN_WATER_FRACTION:.0%} of its median)")
        df = df[in_water].reset_index(drop=True)
    return df


# ----------------------------------------------------------------------------
# MiniDOT text files
# ----------------------------------------------------------------------------
DROP_TXT_COLS = ["Unix Timestamp", "UTC_Date_&_Time", "Battery"]


def process_minidot(path: Path) -> pd.DataFrame:
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        lines = fh.read().splitlines()

    # locate header line (field names) – units are on the following line
    hdr_idx = next(i for i, ln in enumerate(lines) if "Central Standard Time" in ln)
    names = [n.strip() for n in lines[hdr_idx].split(",")]
    units = [u.strip() for u in lines[hdr_idx + 1].split(",")]

    rows = [[v.strip() for v in ln.split(",")]
            for ln in lines[hdr_idx + 2:] if ln.strip()]
    df = pd.DataFrame(rows, columns=names)
    df = df.drop(columns=[c for c in DROP_TXT_COLS if c in df.columns])

    df["Central Standard Time"] = pd.to_datetime(df["Central Standard Time"])
    for c in df.columns.drop("Central Standard Time"):
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # attach units to field names, e.g. "Temperature (deg C)"
    unit_map = dict(zip(names, units))
    df = df.rename(columns={c: f"{c} {unit_map[c]}" for c in df.columns
                            if c != "Central Standard Time"
                            and unit_map.get(c, "(none)") != "(none)"})
    return df


# ----------------------------------------------------------------------------
# Combine
# ----------------------------------------------------------------------------
def prepare_for_merge(df: pd.DataFrame, tcol: str, source: str) -> pd.DataFrame:
    # stable sort keeps file order among repeated times (e.g. the DST fall-back
    # hour), so "first occurrence" below means first in the file
    out = df.rename(columns={tcol: TIME_COL}).set_index(TIME_COL).sort_index(kind="stable")
    out = out.drop(columns=[c for c in ("station",) if c in out.columns])
    empty = [c for c in out.columns if out[c].notna().sum() == 0]
    if empty:
        print(f"  {source}: no data in {', '.join(empty)} (left out of combined file)")
        out = out.drop(columns=empty)
    dups = out.index.duplicated(keep="first")
    if dups.any():
        print(f"  {source}: {dups.sum()} duplicate timestamps dropped for merge "
              f"(first occurrence kept)")
        out = out[~dups]
    out.columns = [f"{source} | {c}" for c in out.columns]
    return out


def _interp_to_grid(s: pd.Series, grid: pd.DatetimeIndex) -> np.ndarray:
    """Linearly interpolate one series onto grid times, leaving slots blank where
    the bracketing measurements are more than MAX_GAP apart."""
    s = s.dropna()
    result = np.full(len(grid), np.nan)
    if s.empty:
        return result
    t = s.index.asi8
    g = grid.asi8
    result = np.interp(g, t, s.to_numpy(dtype=float))
    prev_i = np.searchsorted(t, g, side="right") - 1
    next_i = np.searchsorted(t, g, side="left")
    outside = (prev_i < 0) | (next_i >= len(t))
    prev_i = np.clip(prev_i, 0, len(t) - 1)
    next_i = np.clip(next_i, 0, len(t) - 1)
    too_far = (t[next_i] - t[prev_i]) > MAX_GAP.value
    result[outside | too_far] = np.nan
    return result


def regrid(df: pd.DataFrame, grid: pd.DatetimeIndex) -> pd.DataFrame:
    """Put a source on the common 5-minute grid. Records that already fall on a
    grid time are used as-is; other slots are interpolated in time."""
    out = pd.DataFrame(index=grid)
    for c in df.columns:
        if "drct" in c or "WindDir_D1" in c:  # wind direction: interpolate as a vector
            rad = np.deg2rad(df[c])
            u = _interp_to_grid(np.sin(rad), grid)
            v = _interp_to_grid(np.cos(rad), grid)
            out[c] = np.round(np.rad2deg(np.arctan2(u, v)) % 360, 1)
        else:
            out[c] = _interp_to_grid(df[c], grid)
    return out


def identify(path: Path):
    """Return (reader, timestamp column, source name) for a recognised file."""
    name, suffix = path.name, path.suffix.lower()
    if suffix in (".xlsx", ".xls"):
        if name.startswith("TSU_CR1000x_Data"):
            return process_cr1000x, "TIMESTAMP", "CR1000x"
        if name.startswith("Meteorology Data"):
            return process_meteorology, "valid (local central time)", "Met"
        if path.stem.endswith("Exo2_Kor_Measurements"):
            return process_exo2, EXO_TIME_COL, "Exo2"
    if suffix == ".txt":
        # "Cat_Blue" and "Cat Blue" both become source "Cat Blue"
        return process_minidot, "Central Standard Time", path.stem.replace("_", " ")
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("season", help="season folder, e.g. 2026Summer")
    folder, input_dir, output_dir = season_paths(ap.parse_args().season)
    settings = load_settings(folder)
    global CR1000X_CLOCK_TZ
    if settings.get("cr1000x_clock_tz"):
        CR1000X_CLOCK_TZ = settings["cr1000x_clock_tz"]
        print(f"CR1000x clock: {CR1000X_CLOCK_TZ} (from settings.json)")
    output_dir.mkdir(exist_ok=True)
    print(f"Season folder: {folder}")

    frames = []
    for path in sorted(input_dir.iterdir()):
        if path.name.startswith("~$") or not path.is_file():  # Excel lock files
            continue
        kind = identify(path)
        if kind is None:
            print(f"Skipping unrecognised file: {path.name}")
            continue
        reader, tcol, source = kind
        df = reader(path)
        out_path = output_dir / f"{path.stem}_processed.csv"
        df.to_csv(out_path, index=False)
        print(f"Processed {path.name}: {len(df)} rows -> {out_path.name}")
        frames.append(prepare_for_merge(df, tcol, source))

    if not frames:
        print("No input files found.")
        return

    # grid over the period when every source is recording
    start = max(f.index.min() for f in frames).ceil(INTERVAL)
    end = min(f.index.max() for f in frames).floor(INTERVAL)
    if "start_date" in settings:
        start = max(start, pd.Timestamp(settings["start_date"]).ceil(INTERVAL))
    if "end_date" in settings:
        end = min(end, pd.Timestamp(settings["end_date"]).floor(INTERVAL))
    if start > end:
        raise SystemExit("The input files do not overlap in time; nothing to combine.")
    grid = pd.date_range(start, end, freq=INTERVAL)
    combined = pd.concat([regrid(f, grid) for f in frames], axis=1)
    combined.index.name = TIME_COL

    # Trim the start and end to the period where every sensor has data
    # (blank rows inside that period, if any, are kept).
    complete = combined.notna().all(axis=1)
    if not complete.any():
        raise SystemExit("No 5-minute time has data from every column; "
                         "check the input files.")
    first, last = complete.idxmax(), complete[::-1].idxmax()
    n_before = len(combined)
    combined = combined.loc[first:last]
    if n_before > len(combined):
        print(f"Trimmed {n_before - len(combined)} leading/trailing rows with "
              f"incomplete sensor coverage")
    combined_path = output_dir / "Combined_Data.csv"
    combined.to_csv(combined_path, date_format="%Y-%m-%d %H:%M:%S")
    print(f"\nCombined: {len(combined)} rows x {combined.shape[1]} columns "
          f"({combined.index.min()} to {combined.index.max()}) -> {combined_path}")
    blanks = int(combined.isna().sum().sum())
    if blanks:
        print(f"Note: {blanks} blank cells remain inside that period (gaps > {MAX_GAP}).")


if __name__ == "__main__":
    main()
