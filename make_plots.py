"""
Statistics and plots for <season>/Output/Combined_Data.csv (made by process_data.py).

  1. Tests whether the water-temperature loggers present that season (Cat Blue,
     Cat Ctrl, Cat Red) differ significantly, and adds their mean as
     "Avg_Water_Temp_C".
  2. Renames "CR1000x | ExternalTemp_C_AVG_Deg C_Avg" to "CR1000x | Avg_Air_Temp_C".
  3. Plots temperature, dissolved oxygen and PAR over time (date + time), one
     time-series plot per Exo2 sonde field with non-zero values (when the season
     has Exo2 data), and night-time dissolved oxygen against PAR and time of night.
Loggers or sensors missing from a season are left out of the tests and plots.

Writes:
  <season>/Output/Combined_Data_Analysis.csv - combined data with new/renamed columns
  <season>/Output/Plots.html                 - statistics and interactive plots
                                               (works offline; plotly.js is embedded)

Optional per-season settings in <season>/settings.json:
  "par_water_exclude_until": "2026-10-31 14:05"
      underwater PAR readings up to this time (e.g. while sensors were being
      installed) are left out of the underwater PAR and night-time plots.

Statistical approach: the loggers sample the same 5-minute times, so the data are
paired (repeated measures). With three loggers, the Friedman test (non-parametric
repeated-measures test) checks for any difference among them; Wilcoxon
signed-rank tests with Bonferroni correction compare each pair. Because
consecutive 5-minute readings are strongly autocorrelated, the tests are also run
on daily means, which gives a more conservative result.

Requires: pandas, numpy, scipy, plotly   (pip install scipy plotly)
Usage:    python make_plots.py <season folder>     e.g.  python make_plots.py 2026Fall
"""

import argparse
import html
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.colors import sample_colorscale
from plotly.subplots import make_subplots
from scipy import stats

BASE = Path(__file__).resolve().parent
ALPHA = 0.05

WATER_TEMP = {
    "Cat Blue": "Cat Blue | Temperature (deg C)",
    "Cat Ctrl": "Cat Ctrl | Temperature (deg C)",
    "Cat Red": "Cat Red | Temperature (deg C)",
}
AIR_TEMP_OLD = "CR1000x | ExternalTemp_C_AVG_Deg C_Avg"
AIR_TEMP = "CR1000x | Avg_Air_Temp_C"
AVG_WATER = "Avg_Water_Temp_C"

DO_COLS = {
    "Cat Blue": "Cat Blue | Dissolved Oxygen (mg/l)",
    "Cat Ctrl": "Cat Ctrl | Dissolved Oxygen (mg/l)",
    "Cat Red": "Cat Red | Dissolved Oxygen (mg/l)",
}
PAR_WATER = {
    "PPFD_water_Ctrl_Avg": "CR1000x | PPFD_water_Ctrl_Avg_umol_m-2_s-1_Avg",
    "PPFD_water_Red_Avg": "CR1000x | PPFD_water_Red_Avg_umol s-1 m-2_Avg",
    "PPFD_water_Blue_Avg": "CR1000x | PPFD_water_Blue_Avg_umol s-1 m-2_Avg",
}
PAR_AIR = ("PAR_Den_Air_Avg", "CR1000x | PAR_Den_Air_Avg_umol/s/m^2_Avg")

COLORS = {
    "Cat Blue": "#1f77b4", "Cat Ctrl": "#555555", "Cat Red": "#d62728",
    "PPFD_water_Blue_Avg": "#1f77b4", "PPFD_water_Ctrl_Avg": "#555555",
    "PPFD_water_Red_Avg": "#d62728", "PAR_Den_Air_Avg": "#e69f00",
    AVG_WATER: "#1f77b4", AIR_TEMP: "#e69f00",
}


# ----------------------------------------------------------------------------
# Statistics
# ----------------------------------------------------------------------------
def compare_loggers(df: pd.DataFrame, label: str) -> str:
    """Friedman test (3+ loggers) + pairwise Wilcoxon signed-rank tests; returns
    HTML. Needs at least two loggers."""
    if len(WATER_TEMP) < 2:
        return f"<h3>{html.escape(label)}</h3><p>Only one temperature logger; no test.</p>"
    data = df[list(WATER_TEMP.values())].dropna()
    data.columns = list(WATER_TEMP.keys())
    n = len(data)
    if len(data.columns) >= 3:
        fr_stat, fr_p = stats.friedmanchisquare(*[data[c] for c in data.columns])
        overall = (f"<p>Friedman test: χ² = {fr_stat:.1f}, p = {_fmt_p(fr_p)} → "
                   f"<b>{_verdict(fr_p)}</b> among the {len(data.columns)} loggers.</p>")
    else:
        overall = ""

    rows = []
    pairs = list(combinations(data.columns, 2))
    for a, b in pairs:
        diff = data[a] - data[b]
        w_stat, w_p = stats.wilcoxon(data[a], data[b])
        p_adj = min(w_p * len(pairs), 1.0)
        rows.append(
            f"<tr><td>{a} − {b}</td><td>{diff.mean():+.3f}</td>"
            f"<td>{diff.median():+.3f}</td><td>{diff.abs().mean():.3f}</td>"
            f"<td>{_fmt_p(p_adj)}</td><td>{_verdict(p_adj)}</td></tr>")

    means = ", ".join(f"{c} {data[c].mean():.3f} °C" for c in data.columns)
    return (
        f"<h3>{html.escape(label)} (n = {n})</h3>"
        f"<p>Means: {means}</p>"
        + overall +
        "<table><tr><th>Pair</th><th>Mean diff (°C)</th><th>Median diff (°C)</th>"
        "<th>Mean |diff| (°C)</th><th>Wilcoxon p (Bonferroni)</th><th>Result</th></tr>"
        + "".join(rows) + "</table>")


def _fmt_p(p: float) -> str:
    return "&lt; 0.0001" if p < 1e-4 else f"{p:.4f}"


def _verdict(p: float) -> str:
    return "significant difference" if p < ALPHA else "no significant difference"


# ----------------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# Time-series plots (timestamp on the x-axis)
# ----------------------------------------------------------------------------
TIME_TICK_MS = 8 * 3600 * 1000  # spacing of time labels on the bottom axis
DAY_MS = 24 * 3600 * 1000

# Night shading: periods when air PAR density is below DARK_AIR_PAR for at least
# MIN_DARK (shorter dark spells, e.g. a storm, are not shaded).
DARK_AIR_PAR = 1.0  # µmol m⁻² s⁻¹
MIN_DARK = pd.Timedelta("1h")
NIGHT_SHADE = "rgba(70, 80, 120, 0.13)"
NIGHT_PERIODS = []  # (start, end) pairs, filled in main()
INTERVAL_FOR_SHADING = "5min"  # spacing of the combined data


def dark_periods(t: pd.Series, air_par: pd.Series) -> list:
    """(start, end) of each run of air PAR below DARK_AIR_PAR lasting MIN_DARK+."""
    dark = (air_par < DARK_AIR_PAR).to_numpy()
    times = t.to_numpy()
    step = pd.Timedelta(INTERVAL_FOR_SHADING)
    periods, start = [], None
    for i, d in enumerate(dark):
        if d and start is None:
            start = i
        if start is not None and (not d or i == len(dark) - 1):
            end = i if d else i - 1
            t0, t1 = pd.Timestamp(times[start]), pd.Timestamp(times[end]) + step
            if t1 - t0 >= MIN_DARK:
                periods.append((t0, t1))
            start = None
    return periods


def add_ts(fig, t, y, name, secondary_y=None):
    kw = {} if secondary_y is None else {"secondary_y": secondary_y}
    fig.add_trace(go.Scattergl(
        x=t, y=y, mode="lines", name=name,
        line=dict(color=COLORS.get(name), width=1.5),
        hovertemplate="%{x|%Y-%m-%d %H:%M}<br>%{y:.2f}<extra>" + name + "</extra>"),
        **kw)


def ts_style(fig, title, ytitle, t):
    midnight = t.min().normalize()
    # Top to bottom: title, legend, date labels (top axis), plot, time labels.
    fig.update_layout(
        title=dict(text=title, y=0.98), template="plotly_white", height=650,
        hovermode="x unified",
        legend=dict(orientation="h", x=0, y=1.08, xanchor="left", yanchor="bottom"),
        margin=dict(t=120, r=20, l=60, b=40))
    # Bottom axis: a tick every 8 hours labelled with the time, turned 90 degrees.
    fig.update_xaxes(
        title="Time of day (local time)", type="date",
        tick0=midnight, dtick=TIME_TICK_MS,
        tickformat="%H:%M", tickangle=-90, tickfont=dict(size=10),
        automargin=True)
    # Top axis: one date label per day, kept in step with the bottom axis when
    # zooming. Its gridlines mark midnight.
    fig.update_layout(xaxis2=dict(
        type="date", overlaying="x", matches="x", side="top",
        tick0=midnight, dtick=DAY_MS, tickformat="%b %d",
        ticklabelmode="period", tickangle=0, tickfont=dict(size=10),
        showgrid=True, gridcolor="#bbbbbb", automargin=True))
    # an invisible trace so plotly draws the top axis
    fig.add_trace(go.Scatter(x=[t.min(), t.max()], y=[None, None], xaxis="x2",
                             showlegend=False, hoverinfo="skip"))
    # shade night (air PAR ~0) behind the data
    for t0, t1 in NIGHT_PERIODS:
        fig.add_shape(type="rect", xref="x", yref="paper", x0=t0, x1=t1, y0=0, y1=1,
                      fillcolor=NIGHT_SHADE, line_width=0, layer="below")
    fig.update_yaxes(title=ytitle)
    return fig


def temperature_ts(df, t):
    fig = go.Figure()
    add_ts(fig, t, df[AVG_WATER], AVG_WATER)
    add_ts(fig, t, df[AIR_TEMP], AIR_TEMP)
    return ts_style(fig, "Water and air temperature over time", "Temperature (°C)", t)


def do_ts(df, t):
    fig = go.Figure()
    for name, col in DO_COLS.items():
        add_ts(fig, t, df[col], name)
    return ts_style(fig, "Dissolved oxygen over time", "Dissolved oxygen (mg/L)", t)


EXO_PREFIX = "Exo2 | "


def exo2_ts(df, t):
    """One time-series plot per Exo2 sonde field that has any non-zero value."""
    figs = []
    for col in [c for c in df.columns if c.startswith(EXO_PREFIX)]:
        y = df[col]
        if not (y.fillna(0) != 0).any():
            continue  # all zero or blank: nothing to show
        field = col[len(EXO_PREFIX):]
        fig = go.Figure()
        add_ts(fig, t, y, field)
        ts_style(fig, f"Exo2 sonde: {field} over time", field, t)
        fig.update_layout(showlegend=False, height=450, margin=dict(t=90))
        figs.append(fig)
    return figs


def par_ts(df, t):
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    for name, col in PAR_WATER.items():
        add_ts(fig, t, df[col], name, secondary_y=False)
    add_ts(fig, t, df[PAR_AIR[1]], PAR_AIR[0], secondary_y=True)
    ts_style(fig, "PAR over time", "", t)
    fig.update_yaxes(title="Underwater PPFD (µmol m⁻² s⁻¹)", secondary_y=False)
    fig.update_yaxes(title="Air PAR density (µmol m⁻² s⁻¹)", secondary_y=True,
                     showgrid=False)
    return fig


# Underwater PAR readings up to this time are left out of the underwater-only PAR
# plot and the night-time plots (e.g. while sensors were being installed). Set per
# season with "par_water_exclude_until" in <season>/settings.json; None = keep all.
PAR_WATER_EXCLUDE_UNTIL = None


def after_exclusion(t: pd.Series) -> pd.Series:
    if PAR_WATER_EXCLUDE_UNTIL is None:
        return pd.Series(True, index=t.index)
    return t > PAR_WATER_EXCLUDE_UNTIL


def exclusion_note() -> str:
    if PAR_WATER_EXCLUDE_UNTIL is None:
        return ""
    return f"readings through {PAR_WATER_EXCLUDE_UNTIL:%b %d %H:%M} removed"


def par_water_ts(df, t):
    keep = after_exclusion(t)
    fig = go.Figure()
    for name, col in PAR_WATER.items():
        add_ts(fig, t[keep], df.loc[keep, col], name)
    note = "; ".join(["air PAR omitted"] + ([exclusion_note()] if exclusion_note() else []))
    return ts_style(fig, f"Underwater PAR over time ({note})",
                    "Underwater PPFD (µmol m⁻² s⁻¹)", t[keep])


# ----------------------------------------------------------------------------
# PAR vs. dissolved oxygen (each point = one timestamp)
# ----------------------------------------------------------------------------
# name: (underwater PAR column, DO column); filled in main() with the colours
# whose PAR sensor, DO logger and temperature are all present
PAR_DO_PAIRS = {}


# Site location used for sunrise/sunset. Set to Nashville International Airport
# (BNA, the meteorology station); replace with the lake's coordinates if known.
SITE_LAT, SITE_LON = 36.12, -86.68  # degrees north, degrees east (west is negative)
SITE_TZ = "America/Chicago"
MIN_PAR = 5  # PAR-vs-DO plot keeps only pairs with PAR greater than this
LABEL_ROOM = 0.35  # extra x-axis space (fraction of data range) for line labels
# Night-series colours: mean night-time water temperature, blue (cold) to red
# (warm). "Bluered" passes through purple rather than white, so mid-range
# lines stay visible on the white background.
TEMP_COLORSCALE = "Bluered"


def sun_times(dates) -> pd.DataFrame:
    """Sunrise and sunset (local clock time, tz-naive) for each date, using the
    NOAA solar-position equations (accurate to about a minute)."""
    rows = []
    for d in pd.DatetimeIndex(dates).normalize().unique():
        g = 2 * np.pi / 365 * (d.day_of_year - 1)  # fractional year at noon
        eqtime = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g)
                           - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
        decl = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g)
                - 0.006758 * np.cos(2 * g) + 0.000907 * np.sin(2 * g)
                - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
        lat = np.deg2rad(SITE_LAT)
        ha = np.rad2deg(np.arccos(np.cos(np.deg2rad(90.833)) / (np.cos(lat) * np.cos(decl))
                                  - np.tan(lat) * np.tan(decl)))
        utc_midnight = pd.Timestamp(d.date(), tz="UTC")
        rise = utc_midnight + pd.Timedelta(minutes=720 - 4 * (SITE_LON + ha) - eqtime)
        sset = utc_midnight + pd.Timedelta(minutes=720 - 4 * (SITE_LON - ha) - eqtime)
        rows.append((d, rise.tz_convert(SITE_TZ).tz_localize(None),
                     sset.tz_convert(SITE_TZ).tz_localize(None)))
    return pd.DataFrame(rows, columns=["date", "sunrise", "sunset"]).set_index("date")


def night_of(t: pd.Series) -> pd.Series:
    """Evening date of the night each timestamp falls in (NaT during daylight)."""
    sun = sun_times(t).reindex(t.dt.normalize())
    rise, sset = sun["sunrise"].to_numpy(), sun["sunset"].to_numpy()
    tv = t.to_numpy()
    day = t.dt.normalize()
    night = pd.Series(pd.NaT, index=t.index, dtype="datetime64[ns]")
    night[tv >= sset] = day[tv >= sset]                           # evening
    night[tv < rise] = day[tv < rise] - pd.Timedelta(days=1)       # early morning
    return night


def par_do_scatter(df, t):
    """Night-time DO vs. underwater PAR, one series and best-fit line per night."""
    return night_panels(df, t, x_mode="par")


def night_panels(df, t, x_mode):
    """Night-time DO for Blue and Red, one series and best-fit line per night.

    x_mode="par":  x = underwater PAR of the same colour.
    x_mode="time": x = time of night (hours after noon of the evening date).
    Both use only sunset-to-sunrise readings with PAR > MIN_PAR. Each series is
    coloured by its mean night-time water temperature (same logger as the DO),
    on one blue (coldest) to red (warmest) scale shared by both panels.
    """
    by_time = x_mode == "time"
    night = night_of(t)
    keep = after_exclusion(t) & night.notna()
    names = list(PAR_DO_PAIRS)
    x_name, x_unit = ("time", "h") if by_time else ("PAR", "µmol m⁻² s⁻¹")

    # gather each panel's readings and each night's mean water temperature
    panels = {}
    for name in names:
        par_col, do_col = PAR_DO_PAIRS[name]
        d = pd.DataFrame({"t": t, "night": night, "par": df[par_col],
                          "y": df[do_col], "temp": df[WATER_TEMP[f"Cat {name}"]]})
        d = d[keep].dropna()
        d = d[d["par"] > MIN_PAR]  # only pairs with PAR above the threshold
        if by_time:  # hours after noon of the evening date, so a night is continuous
            d["x"] = (d["t"] - d["night"]) / pd.Timedelta(hours=1) - 12
        else:
            d["x"] = d["par"]
        panels[name] = d
    night_temps = pd.concat([d.groupby("night")["temp"].mean() for d in panels.values()])
    if night_temps.empty:
        tmin, tmax = 0.0, 1.0
    else:
        tmin = float(np.floor(night_temps.min()))
        tmax = float(np.ceil(night_temps.max()))
        if tmax == tmin:
            tmax = tmin + 1

    def temp_color(v):
        return sample_colorscale(TEMP_COLORSCALE, [(v - tmin) / (tmax - tmin)])[0]

    fig = make_subplots(rows=1, cols=len(names), shared_yaxes=True,
                        horizontal_spacing=0.06,
                        subplot_titles=[
                            f"{n}: Cat {n} DO" if by_time
                            else f"{n}: PPFD_water_{n}_Avg vs. Cat {n} DO"
                            for n in names])
    nights = sorted(set().union(*[set(d["night"]) for d in panels.values()]))
    if not by_time:
        # neutral legend entries: one per night, toggling that night in both panels
        for n in nights:
            label = f"{pd.Timestamp(n):%b %d}"
            fig.add_trace(go.Scatter(
                x=[None], y=[None], mode="markers", name=label, legendgroup=label,
                marker=dict(size=8, color="#888888"), hoverinfo="skip"),
                row=1, col=1)

    fit_rows = []
    for col_i, name in enumerate(names, start=1):
        d = panels[name]
        for n in nights:
            g = d[d["night"] == n]
            if g.empty:
                continue
            label = f"{pd.Timestamp(n):%b %d}"
            avg_temp = g["temp"].mean()
            color = temp_color(avg_temp)
            fig.add_trace(go.Scattergl(
                x=g["x"], y=g["y"], mode="markers", name=label,
                legendgroup=label, showlegend=False,
                marker=dict(size=4, color=color, opacity=0.5),
                customdata=np.column_stack([g["t"].dt.strftime("%Y-%m-%d %H:%M"),
                                            g["par"].round(2), g["temp"].round(2)]),
                hovertemplate=("%{customdata[0]}<br>PAR %{customdata[1]}"
                               "<br>DO %{y:.2f} mg/L<br>water %{customdata[2]} °C"
                               f"<extra>{name}, night of {label}</extra>")),
                row=1, col=col_i)
            if len(g) < 3 or g["x"].nunique() < 2:
                continue
            fit = stats.linregress(g["x"], g["y"])
            avg_par = g["par"].mean()
            fit_rows.append((name, label, len(g), avg_par, avg_temp, fit.slope,
                             fit.intercept, fit.rvalue ** 2, fit.pvalue))
            xs = np.array([g["x"].min(), g["x"].max()])
            line_label = f"{label} (PAR {avg_par:.1f})"
            fig.add_trace(go.Scatter(
                x=xs, y=fit.intercept + fit.slope * xs, mode="lines+text",
                text=["", line_label], textposition="middle right",
                textfont=dict(size=9, color=color), cliponaxis=False,
                line=dict(color=color, width=2),
                legendgroup=label, showlegend=False,
                hovertemplate=(f"{name}, night of {label}<br>"
                               f"mean night-time PAR = {avg_par:.1f}<br>"
                               f"mean night-time water temp = {avg_temp:.2f} °C<br>"
                               f"DO = {fit.intercept:.2f} "
                               f"+ {fit.slope:.4f} × {x_name}<br>"
                               f"R² = {fit.rvalue**2:.2f}<extra></extra>")),
                row=1, col=col_i)

        # widen the x-axis on the right so the line labels fit inside the panel
        if not d.empty:
            lo, hi = d["x"].min(), d["x"].max()
            pad = 0.03 * (hi - lo)
            fig.update_xaxes(range=[lo - pad, hi + LABEL_ROOM * (hi - lo)],
                             row=1, col=col_i)

    # temperature colour bar (carried by an invisible trace)
    fig.add_trace(go.Scatter(
        x=[None], y=[None], mode="markers", showlegend=False, hoverinfo="skip",
        marker=dict(color=[tmin, tmax], cmin=tmin, cmax=tmax,
                    colorscale=TEMP_COLORSCALE, showscale=True,
                    colorbar=dict(title=dict(text="Mean night<br>water temp<br>(°C)",
                                             side="top"),
                                  x=1.01, xanchor="left", y=1, yanchor="top",
                                  len=0.75, thickness=14))),
        row=1, col=1)

    what = "time of night" if by_time else "underwater PAR"
    fig.update_layout(
        title=f"Night-time dissolved oxygen vs. {what} "
              f"(sunset to sunrise, PAR > {MIN_PAR})",
        template="plotly_white", height=650,
        # date legend sits to the right of the temperature colour bar
        legend=dict(title="Night of", orientation="v", x=1.11, xanchor="left", y=1),
        margin=dict(t=90, r=20, l=60, b=50))
    if by_time:
        fig.update_layout(showlegend=False)  # nights are labelled on the lines
        ticks = list(range(4, 21, 2))  # 16:00 to 08:00 next morning
        fig.update_xaxes(title="Time of night (local time)", tickvals=ticks,
                         autorange=False,
                         ticktext=[f"{(12 + h) % 24:02d}:00" for h in ticks])
    else:
        fig.update_xaxes(title="Underwater PPFD (µmol m⁻² s⁻¹)")
    fig.update_yaxes(title="Dissolved oxygen (mg/L)", col=1)
    fits = pd.DataFrame(fit_rows, columns=["Series", "Night of", "n", "Mean PAR",
                                           "Mean temp", "Slope", "Intercept", "R²", "p"])
    fits.attrs["slope_unit"] = f"mg/L per {x_unit}"
    if by_time:
        fits.attrs["intercept_note"] = " at 12:00 of the evening date"
    return fig, fits


def fits_table(fits: pd.DataFrame) -> str:
    rows = "".join(
        f"<tr><td>{r[1]}</td><td>{r[2]}</td><td>{r[3]}</td><td>{r[4]:.1f}</td>"
        f"<td>{r[5]:.2f}</td><td>{r[6]:+.4f}</td><td>{r[7]:.2f}</td><td>{r[8]:.2f}</td>"
        f"<td>{_fmt_p(r[9])}</td></tr>" for r in fits.itertuples())
    unit = fits.attrs.get("slope_unit", "")
    note = fits.attrs.get("intercept_note", "")
    return ("<table><tr><th>Series</th><th>Night of</th><th>n</th>"
            "<th>Mean night-time PAR (µmol m⁻² s⁻¹)</th>"
            "<th>Mean night-time water temp (°C)</th>"
            f"<th>Slope ({unit})</th><th>Intercept (mg/L{note})</th>"
            "<th>R²</th><th>p</th></tr>" + rows + "</table>")


# ----------------------------------------------------------------------------
# Sign-corrected Red PAR column some CR1000x files carry (added in Excel as the
# negative of PPFD_water_Red_Avg when the Red sensor reads negative). When a
# season has it, it is used for Red PAR in every plot.
RED_PAR_CORRECTED = "CR1000x | PPFD_Corr_Red"


def use_present_columns(df: pd.DataFrame) -> bool:
    """Drop loggers/sensors this season does not have from the column lists.
    Returns True when the corrected Red PAR column is used."""
    corrected = RED_PAR_CORRECTED in df.columns
    if corrected:
        PAR_WATER["PPFD_water_Red_Avg"] = RED_PAR_CORRECTED
    for d in (WATER_TEMP, DO_COLS, PAR_WATER):
        for key in [k for k, col in d.items() if col not in df.columns]:
            del d[key]
    for colour in ("Blue", "Red"):
        par = PAR_WATER.get(f"PPFD_water_{colour}_Avg")
        do = DO_COLS.get(f"Cat {colour}")
        if par and do and f"Cat {colour}" in WATER_TEMP:
            PAR_DO_PAIRS[colour] = (par, do)
    return corrected


def main() -> None:
    global PAR_WATER_EXCLUDE_UNTIL
    ap = argparse.ArgumentParser(description="Statistics and plots for one season.")
    ap.add_argument("season", help="season folder, e.g. 2026Fall")
    folder = Path(ap.parse_args().season)
    if not folder.is_absolute():
        folder = BASE / folder
    in_file = folder / "Output" / "Combined_Data.csv"
    out_csv = folder / "Output" / "Combined_Data_Analysis.csv"
    out_html = folder / "Output" / "Plots.html"
    if not in_file.exists():
        raise SystemExit(f"{in_file} not found; run process_data.py first.")
    settings_file = folder / "settings.json"
    settings = (json.loads(settings_file.read_text(encoding="utf-8"))
                if settings_file.exists() else {})
    if settings.get("par_water_exclude_until"):
        PAR_WATER_EXCLUDE_UNTIL = pd.Timestamp(settings["par_water_exclude_until"])

    df = pd.read_csv(in_file, parse_dates=["Timestamp"])
    red_corrected = use_present_columns(df)
    red_note = ("<p class=\"note\">Red PAR in all plots is the sign-corrected column "
                "PPFD_Corr_Red (the negative of PPFD_water_Red_Avg), labelled "
                "PPFD_water_Red_Avg.</p>" if red_corrected else "")
    loggers = list(WATER_TEMP)
    logger_list = (", ".join(loggers[:-1]) + " and " + loggers[-1]
                   if len(loggers) > 1 else "".join(loggers))

    # new / renamed columns
    df[AVG_WATER] = df[list(WATER_TEMP.values())].mean(axis=1)
    df = df.rename(columns={AIR_TEMP_OLD: AIR_TEMP})
    df.to_csv(out_csv, index=False, date_format="%Y-%m-%d %H:%M:%S")
    print(f"Wrote {out_csv}")

    # statistics: every 5-minute record, then daily means
    daily = df.set_index("Timestamp")[list(WATER_TEMP.values())].resample("D").mean()
    stats_html = (compare_loggers(df, "All 5-minute records")
                  + compare_loggers(daily, "Daily means"))

    t = df["Timestamp"]
    if PAR_AIR[1] in df.columns:
        NIGHT_PERIODS.extend(dark_periods(t, df[PAR_AIR[1]]))
    ts_figs = [temperature_ts(df, t), do_ts(df, t), par_ts(df, t), par_water_ts(df, t)]
    # plotly.js is embedded once, with the first plot on the page
    ts_html = "".join(f.to_html(full_html=False, include_plotlyjs=(i == 0))
                      for i, f in enumerate(ts_figs))
    exo_figs = exo2_ts(df, t)
    if exo_figs:
        exo_html = (
            "<h2>Exo2 sonde over time</h2>\n<p class=\"note\">One plot per Exo2 field "
            "with any non-zero value; fields that are all zero are left out. Time ticks "
            "every 8 hours along the bottom; dates along the top.</p>\n"
            "<div class=\"plot\">"
            + "".join(f.to_html(full_html=False, include_plotlyjs=False) for f in exo_figs)
            + "</div>")
    else:
        exo_html = ""
    scatter_fig, fits = par_do_scatter(df, t)
    scatter_html = scatter_fig.to_html(full_html=False, include_plotlyjs=False)
    fits_html = fits_table(fits)
    time_fig, time_fits = night_panels(df, t, x_mode="time")
    time_html = time_fig.to_html(full_html=False, include_plotlyjs=False)
    time_fits_html = fits_table(time_fits)

    period = f"{df['Timestamp'].min():%Y-%m-%d %H:%M} to {df['Timestamp'].max():%Y-%m-%d %H:%M}"
    page = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>TSU Farm Pond Data Plots</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
 body {{ font-family: Segoe UI, Arial, sans-serif; max-width: 1150px; margin: 24px auto;
        padding: 0 16px; color: #222; background: #fff; }}
 table {{ border-collapse: collapse; margin: 8px 0 20px; }}
 th, td {{ border: 1px solid #ccc; padding: 4px 10px; text-align: left; }}
 th {{ background: #f2f2f2; }}
 .note {{ color: #555; font-size: 0.92em; }}
 .plot {{ margin: 28px 0; }}
</style></head><body>
<h1>TSU Farm Pond data: {period}</h1>
<p class="note">Source: Output/Combined_Data.csv, {len(df)} records at 5-minute intervals.
Click legend entries to hide or show series.</p>

<h2>Are the water-temperature loggers different?</h2>
<p class="note">Loggers: {logger_list}. With three or more loggers, a Friedman test
(paired, non-parametric) checks for any difference; pairs are compared with Wilcoxon
signed-rank tests with Bonferroni correction; significance level α = {ALPHA}. Consecutive 5-minute readings are not independent,
so p-values from all records overstate significance; the daily-mean test is the
more conservative check. Compare the mean differences with the loggers' stated
accuracy (miniDOT: ±0.1 °C) to judge whether a difference matters in practice.</p>
{stats_html}
<p class="note">{AVG_WATER} is the mean of {logger_list} at each time.</p>

<h2>Plots over time</h2>
{red_note}
<p class="note">Time ticks every 8 hours along the bottom; dates along the top, centred on
each day, with darker gridlines at midnight. Shaded bands mark night: periods of at
least {MIN_DARK.seconds // 3600} h when air PAR density was below {DARK_AIR_PAR:g}
µmol m⁻² s⁻¹. Drag across a plot to zoom in, double-click to reset.</p>
<div class="plot">{ts_html}</div>

{exo_html}

<h2>Night-time dissolved oxygen vs. PAR</h2>
<p class="note">Each point pairs the underwater PAR sensor and the dissolved-oxygen
logger of the same colour at the same date and time (Blue: PPFD_water_Blue_Avg with
Cat Blue DO; Red: PPFD_water_Red_Avg with Cat Red DO). Only readings between sunset
and sunrise are plotted (computed for {SITE_LAT}° N, {abs(SITE_LON)}° W, local time),
and only pairs with PAR greater than {MIN_PAR} µmol m⁻² s⁻¹ are included. Each night is a separate series, labelled
with the date of its evening, with a least-squares best-fit line. Series are
coloured by that night's mean water temperature from the same logger (blue = coldest,
red = warmest; see the colour bar). Click a date in the legend to hide or show that
night in both panels.</p>
<div class="plot">{scatter_html}</div>
<h3>Best-fit lines</h3>
{fits_html}

<h2>Night-time dissolved oxygen vs. time of night</h2>
<p class="note">Same readings as the plot above (sunset to sunrise, PAR &gt; {MIN_PAR}),
with time of night on the x-axis instead of PAR. Each night is a separate series,
labelled with the date of its evening and coloured by its mean water temperature
(blue = coldest, red = warmest; see the colour bar); the x-axis runs from evening on the left to
the next morning on the right. The best-fit slope is the average change in dissolved
oxygen per hour over that night.</p>
<div class="plot">{time_html}</div>
<h3>Best-fit lines</h3>
{time_fits_html}
</body></html>"""
    out_html.write_text(page, encoding="utf-8")
    print(f"Wrote {out_html}")


if __name__ == "__main__":
    main()
