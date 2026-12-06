"""
Plot the 94 Å degradation correction that aiapy computes from the JSOC table
(``aia.response``) against the one from the SSW table, to show the effect of
the two records JSOC holds of each 94 Å epoch in version 10.

Usage: python degradation_94_jsoc.py <output.png>, with aiapy importable.
"""

import sys
import warnings

import matplotlib

matplotlib.use("agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np

import astropy.time
import astropy.units as u

from aiapy.calibrate import degradation
from aiapy.calibrate.utils import get_correction_table

warnings.simplefilter("ignore")

INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SURFACE = "#fcfcfb"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"

channel = 94 * u.AA
times = astropy.time.Time("2010-05-01") + np.arange(0, 16.6 * 365.25, 3) * u.day

jsoc = get_correction_table("JSOC")
ssw = get_correction_table("SSW")
v10 = jsoc[(jsoc["VER_NUM"] == 10) & np.isin(jsoc["WAVE_STR"], ["94_THIN", "94_THICK"])]
superseded_date = min(v10["DATE"])
# The newest record of each epoch, and only the superseded one where there are two
keys = list(zip(v10["WAVE_STR"], v10["T_START"].isot, strict=True))
newest_date = {}
for key, date in zip(keys, v10["DATE"], strict=True):
    newest_date[key] = max(newest_date.get(key, ""), date)
newest = v10[[date == newest_date[key] for key, date in zip(keys, v10["DATE"], strict=True)]]
oldest = v10[(v10["DATE"] == superseded_date)]


def through(table, wave_str):
    # aiapy main selects the 94_THIN rows, so relabel the rows wanted as 94_THIN
    rows = table[table["WAVE_STR"] == wave_str]
    rows["WAVE_STR"] = "94_THIN"
    return rows


def curve(table):
    return degradation(channel, times, correction_table=table).to_value(u.one)


correct = curve(ssw)
thin = curve(through(jsoc, "94_THIN"))
thick = curve(through(jsoc, "94_THICK"))
superseded = curve(through(oldest, "94_THIN"))
for wave_str in ("94_THIN", "94_THICK"):
    check = curve(through(newest, wave_str))
    print(f"{wave_str}: newest JSOC record vs SSW, max |ratio - 1| = {np.max(np.abs(check / correct - 1)):.1e}")
for name, values in (("94_THIN", thin), ("94_THICK", thick)):
    error = 100 * (values / correct - 1)
    print(f"{name}: aiapy with JSOC vs SSW, {error.min():.2f}% to {error.max():.2f}%")

epochs = sorted(set(v10[v10["WAVE_STR"] == "94_THIN"]["T_START"].to_datetime(leap_second_strict="silent")))
dates = times.to_datetime(leap_second_strict="silent")

plt.rcParams.update(
    {
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": INK_2,
        "axes.edgecolor": AXIS,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelcolor": INK_2,
        "ytick.labelcolor": INK_2,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
    }
)
fig, (top, bottom) = plt.subplots(2, 1, sharex=True, figsize=(9, 6.6), height_ratios=(3, 2), constrained_layout=True)
for ax in (top, bottom):
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for epoch in epochs[1:]:
        ax.axvline(epoch, color=GRID, linewidth=0.8, zorder=0)

band = {"linewidth": 6, "alpha": 0.4, "solid_capstyle": "butt"}
top.plot(dates, superseded, color=MUTED, **band, label=f"Superseded JSOC record ({superseded_date[:10]})")
top.plot(dates, correct, color=BLUE, **band, label="SSW V10 = newest JSOC record (2020-11-19),\nthrough either filter")
top.plot(dates, thin, color=ORANGE, linewidth=1.6, label="aiapy with the JSOC table, 94_THIN rows")
top.plot(dates, thick, color=AQUA, linewidth=1.6, linestyle=(0, (6, 2)), label="aiapy with the JSOC table, 94_THICK rows")
top.set_ylabel("Degradation correction")
top.set_title("AIA 94 Å degradation correction, version 10", loc="left", fontsize=11, color=INK)
top.legend(loc="upper right", frameon=False, fontsize=9, labelcolor=INK_2)

bottom.axhline(0, color=BLUE, **band)
bottom.plot(dates, 100 * (thin / correct - 1), color=ORANGE, linewidth=1.6, label="94_THIN rows")
bottom.plot(dates, 100 * (thick / correct - 1), color=AQUA, linewidth=1.6, linestyle=(0, (6, 2)), label="94_THICK rows")
bottom.set_ylabel("aiapy with the JSOC table,\ndifference from SSW (%)")
bottom.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=INK_2, ncols=2)
bottom.xaxis.set_major_locator(mdates.YearLocator(2))
bottom.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
bottom.set_xlim(dates[0], dates[-1])
bottom.text(
    0.995,
    0.04,
    "Light vertical lines: starts of the epochs",
    transform=bottom.transAxes,
    ha="right",
    va="bottom",
    fontsize=8,
    color=MUTED,
)
fig.savefig(sys.argv[1], dpi=150)
print("wrote", sys.argv[1])
