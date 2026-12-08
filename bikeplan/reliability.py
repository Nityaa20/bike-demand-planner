"""Honest uncertainty: flag days that look unlike what the model has seen, using ONLY
information available at forecast time (calendar, weather forecast, past demand), and
calibrate prediction bands from past (pre-test) forecast errors."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from .explain import WEEKDAYS, n_fmt

LEVELS = ["High", "Medium", "Low"]
GROUP_OF = {"holiday": "daytype", "near_holiday": "daytype", "wet": "sky", "heavy": "sky", "temp": "temp",
            "wind": "air", "shock": "level", "lastweek": "pattern"}
BLIND = {"daytype": "holidays", "sky": "rain or snow", "temp": "temperature", "air": "wind",
         "level": "recent days' demand", "pattern": "earlier weeks"}


class ReliabilityAssessor:
    def __init__(self, F: pd.DataFrame):
        self.F = F
        d = F.index.normalize()
        self.daily = pd.DataFrame({
            "temp": (F["temp"] * C.TEMP_MAX_C).groupby(d).mean(),
            "wind": (F["windspeed"] * C.WIND_MAX).groupby(d).mean(),
            "wet": (F["weathersit"] >= 3).groupby(d).mean(),
            "hol": F["holiday"].groupby(d).max(),
            "total": F["y"].groupby(d).sum(),
        })
        self.daily["doy"] = self.daily.index.dayofyear

    def _hist(self, day):
        return self.daily[self.daily.index < day]

    def assess(self, day, feats: pd.DataFrame, used: set, ctx: dict, model_is_pattern_copy=False) -> dict:
        day = pd.Timestamp(day).normalize()
        H = self._hist(day)
        wd = WEEKDAYS[day.dayofweek]
        flags = []

        def add(key, sev, text):
            g = GROUP_OF.get(key)
            if g is not None and g not in used:
                sev += 1
                text += f" This method does not take {BLIND[g]} into account at all."
            flags.append(dict(key=key, severity=sev, text=text))

        if int(feats["holiday"].max()) == 1:
            n = int(((H["hol"] == 1) & (H.index.dayofweek < 5)).sum())
            add("holiday", 2, f"It is a public holiday. Holidays are rare — only {n} holiday weekdays in the history — "
                              f"and they behave very differently from normal days.")
        elif int(feats["near_holiday"].max()) == 1:
            n = int((H["hol"].shift(1).fillna(0) + H["hol"].shift(-1).fillna(0) > 0).sum())
            add("near_holiday", 1, f"The day is right next to a public holiday, when travel habits shift; the history has "
                                    f"only {n} such days.")
        in_ye = (day.month == 12 and day.day >= 24) or (day.month == 1 and day.day == 1)
        if in_ye:
            hm = H.index
            n = int(((hm.month == 12) & (hm.day >= 24) | (hm.month == 1) & (hm.day == 1)).sum())
            flags.append(dict(key="yearend", severity=1,
                              text=f"It falls in the Christmas–New Year period, when demand typically drops sharply; "
                                   f"the model has seen this period only {n} times (one year)."))
        yp, tp = ctx["y_prev"], ctx["typ_prev"]
        if tp > 0 and np.isfinite(yp):
            r = yp / tp
            sev = 2 if (r < 0.35 or r > 2.2) else (1 if (r < 0.6 or r > 1.5) else 0)
            if sev:
                add("shock", sev, f"Yesterday was far from normal ({n_fmt(yp)} rentals vs about {n_fmt(tp)} on a typical "
                                  f"{ctx['prev_wd']}), so something unusual is affecting demand and the forecast is less certain.")
        yl, tl = ctx["y_lw"], ctx["typ_lw"]
        lw_hol = bool(self.daily["hol"].get(day - pd.Timedelta(days=7), 0) == 1)
        if tl > 0:
            r = yl / tl
            if lw_hol or r < 0.6 or r > 1.5:
                sev = 2 if model_is_pattern_copy else 1
                why = "a public holiday" if lw_hol else "much " + ("quieter" if r < 1 else "busier") + " than usual"
                add("lastweek", sev, f"The same weekday last week was {why}; forecasts that lean on last week's pattern inherit that.")
        share_wet = float((feats["weathersit"] >= 3).mean())
        if int((feats["weathersit"] == 4).sum()) >= 3:
            n_hours = int((self.F[self.F.index < day]["weathersit"] == 4).sum())
            add("heavy", 2, f"Heavy rain or snow is forecast for several hours; the model has seen only {n_hours} such forecast hours in its history.")
        elif share_wet >= 0.6:
            share = float((H["wet"] >= 0.6).mean() * 100)
            add("wet", 1, f"Rain or snow is forecast for most of the day. Only about {share:.0f}% of past days looked like this, "
                          f"and wet days are harder to predict.")
        if len(H):
            near = H[(np.abs(H["doy"] - day.dayofyear) <= 30) | (np.abs(H["doy"] - day.dayofyear) >= 335)]
            t = float(feats["temp"].mean() * C.TEMP_MAX_C)
            if len(near) >= 20:
                pct = float((near["temp"] < t).mean() * 100)
                if pct <= 3 or pct >= 97:
                    add("temp", 1, f"The forecast temperature ({t:.0f}°C) is unusually {'cold' if pct <= 3 else 'warm'} for the "
                                    f"time of year (more extreme than {max(pct, 100 - pct):.0f}% of comparable past days).")
            wv = float(feats["windspeed"].mean() * C.WIND_MAX)
            if wv > H["wind"].quantile(0.95):
                add("wind", 1, f"The forecast wind ({wv:.0f} km/h) is stronger than on 95% of past days.")

        total = sum(f["severity"] for f in flags)
        worst = max([f["severity"] for f in flags], default=0)
        level = "Low" if (worst >= 2 or total >= 3) else ("Medium" if total >= 1 else "High")
        if level == "High":
            text = "This looks like a normal day: the conditions are ones the model has seen many times."
        else:
            lead = "Less reliable than usual" if level == "Low" else "Some caution advised"
            text = f"{lead}. " + " ".join(f["text"] for f in sorted(flags, key=lambda f: -f["severity"]))
        return dict(level=level, score=total, flags=flags, text=text)


# ----------------------------------------------------------------------------- calibration
def calibrate_bands(df: pd.DataFrame, level_by_day: dict, q=(0.10, 0.90), min_hours=120) -> dict:
    """df: rolling forecasts (index ts; y, yhat) from BEFORE the test period.
    Relative residual r = (y - yhat)/(yhat + 20); the 10th/90th percentiles of r give an
    80% band, separately for High / Medium / Low confidence days."""
    day = df.index.normalize()
    lv = pd.Series([level_by_day[d] for d in day], index=df.index)
    r = (df["y"] - df["yhat"]) / (df["yhat"] + 20.0)
    out = {}
    for L in LEVELS:
        rr = r[lv == L]
        if len(rr) >= min_hours:
            out[L] = dict(lo=float(rr.quantile(q[0])), hi=float(rr.quantile(q[1])), n=int(len(rr)), widened=False)
    base = out.get("High") or dict(lo=float(r.quantile(q[0])), hi=float(r.quantile(q[1])), n=int(len(r)), widened=False)
    out.setdefault("High", base)
    prev = out["High"]
    for L, f in (("Medium", 1.25), ("Low", 1.5)):          # too few examples -> widen the next-better band
        if L not in out:
            out[L] = dict(lo=prev["lo"] * f, hi=prev["hi"] * f, n=int((lv == L).sum()), widened=True)
        prev = out[L]
    return out


def band(yhat, cal_level: dict):
    yhat = np.asarray(yhat, float)
    lo = np.clip(yhat + cal_level["lo"] * (yhat + 20), 0, None)
    hi = yhat + cal_level["hi"] * (yhat + 20)
    return lo, hi
