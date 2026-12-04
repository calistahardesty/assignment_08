"""
classify.py — why did each visit happen?  **You design this one.**

Every visit gets one of the five reasons in settings.REASONS:

    on the way to work   stopped on the trip from home to work
    during work          a break from work, near work
    on the way home      stopped on the trip from work to home
    near home            near where they live (weekends, mornings off, evenings)
    other                none of these: an event, shopping, visiting a friend

Nobody told us the reasons. You decide which features matter and where the
cut-offs go, then check your rules against the survey with the scorer
(`python code/check_score.py`). Look at your results on the charts, too: if
"on the way to work" visits show up at 2 p.m., your rules are off.

The baseline used only the clock (about 76%). These rules add *place*: a
commute visit has to be on the way (a small detour), a "during work" visit has
to be near work, and a visit that is none of those is "near home" only when the
shop really is near home — otherwise it is "other". A member with no Work can
never have a workday reason.

Keep your cut-offs in named constants at the top of this file, like these, so
they are easy to find and change.
"""

import numpy as np
import pandas as pd

from .settings import (
    DURING_WORK,
    NEAR_HOME,
    ON_THE_WAY_HOME,
    ON_THE_WAY_TO_WORK,
    OTHER,
)

# --- When ---------------------------------------------------------------------------
WORK_STARTS_BY = 10.0     # hour: weekday visits before this are the commute in
WORK_ENDS_BY = 15.5       # hour: weekday visits before this are during work
EVENING_ENDS_BY = 19.5    # hour: weekday visits before this are the commute home

# --- Where --------------------------------------------------------------------------
ON_THE_WAY_KM = 1.0       # detour: a shop adding less than this is on the commute
NEAR_WORK_KM = 1.5        # d_work: a shop closer than this is near work
NEAR_HOME_KM = 3.0        # d_home: a shop closer than this is near home


def classify_visits(visits: pd.DataFrame) -> pd.DataFrame:
    """`visits` (from add_features) with a new `reason` column: one of the five
    reasons in settings.REASONS for every row.

    A new DataFrame, same rows in the same order; `visits` is not changed.

    `np.select` checks the conditions in order and gives each row the reason of
    the first one that is true, or the default. Comparisons with a missing
    value (no Work: `detour` and `d_work` are NaN) are False, so members with no
    Work fall through to "near home" or "other".
    """
    result = visits.copy()
    weekday = result["weekday"]
    hour = result["hour"]
    has_work = result["has_work"]

    on_the_way = has_work & (result["detour"] < ON_THE_WAY_KM)
    near_work = has_work & (result["d_work"] < NEAR_WORK_KM)
    near_home = result["d_home"] < NEAR_HOME_KM

    morning = weekday & (hour < WORK_STARTS_BY)
    workday = weekday & (hour >= WORK_STARTS_BY) & (hour < WORK_ENDS_BY)
    evening = weekday & (hour >= WORK_ENDS_BY) & (hour < EVENING_ENDS_BY)

    result["reason"] = np.select(
        [
            morning & on_the_way,
            workday & near_work,
            evening & on_the_way,
            near_home,
        ],
        [ON_THE_WAY_TO_WORK, DURING_WORK, ON_THE_WAY_HOME, NEAR_HOME],
        default=OTHER,
    )
    return result
