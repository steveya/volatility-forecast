import numpy as np
import pandas as pd
from pandas.tseries.holiday import AbstractHolidayCalendar
from pandas.tseries.offsets import CustomBusinessDay
from pandas_market_calendars import MarketCalendar


_Calendar = MarketCalendar | AbstractHolidayCalendar | np.busdaycalendar | None


def business_day_offset(calendar: _Calendar) -> CustomBusinessDay:
    if isinstance(calendar, MarketCalendar):
        return calendar.holidays()
    if isinstance(calendar, AbstractHolidayCalendar):
        return CustomBusinessDay(holidays=calendar.holidays())
    return CustomBusinessDay(calendar=calendar)


def get_closest_next_business_day(
    date: pd.Timestamp, calendar: _Calendar
) -> pd.Timestamp:
    custom_bday = business_day_offset(calendar)
    ts = pd.Timestamp(date)
    result = ts - custom_bday + custom_bday
    if isinstance(date, pd.Timestamp):
        return result
    return result.date()


def get_closest_prev_business_day(
    date: pd.Timestamp, calendar: _Calendar
) -> pd.Timestamp:
    custom_bday = business_day_offset(calendar)
    ts = pd.Timestamp(date)
    result = ts + custom_bday - custom_bday
    if isinstance(date, pd.Timestamp):
        return result
    return result.date()
