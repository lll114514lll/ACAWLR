"""Shared normalization for workbook drillhole identifiers."""

from __future__ import annotations

import pandas as pd


def normalize_hole_id(value):
    if pd.isna(value):
        return ''
    text = str(value).strip()
    if text.endswith('.0'):
        try:
            number = float(text)
        except ValueError:
            pass
        else:
            if number.is_integer():
                text = str(int(number))
    return text.casefold()
