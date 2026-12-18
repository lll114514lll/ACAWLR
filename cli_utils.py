#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""CLI-only stream configuration helpers."""

import sys


def configure_windows_utf8(platform=None, stdout=None, stderr=None):
    """Use UTF-8 for Windows CLI streams without affecting library imports."""
    platform = sys.platform if platform is None else platform
    if platform != 'win32':
        return False
    configured = False
    for stream in (sys.stdout if stdout is None else stdout,
                   sys.stderr if stderr is None else stderr):
        reconfigure = getattr(stream, 'reconfigure', None)
        if callable(reconfigure):
            try:
                reconfigure(encoding='utf-8', errors='replace')
                configured = True
            except (AttributeError, ValueError, OSError):
                pass
    return configured
