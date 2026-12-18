"""Helpers for separating CLI audit output from process-level narration."""

import os


VERBOSE = os.environ.get('ACAWLR_VERBOSE', '0').strip().lower() in {
    '1', 'true', 'yes', 'on'
}


def vprint(*args, **kwargs):
    """Print optional process detail when ``ACAWLR_VERBOSE=1``."""
    if VERBOSE:
        print(*args, **kwargs)
