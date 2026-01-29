# labels.py
"""
Central place for gesture label names and small helpers.

We keep labels as plain strings so they're easy to print and overlay.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional


# Canonical gesture labels
UNKNOWN = "UNKNOWN"
WAVING_FOR_HELP = "WAVING_FOR_HELP"
POINT_LEFT = "POINT_LEFT"
POINT_RIGHT = "POINT_RIGHT"


# Optional: for debugging / overlay styling (BGR for OpenCV)
# Feel free to change these later.
LABEL_COLORS_BGR = {
    UNKNOWN: (200, 200, 200),
    WAVING_FOR_HELP: (0, 255, 255),
    POINT_LEFT: (0, 255, 0),
    POINT_RIGHT: (0, 255, 0),
}


def is_pointing(label: str) -> bool:
    return label in (POINT_LEFT, POINT_RIGHT)


def is_help(label: str) -> bool:
    return label == WAVING_FOR_HELP


@dataclass(frozen=True)
class GestureResult:
    """
    Optional structured output for the rules engine later.
    """
    label: str
    confidence: float = 0.0
    arm: Optional[str] = None  # "L"/"R" if relevant
