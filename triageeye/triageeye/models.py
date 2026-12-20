from dataclasses import dataclass, field
from typing import Any, Dict, Tuple

Box = Tuple[int, int, int, int]  # x1, y1, x2, y2

VEHICLES = {"car", "bus", "truck", "motorcycle", "bicycle"}
TWO_WHEELERS = {"motorcycle", "bicycle"}


@dataclass
class Detection:
    cls: str
    box: Box
    conf: float = 1.0


@dataclass
class Event:
    kind: str                      # "crash" | "person_down" | "fire"
    t: float                       # video/clock time when confirmed
    data: Dict[str, Any] = field(default_factory=dict)
