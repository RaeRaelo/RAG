"""Dataset retrieval and answer evaluation utilities."""
from src.models import MinimalSource
import math


def iou(a: MinimalSource, b: MinimalSource) -> float:
    intersection = (min(a.last_character_index, b.last_character_index) -
                    max(a.first_character_index, b.first_character_index))
    if intersection < 0:
        intersection = 0
    union = 