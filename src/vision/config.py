"""Configuration for the FreshSense vision models (owner: Clara)."""
from __future__ import annotations

import re

IMG_SIZE = 224          # input resolution expected by MobileNetV2 / EfficientNetB0
BATCH_SIZE = 32
SEED = 42
VAL_SPLIT = 0.15        # carved out of the train folder

HEAD_EPOCHS = 10        # stage 1: train the new classifier head, backbone frozen (as in Clara's run)
FINE_TUNE_EPOCHS = 5    # stage 2: unfreeze the top of the backbone (as in Clara's run)
HEAD_LR = 1e-3          # NOTE: the stage-1 learning rate of Clara's run was not recorded
FINE_TUNE_LR = 1e-5     # read from the saved models (Adam, 1e-5)
# last 30 backbone layers unfrozen, as read from the saved models:
#   MobileNetV2 from block_13_project_BN (index 124/154), EfficientNetB0 from block6d_expand_bn (208/238)
FINE_TUNE_AT = {"mobilenetv2": 124, "efficientnetb0": 208}

ARCHS = ("mobilenetv2", "efficientnetb0")

_FOOD_ALIASES = {"apples": "apple", "oranges": "orange", "bananas": "banana",
                 "tomatoes": "tomato", "capsicum": "bell_pepper", "strawberries": "strawberry"}


def parse_class(name: str) -> tuple[str, str]:
    """Map a dataset folder name to (food, freshness).

    Works with Kalluri's 'freshapples' / 'rottenbanana', and with
    'fresh_apple', 'Rotten Orange', 'stale_tomato'... layouts.
    """
    n = name.lower().strip()
    m = re.match(r"^(fresh|rotten|stale)[\s_\-]*(.+)$", n)
    if not m:
        return n, "unknown"
    state, food = m.groups()
    food = food.strip(" _-")
    food = _FOOD_ALIASES.get(food, food)
    return food, ("fresh" if state == "fresh" else "spoiled")
