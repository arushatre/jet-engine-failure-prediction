"""First, simple input check: a sensor that repeats one value for longer than any did in training."""
import json
from pathlib import Path

LIMITS = Path(__file__).parents[1] / "artifacts" / "checks-v0.json"


def repeat_lengths(history, sensors):
    """How many cycles in a row each sensor has shown its current value."""
    engine = history["unit"]
    runs = {}
    for sensor in sensors:
        changed = (history[sensor] != history[sensor].shift()) | (engine != engine.shift())
        runs[sensor] = changed.groupby(changed.cumsum()).cumcount() + 1
    return history[[]].assign(**runs)


def build():
    from rul.data import load_train
    from rul.features import informative_sensors

    train = load_train()
    longest = repeat_lengths(train, informative_sensors(train)).max()
    LIMITS.write_text(json.dumps({"longest_repeat": longest.astype(int).to_dict()}, indent=2) + "\n")


if __name__ == "__main__":
    build()
