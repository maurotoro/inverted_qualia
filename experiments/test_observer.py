"""Make Observers that cluster colors in an internally consistent way.

The Observer learns 3 clusterings, an ML version of assigning one label to
an observation: "perception as discrimination", one clustering per Color
space. Each is an instance of a k-means clustering, trained with 9-color
clusters, with 21 examples of each, and evaluated on 5 non observed
examples. We repeat the process to evaluate the consistency of the results.

The undetectability experiment itself is tracked in issue #4.
"""
from pathlib import Path

from inverted_qualia.observer import Observer


def instantiate_observers(ftoken_color: Path = Path("assets/rgb.txt")) -> list[Observer]:
    return [Observer(ftoken_color)]


def train_observers():
    pass


def eval_observers():
    pass


def results_consistency():
    pass
