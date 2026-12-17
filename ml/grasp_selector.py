"""Step through the classifier's grasp guesses, from most to least likely."""

import numpy as np


class GraspSelector:
    """Hold one frozen ranking of grasps and the guess currently proposed.

    Make a new selector for every new grasp attempt, so the ranking stays
    fixed while the user switches, even though the camera keeps running.
    The ranking is copied, so later changes to the caller's list don't
    affect it. Switching past the last guess wraps around to the first.
    """

    def __init__(self, ranking: list[str]):
        """Start at the first (most likely) grasp. Raise ValueError if ranking is empty."""

        if len(ranking) == 0:
            raise ValueError("The ranking list must have at least one entry.")

        self.ranking = list(ranking)
        self.index = 0

    def current(self) -> str:
        """Return the grasp proposed right now."""

        return self.ranking[self.index]

    def switch(self) -> str:
        """Move to the next most likely grasp and return it."""

        self.index = (self.index + 1) % len(self.ranking)
        return self.ranking[self.index]


def rank_grasps(logits: np.ndarray, classes: list[str]) -> list[str]:
    """Return a ranking list of most to least likely grasp class."""

    if len(logits) == 0:
        raise ValueError("The logits array must have at least one element.")
    if len(classes) == 0:
        raise ValueError("The classes list must have at least one element.")
    if len(logits) != len(classes):
        raise ValueError("Number of logits and classes must be the same.")

    sorted_indices = np.argsort(-logits)

    return [classes[index] for index in sorted_indices]
