"""Step through the classifier's grasp guesses, from most to least likely."""


class GraspSelector:
    """Hold one frozen ranking of grasps and the guess currently proposed.

    Make a new selector for every new grasp attempt, so the ranking stays
    fixed while the user switches, even though the camera keeps running.
    The ranking is copied, so later changes to the caller's list don't
    affect it. Switching past the last guess wraps around to the first.
    """

    def __init__(self, ranking: list[str]):
        """Start at the first (most likely) grasp
        Raise ValueError if ranking is empty.
        """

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
