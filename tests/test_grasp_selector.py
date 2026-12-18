"""Tests for ml/grasp_selector.py"""

import numpy as np
import pytest

from ml.grasp_selector import GraspSelector, rank_grasps


def test_starts_at_first_guess():
    ranking = ["palmar", "bi_digit", "tri_digit", "lateral"]
    grasp_selector = GraspSelector(ranking=ranking)

    assert grasp_selector.current() == ranking[0]


def test_switch_moves_to_next_guess():
    ranking = ["palmar", "bi_digit", "tri_digit", "lateral"]
    grasp_selector = GraspSelector(ranking=ranking)

    assert grasp_selector.switch() == ranking[1]
    assert grasp_selector.current() == ranking[1]


def test_switch_index_wraps_back_to_first_at_the_end():
    ranking = ["palmar", "bi_digit", "tri_digit", "lateral"]
    grasp_selector = GraspSelector(ranking=ranking)

    for _ in range(len(ranking)):
        grasp_selector.switch()

    assert grasp_selector.current() == ranking[0]


def test_empty_ranking_raises_value_error():
    with pytest.raises(ValueError, match="ranking list"):
        GraspSelector([])


def test_grasp_selector_copies_ranking_list():
    ranking = ["palmar", "bi_digit", "tri_digit", "lateral"]
    grasp_selector = GraspSelector(ranking=ranking)

    ranking[0] = "not_correct"

    assert grasp_selector.current() == "palmar"


def test_rank_grasps_gives_correct_order_of_classes():
    logits = np.array([0.2, -1.0, 1.0, 2.2])
    classes = ["palmar", "bi_digit", "tri_digit", "lateral"]

    ranking = rank_grasps(logits=logits, classes=classes)

    assert ranking == ["lateral", "tri_digit", "palmar", "bi_digit"]


def test_rank_grasps_raises_value_error_on_empty_logits():
    with pytest.raises(ValueError, match="logits array"):
        rank_grasps(logits=np.array([]), classes=["palmar", "lateral"])


def test_rank_grasps_raises_value_error_on_empty_classes():
    with pytest.raises(ValueError, match="classes list"):
        rank_grasps(logits=np.array([0.2, 1.0]), classes=[])


def test_rank_grasps_raises_value_error_on_mismatch_in_length_of_logits_and_classes():
    with pytest.raises(ValueError, match="logits and classes"):
        rank_grasps(logits=np.array([0.2, 1.0, -1.3]), classes=["palmar", "lateral"])
