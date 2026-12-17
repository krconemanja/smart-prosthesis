"""Tests for ml/grasp_selector.py"""

import pytest

from ml.grasp_selector import GraspSelector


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
    with pytest.raises(ValueError):
        GraspSelector([])


def test_grasp_selector_copies_ranking_list():
    ranking = ["palmar", "bi_digit", "tri_digit", "lateral"]
    grasp_selector = GraspSelector(ranking=ranking)

    ranking[0] = "not_correct"

    assert grasp_selector.current() == "palmar"
