import pytest

from ml.evaluate import confusion_matrix, per_class_accuracy


def test_confusion_matrix_rows_are_true_and_columns_are_predicted():
    matrix = confusion_matrix(
        true_labels=[0, 0, 1, 2], predicted_labels=[0, 1, 1, 0], num_classes=3
    )

    assert matrix == [[1, 1, 0], [0, 1, 0], [1, 0, 0]]


def test_per_class_accuracy_returns_none_for_empty_rows():
    matrix = [[2, 0, 1], [0, 0, 0], [1, 2, 1]]

    accuracies = per_class_accuracy(matrix=matrix)

    assert accuracies[0] == pytest.approx(2 / 3)
    assert accuracies[1] is None
    assert accuracies[2] == pytest.approx(0.25)
