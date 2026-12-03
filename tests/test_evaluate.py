from ml.evaluate import confusion_matrix


def test_confusion_matrix_rows_are_true_and_columns_are_predicted():
    matrix = confusion_matrix(
        true_labels=[0, 0, 1, 2], predicted_labels=[0, 1, 1, 0], num_classes=3
    )

    assert matrix == [[1, 1, 0], [0, 1, 0], [1, 0, 0]]
