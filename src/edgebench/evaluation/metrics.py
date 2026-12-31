from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def classification_metrics(y_true: list[int], y_pred: list[int], num_classes: int = 37):
    labels = list(range(num_classes))

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "report": classification_report(
            y_true,
            y_pred,
            labels=labels,
            output_dict=True,
            zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }
