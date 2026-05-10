import numpy as np


def binary_confusion_matrix(y_true, y_pred):
    y_true = np.where(np.asarray(y_true).ravel() >= 0, 1, -1)
    y_pred = np.where(np.asarray(y_pred).ravel() >= 0, 1, -1)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == -1) & (y_pred == -1)))
    fp = int(np.sum((y_true == -1) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == -1)))
    return {"TP": tp, "TN": tn, "FP": fp, "FN": fn, "matrix": np.array([[tn, fp], [fn, tp]], dtype=int)}


def multiclass_confusion_matrix(y_true, y_pred, num_classes):
    matrix = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(np.asarray(y_true, dtype=int), np.asarray(y_pred, dtype=int)):
        matrix[int(t), int(p)] += 1
    return matrix


def accuracy_score(y_true, y_pred):
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    return float(np.mean(y_true == y_pred)) if y_true.size else 0.0


def sensitivity_score(y_true, y_pred):
    cm = binary_confusion_matrix(y_true, y_pred)
    den = cm["TP"] + cm["FN"]
    return float(cm["TP"] / den) if den else 0.0


def specificity_score(y_true, y_pred):
    cm = binary_confusion_matrix(y_true, y_pred)
    den = cm["TN"] + cm["FP"]
    return float(cm["TN"] / den) if den else 0.0


def precision_score(y_true, y_pred):
    cm = binary_confusion_matrix(y_true, y_pred)
    den = cm["TP"] + cm["FP"]
    return float(cm["TP"] / den) if den else 0.0


def f1_score(y_true, y_pred):
    p = precision_score(y_true, y_pred)
    r = sensitivity_score(y_true, y_pred)
    return float(2 * p * r / (p + r)) if (p + r) else 0.0


def binary_metrics(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "sensitivity": sensitivity_score(y_true, y_pred),
        "specificity": specificity_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "f1_score": f1_score(y_true, y_pred),
    }
