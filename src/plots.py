import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns


def plot_spiral_scatter(X, y, path):
    plt.figure(figsize=(7, 6))
    labels = np.where(np.asarray(y).ravel() >= 0, 1, -1)
    plt.scatter(X[labels == -1, 0], X[labels == -1, 1], s=18, label="Classe -1", alpha=0.75)
    plt.scatter(X[labels == 1, 0], X[labels == 1, 1], s=18, label="Classe +1", alpha=0.75)
    plt.title("Distribuição inicial do spiral_d")
    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_confusion_matrix(matrix, labels, title, path):
    plt.figure(figsize=(max(5, len(labels) * 0.45), max(4, len(labels) * 0.4)))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.title(title)
    plt.xlabel("Predito")
    plt.ylabel("Real")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_learning_curve(curve, title, path):
    plt.figure(figsize=(7, 4))
    if curve is None or len(curve) == 0:
        curve = [0.0]
    plt.plot(np.arange(1, len(curve) + 1), curve)
    plt.title(title)
    plt.xlabel("Época/iteração")
    plt.ylabel("Erro/Loss")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_boxplot(values_by_model, metric, title, path):
    labels = list(values_by_model.keys())
    data = [values_by_model[k] for k in labels]
    plt.figure(figsize=(8, 5))
    sns.boxplot(data=data)
    plt.xticks(np.arange(len(labels)), labels, rotation=20)
    plt.ylabel(metric)
    plt.ylim(-0.02, 1.02)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_decision_boundary(model, X, y, mean, std, title, path):
    x_min, x_max = X[:, 0].min() - 1.0, X[:, 0].max() + 1.0
    y_min, y_max = X[:, 1].min() - 1.0, X[:, 1].max() + 1.0
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 180), np.linspace(y_min, y_max, 180))
    grid = np.c_[xx.ravel(), yy.ravel()]
    grid_norm = (grid - mean) / std
    pred = model.predict(grid_norm).reshape(xx.shape)
    plt.figure(figsize=(7, 6))
    plt.contourf(xx, yy, pred, levels=[-2, 0, 2], alpha=0.25, cmap="coolwarm")
    labels = np.where(np.asarray(y).ravel() >= 0, 1, -1)
    plt.scatter(X[labels == -1, 0], X[labels == -1, 1], s=16, label="Classe -1", alpha=0.75)
    plt.scatter(X[labels == 1, 0], X[labels == 1, 1], s=16, label="Classe +1", alpha=0.75)
    plt.title(title)
    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_recfac_samples(images, labels, class_names, path, max_images=20):
    n = min(max_images, len(images))
    cols = 5
    rows = int(np.ceil(n / cols))
    plt.figure(figsize=(cols * 2.0, rows * 2.2))
    for i in range(n):
        plt.subplot(rows, cols, i + 1)
        plt.imshow(images[i], cmap="gray")
        plt.title(class_names[int(labels[i])], fontsize=8)
        plt.axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
