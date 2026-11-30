from __future__ import annotations

import argparse
import json
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import fetch_lfw_people
from sklearn.decomposition import PCA
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

from .common import output_dir


def main():
    parser = argparse.ArgumentParser(description="Activity 5: LFW eigenfaces, whitened PCA and RBF SVM")
    parser.add_argument("--out", help="Output folder; default sample_results/Activity_05/sample")
    parser.add_argument("--components", type=int, default=150)
    args = parser.parse_args()
    out = output_dir(5) if not args.out else __import__("pathlib").Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    print("Loading the LFW sample dataset (the first run downloads the dataset)...")
    people = fetch_lfw_people(min_faces_per_person=70, resize=.4, download_if_missing=True)
    X, y = people.data, people.target
    names = people.target_names
    h, w = people.images.shape[1:]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.2, random_state=42)
    n_components = min(args.components, X_train.shape[0] - 1, X_train.shape[1])
    started = time.perf_counter()
    pca = PCA(n_components=n_components, svd_solver="randomized", whiten=True, random_state=42)
    train_pca = pca.fit_transform(X_train)
    test_pca = pca.transform(X_test)
    pca_seconds = time.perf_counter() - started
    model = SVC(kernel="rbf", class_weight="balanced", random_state=42)
    started = time.perf_counter()
    model.fit(train_pca, y_train)
    predictions = model.predict(test_pca)
    svm_seconds = time.perf_counter() - started
    report = classification_report(y_test, predictions, target_names=names, output_dict=True, zero_division=0)
    (out / "classification_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (out / "classification_report.txt").open("w", encoding="utf-8") as f:
        f.write(classification_report(y_test, predictions, target_names=names, zero_division=0))
    variance = pca.explained_variance_ratio_.cumsum()
    needed_90 = int(np.searchsorted(variance, .90) + 1) if variance[-1] >= .90 else None
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(np.arange(1, len(variance) + 1), variance, color="#a76199", lw=2)
    ax.axhline(.90, color="#8070aa", ls="--", label="90% variance")
    if needed_90:
        ax.axvline(needed_90, color="#d398be", ls=":", label=f"{needed_90} components")
    ax.set(xlabel="Number of principal components", ylabel="Cumulative explained variance", ylim=(0, 1.02))
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "cumulative_variance.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(3, 4, figsize=(8, 6))
    for i, ax in enumerate(axes.flat):
        ax.imshow(pca.components_[i].reshape(h, w), cmap="gray")
        ax.set_title(f"Eigenface {i + 1}", fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out / "eigenfaces.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay(confusion_matrix(y_test, predictions), display_labels=names).plot(
        ax=ax, xticks_rotation=45, cmap="Purples", colorbar=False, values_format="d")
    ax.set_title("LFW test-set confusion matrix")
    fig.tight_layout()
    fig.savefig(out / "confusion_matrix.png", dpi=160)
    plt.close(fig)
    failures = np.flatnonzero(y_test != predictions)[:12]
    if len(failures):
        cols = 4
        rows = int(np.ceil(len(failures) / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(8, 2.4 * rows), squeeze=False)
        for ax in axes.flat:
            ax.axis("off")
        for ax, idx in zip(axes.flat, failures):
            ax.imshow(X_test[idx].reshape(h, w), cmap="gray")
            ax.set_title(f"true: {names[y_test[idx]]}\npred: {names[predictions[idx]]}", fontsize=8)
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(out / "misclassified_faces.png", dpi=160)
        plt.close(fig)
    metrics = {
        "dataset": "Labeled Faces in the Wild (min_faces_per_person=70, resize=0.4)",
        "n_samples": int(len(X)), "n_features": int(X.shape[1]), "image_dimensions": [int(h), int(w)],
        "n_classes": int(len(names)), "class_names": [str(n) for n in names],
        "train_samples": int(len(X_train)), "test_samples": int(len(X_test)),
        "components": n_components, "whiten": True,
        "cumulative_variance_at_components": float(variance[-1]),
        "components_for_90_percent": needed_90,
        "test_accuracy": float(np.mean(predictions == y_test)),
        "misclassified_test_faces": int(np.sum(predictions != y_test)),
        "pca_seconds": round(pca_seconds, 3), "svm_fit_predict_seconds": round(svm_seconds, 3),
        "classification_report": str(out / "classification_report.txt")
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print(f"Activity 5 complete. Outputs: {out}")


if __name__ == "__main__":
    main()
