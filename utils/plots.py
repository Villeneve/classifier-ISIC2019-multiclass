import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_history(hist, path):
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    ep = np.arange(1, len(hist["train_loss"]) + 1)
    ax[0].plot(ep, hist["train_loss"], label="train")
    ax[0].plot(ep, hist["val_loss"], label="validation")
    ax[0].set(title="Loss", xlabel="epoch")
    ax[1].plot(ep, hist["val_bacc_mc"], label="multiclass bAcc")
    ax[1].plot(ep, hist["val_auc"], label="macro AUC")
    ax[1].plot(ep, hist["val_f1"], label="macro F1")
    ax[1].set(title="Validation", xlabel="epoch")
    ax[2].plot(ep, hist["lr"])
    ax[2].set(title="Learning rate", xlabel="epoch")
    for a in ax[:2]:
        a.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_roc(curves, path, title="ROC"):
    """curves: {classe: (fpr, tpr, auc)}; uma curva por classe, com o AUC na legenda."""
    fig, ax = plt.subplots(figsize=(6, 5.5))
    for name, (fpr, tpr, auc) in curves.items():
        ax.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})" if np.isfinite(auc) else f"{name} (no data)")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set(title=title, xlabel="1 - specificity", ylabel="sensitivity")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_confusion(confusion, classes, support, path, title="Confusion matrix"):
    """Matriz classe real x classe prevista (argmax), em % das imagens reais da classe, com as contagens."""
    m = np.asarray(confusion)
    frac = m / np.maximum(np.asarray(support), 1)[:, None]
    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    ax.imshow(frac, cmap="Blues", vmin=0, vmax=1)
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            ax.text(j, i, f"{m[i, j]}\n{frac[i, j] * 100:.0f}%", ha="center", va="center", fontsize=8,
                    color="white" if frac[i, j] > 0.5 else "black")
    ax.set(title=title, xticks=range(len(classes)), yticks=range(len(classes)), xticklabels=classes,
           yticklabels=classes, xlabel="predicted", ylabel="actual")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_comparison(results, path, keys=("multiclass_bacc", "auc", "f1", "accuracy", "mel_sensitivity", "malignant_auc")):
    """results: {modelo: {métrica: valor}} (teste)."""
    names = list(results)
    w = 0.8 / len(keys)
    fig, ax = plt.subplots(figsize=(max(8, 1.6 * len(names)), 5))
    for i, k in enumerate(keys):
        ax.bar(np.arange(len(names)) + i * w, [results[n][k] for n in names], w, label=k)
    ax.set_xticks(np.arange(len(names)) + 0.4 - w / 2)
    ax.set_xticklabels(names, rotation=30, ha="right")
    ax.set(ylim=(0, 1), title="Test set comparison")
    ax.legend(ncol=len(keys), fontsize=8, loc="lower center")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
