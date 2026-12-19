"""Métricas do problema multiclasse (uma classe por imagem, previsão = argmax) em numpy."""
import numpy as np


def _rankdata(a):
    order = np.argsort(a, kind="mergesort")
    sa = a[order]
    _, inv, counts = np.unique(sa, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    cs = np.cumsum(counts)
    avg = (cs - counts + 1 + cs) / 2.0
    ranks = np.empty(len(a), dtype=np.float64)
    ranks[order] = avg[inv]
    return ranks


def roc_auc(y, p):
    y = np.asarray(y).astype(int)
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    r = _rankdata(np.asarray(p, dtype=np.float64))
    return float((r[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def roc_curve(y, p):
    """Retorna fpr, tpr, thresholds (predição positiva se p >= thr)."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=np.float64)
    order = np.argsort(-p, kind="mergesort")
    ys, ps = y[order], p[order]
    tps = np.cumsum(ys)
    fps = np.cumsum(1 - ys)
    idx = np.r_[np.where(np.diff(ps))[0], len(ps) - 1]
    tpr = np.r_[0.0, tps[idx] / max(tps[-1], 1)]
    fpr = np.r_[0.0, fps[idx] / max(fps[-1], 1)]
    thr = np.r_[np.inf, ps[idx]]
    return fpr, tpr, thr


MALIGNANT = ("MEL", "BCC", "SCC")   # AK (pré-maligna) fica fora da AUC maligno x benigno


def _clean(v):
    """NaN/inf não existem em JSON: viram None."""
    return float(v) if v is not None and np.isfinite(v) else None


def _mean(values):
    v = [x for x in values if x is not None and np.isfinite(x)]
    return float(np.mean(v)) if v else None


def from_confusion(confusion, classes):
    """Métricas que só dependem da matriz de confusão [C, C] (linha = real, coluna = prevista).

    As médias macro consideram só as classes com imagens reais."""
    m = np.asarray(confusion, dtype=float)
    support, predicted, hits = m.sum(axis=1), m.sum(axis=0), np.diag(m)
    recall = hits / np.maximum(support, 1)
    precision = hits / np.maximum(predicted, 1)
    f1 = 2 * hits / np.maximum(support + predicted, 1)
    per_class = {c: {"support": int(support[i]), "recall": _clean(recall[i]) if support[i] else None,
                     "precision": _clean(precision[i]) if support[i] else None,
                     "f1": _clean(f1[i]) if support[i] else None} for i, c in enumerate(classes)}
    present = support > 0
    return {"multiclass_bacc": _clean(recall[present].mean()) if present.any() else None,
            "f1": _clean(f1[present].mean()) if present.any() else None,
            "accuracy": _clean(hits.sum() / m.sum()) if m.sum() else None,
            "mel_sensitivity": per_class["MEL"]["recall"] if "MEL" in per_class else None,
            "per_class": per_class, "confusion_argmax": np.asarray(confusion, dtype=int).tolist()}


def malignant_auc(Y, P, classes):
    """AUC maligno (MEL, BCC, SCC) x benigno, com a soma das probabilidades. Imagens de AK ficam de fora."""
    cols = [i for i, c in enumerate(classes) if c in MALIGNANT]
    if not cols:
        return None
    keep = Y[:, classes.index("AK")] == 0 if "AK" in classes else np.ones(len(Y), dtype=bool)
    return _clean(roc_auc(Y[keep][:, cols].sum(axis=1) > 0, P[keep][:, cols].sum(axis=1)))


def evaluate(Y, P, classes):
    """Y (one-hot) e P (softmax) são [N,C]. Retorna o dicionário de métricas de um conjunto."""
    Y, P, classes = np.asarray(Y).astype(int), np.asarray(P, dtype=np.float64), list(classes)
    C = len(classes)
    confusion = np.bincount(Y.argmax(1) * C + P.argmax(1), minlength=C * C).reshape(C, C)
    out = from_confusion(confusion, classes)
    aucs = [_clean(roc_auc(Y[:, c], P[:, c])) for c in range(C)]
    for name, auc in zip(classes, aucs):
        out["per_class"][name]["auc"] = auc
    out["auc"] = _mean(aucs)
    out["malignant_auc"] = malignant_auc(Y, P, classes)
    return out


def bootstrap_ci(Y, P, classes, n=1000, seed=0):
    """Intervalos de 95% (reamostragem das imagens) da bAcc multiclasse e da AUC macro."""
    Y, P = np.asarray(Y).astype(int), np.asarray(P, dtype=np.float64)
    rng = np.random.default_rng(seed)
    C = Y.shape[1]
    true, pred = Y.argmax(1), P.argmax(1)
    bacc, auc = [], []
    for _ in range(n):
        i = rng.integers(0, len(Y), len(Y))
        m = np.bincount(true[i] * C + pred[i], minlength=C * C).reshape(C, C)
        support = m.sum(1)
        bacc.append((np.diag(m)[support > 0] / support[support > 0]).mean())
        a = _mean([roc_auc(Y[i, c], P[i, c]) for c in range(C)])
        if a is not None:
            auc.append(a)
    ci = lambda v: [float(x) for x in np.percentile(v, [2.5, 97.5])] if v else None
    return {"multiclass_bacc": ci(bacc), "auc": ci(auc)}


def upgrade(res):
    """metrics.json antigo (test_youden com limiares por classe) -> formato atual, a partir do argmax."""
    if "test" in res or "confusion_argmax" not in res.get("test_youden", {}):
        return res
    old = res["test_youden"]
    test = from_confusion(old["confusion_argmax"], list(old["per_class"]))
    for name, m in old["per_class"].items():
        test["per_class"][name]["auc"] = m.get("auc")
    test.update(auc=old.get("auc"), malignant_auc=None)
    return {**{k: v for k, v in res.items() if k not in ("test_youden", "test_0.5")}, "test": test}
