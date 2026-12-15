"""Avaliação binária (maligno x benigno) a partir dos preds.npz salvos pelo treino. Não usa GPU.

    python -m tmp.evaluate outputs/a outputs/b              # só validação
    python -m tmp.evaluate outputs/a outputs/b --ensemble   # mais a média das execuções
    python -m tmp.evaluate outputs/a --test                 # inclui o teste (só no fim)

O limiar é o de Youden da validação; o mesmo limiar é usado no teste. Imagens AK ficam de fora.
"""
import argparse
import os

import numpy as np

MALIGNANT = ("MEL", "BCC", "SCC")


def load(path, split, tta=False):
    """Retorna {id: (rótulo 0/1, escore de maligno)} de um split ("val" ou "test")."""
    if os.path.isdir(path):
        path = os.path.join(path, "preds.npz")
    with np.load(path) as z:
        classes = [str(c) for c in z["classes"]]
        key = f"p_{split}_tta" if tta else f"p_{split}"
        if key not in z:
            raise ValueError(f"{path} não tem {key} (rode o treino ou --eval-only com --tta)")
        ids, y, p, activation = z[f"ids_{split}"], z[f"y_{split}"], z[key], str(z["activation"])

    keep = np.ones(len(ids), dtype=bool)
    if classes == ["MALIG"]:
        label, score = y[:, 0], p[:, 0]
    else:
        cols = [classes.index(c) for c in MALIGNANT]
        if "AK" in classes:
            keep = y[:, classes.index("AK")] == 0
        label, score = y[:, cols].max(axis=1), p[:, cols].sum(axis=1)
        if activation == "sigmoid":  # sigmoides independentes não somam 1: normaliza pelo total
            score = score / np.maximum(p.sum(axis=1), 1e-12)
    return {str(i): (int(a), float(s)) for i, a, s, k in zip(ids, label, score, keep) if k}


def arrays(data, ids):
    y, s = zip(*(data[i] for i in ids))
    return np.array(y), np.array(s)


def ensemble(runs):
    """Média dos escores; exige que todas as execuções tenham exatamente as mesmas imagens."""
    ids = set(runs[0])
    if any(set(r) != ids for r in runs[1:]):
        raise ValueError("as execuções não têm as mesmas imagens (split, --drop ou --subset diferentes)")
    return {i: (runs[0][i][0], float(np.mean([r[i][1] for r in runs]))) for i in ids}


def auc(y, s):
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if not n_pos or not n_neg:
        return float("nan")
    _, inv, counts = np.unique(s, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2)[inv]  # empates recebem o posto médio
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def youden_threshold(y, s):
    """Limiar (predição positiva se s >= limiar) que maximiza sensibilidade + especificidade."""
    order = np.argsort(-s, kind="stable")
    ys, ss = y[order], s[order]
    last = np.r_[np.where(np.diff(ss))[0], len(ss) - 1]  # fim de cada grupo de empates
    tpr = np.cumsum(ys)[last] / max(ys.sum(), 1)
    fpr = np.cumsum(1 - ys)[last] / max((1 - ys).sum(), 1)
    return float(ss[last][np.argmax(tpr - fpr)])


def metrics(y, s, thr):
    pred = s >= thr
    sens = float((pred & (y == 1)).sum() / max((y == 1).sum(), 1))
    spec = float((~pred & (y == 0)).sum() / max((y == 0).sum(), 1))
    return {"n": len(y), "auc": auc(y, s), "bacc": (sens + spec) / 2, "sens": sens, "spec": spec}


def evaluate(val, test=None):
    """val/test: saídas de `load`. Retorna {"val": métricas[, "test": métricas]}."""
    y, s = arrays(val, sorted(val))
    thr = youden_threshold(y, s)
    out = {"val": metrics(y, s, thr)}
    if test is not None:
        out["test"] = metrics(*arrays(test, sorted(test)), thr)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="pastas de execução (com preds.npz) ou arquivos .npz")
    ap.add_argument("--ensemble", action="store_true", help="avalia também a média de todas as execuções")
    ap.add_argument("--tta", action="store_true", help="usa as previsões com TTA")
    ap.add_argument("--test", action="store_true", help="mostra o teste (use só na configuração final)")
    a = ap.parse_args(argv)

    splits = ["val", "test"] if a.test else ["val"]
    data = {s: [load(r, s, a.tta) for r in a.runs] for s in splits}
    names = [os.path.basename(os.path.normpath(r)) for r in a.runs]
    if a.ensemble:
        names.append("ensemble")
        for s in splits:
            data[s].append(ensemble(data[s]))

    print(f"{'execução':40s} {'split':5s} {'n':>6s} {'AUC':>6s} {'bAcc':>6s} {'Sens':>6s} {'Espec':>6s}")
    for k, name in enumerate(names):
        res = evaluate(data["val"][k], data["test"][k] if a.test else None)
        for split, m in res.items():
            print(f"{name:40s} {split:5s} {m['n']:6d} {m['auc']:6.3f} {m['bacc']:6.3f} "
                  f"{m['sens']:6.3f} {m['spec']:6.3f}")


if __name__ == "__main__":
    main()
