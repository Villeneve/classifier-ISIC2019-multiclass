"""Avaliação binária (maligno x benigno) a partir dos preds.npz salvos pelo treino. Não usa GPU.

    python -m tmp.evaluate outputs/a outputs/b              # só validação
    python -m tmp.evaluate outputs/a outputs/b --ensemble   # mais a média das execuções
    python -m tmp.evaluate outputs/* --greedy               # escolhe o ensemble pela validação
    python -m tmp.evaluate outputs/base outputs/x --bootstrap 2000   # x é melhor que a base?
    python -m tmp.evaluate outputs/a --test                 # inclui o teste (só no fim)

O limiar é o de Youden da validação; o mesmo limiar é usado no teste. Imagens AK ficam de fora.

Execuções de 8 classes viram binárias pelo escore de maligno: soma (padrão) ou máximo de MEL, BCC e SCC.
Execuções binárias (--binary) e de 8 classes podem ser misturadas no ensemble; com --rank a média é feita
sobre os postos (percentis), o que evita que uma execução com probabilidades mais espalhadas domine.
"""
import argparse
import os

import numpy as np

MALIGNANT = ("MEL", "BCC", "SCC")


def load(path, split, tta=False, score="sum"):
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
        label, s = y[:, 0], p[:, 0]
    else:
        cols = [classes.index(c) for c in MALIGNANT]
        if "AK" in classes:
            keep = y[:, classes.index("AK")] == 0
        if activation == "sigmoid":  # sigmoides independentes não somam 1: normaliza pelo total
            p = p / np.maximum(p.sum(axis=1, keepdims=True), 1e-12)
        label = y[:, cols].max(axis=1)
        if score == "sum":
            s = p[:, cols].sum(axis=1)
        elif score == "max":
            s = p[:, cols].max(axis=1)
        else:
            raise ValueError(f"escore desconhecido: {score}")
    return {str(i): (int(a), float(v)) for i, a, v, k in zip(ids, label, s, keep) if k}


def arrays(data, ids):
    y, s = zip(*(data[i] for i in ids))
    return np.array(y), np.array(s)


def _check_same(runs):
    ids = set(runs[0])
    if any(set(r) != ids for r in runs[1:]):
        raise ValueError("as execuções não têm as mesmas imagens (split, --drop ou --subset diferentes)")
    return sorted(ids)


def ranks(data):
    """Troca o escore pelo percentil dentro do split (0 a 1; empates recebem o posto médio)."""
    ids = sorted(data)
    y, s = arrays(data, ids)
    _, inv, counts = np.unique(s, return_inverse=True, return_counts=True)
    r = (np.cumsum(counts) - (counts - 1) / 2)[inv] / len(s)
    return {i: (int(a), float(v)) for i, a, v in zip(ids, y, r)}


def ensemble(runs, rank=False):
    """Média dos escores (ou dos postos, com rank=True); exige que todas as execuções tenham as mesmas imagens."""
    ids = _check_same(runs)
    if rank:
        runs = [ranks(r) for r in runs]
    return {i: (runs[0][i][0], float(np.mean([r[i][1] for r in runs]))) for i in ids}


def auc(y, s):
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if not n_pos or not n_neg:
        return float("nan")
    _, inv, counts = np.unique(s, return_inverse=True, return_counts=True)
    r = (np.cumsum(counts) - (counts - 1) / 2)[inv]  # empates recebem o posto médio
    return float((r[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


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


def greedy(runs, rank=False, key="auc"):
    """Seleção gulosa (Caruana) na validação: começa pela melhor execução e vai acrescentando a que mais melhora
    a métrica do ensemble; para quando nenhuma melhora. Retorna os índices escolhidos e a métrica de cada passo."""
    def score(idx):
        return evaluate(ensemble([runs[i] for i in idx], rank))["val"][key]

    chosen, best, steps = [], -np.inf, []
    rest = list(range(len(runs)))
    while rest:
        cand = max(rest, key=lambda i: score([*chosen, i]))
        val = score([*chosen, cand])
        if val <= best:
            break
        chosen.append(cand)
        rest.remove(cand)
        best = val
        steps.append(val)
    return chosen, steps


def bootstrap(runs, thrs, n=2000, seed=0):
    """Bootstrap pareado: reamostra as imagens (as mesmas para todas as execuções), com o limiar de cada execução
    fixo. Retorna, para cada execução, intervalos de 95% de AUC e bAcc e da diferença para a primeira execução."""
    ids = _check_same(runs)
    ys, ss = zip(*(arrays(r, ids) for r in runs))
    y = ys[0]
    rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    stats = np.empty((n, len(runs), 2))
    for b in range(n):  # estratificado: mantém o número de malignos e benignos
        idx = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
        for k, (s, t) in enumerate(zip(ss, thrs)):
            m = metrics(y[idx], s[idx], t)
            stats[b, k] = m["auc"], m["bacc"]
    ci = lambda a: tuple(np.percentile(a, [2.5, 97.5]))
    out = []
    for k in range(len(runs)):
        d = stats[:, k] - stats[:, 0]
        out.append({"auc": ci(stats[:, k, 0]), "bacc": ci(stats[:, k, 1]),
                    "d_auc": ci(d[:, 0]), "d_bacc": ci(d[:, 1]),
                    "p_melhor_auc": float((d[:, 0] > 0).mean()), "p_melhor_bacc": float((d[:, 1] > 0).mean())})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="pastas de execução (com preds.npz) ou arquivos .npz")
    ap.add_argument("--ensemble", action="store_true", help="avalia também a média de todas as execuções")
    ap.add_argument("--greedy", action="store_true", help="avalia também o ensemble escolhido pela validação")
    ap.add_argument("--greedy-key", choices=("auc", "bacc"), default="auc", help="métrica da seleção gulosa")
    ap.add_argument("--rank", action="store_true", help="ensembles pela média dos postos, não das probabilidades")
    ap.add_argument("--score", choices=("sum", "max"), default="sum",
                    help="escore de maligno nas execuções de 8 classes")
    ap.add_argument("--tta", action="store_true", help="usa as previsões com TTA")
    ap.add_argument("--bootstrap", type=int, default=0, metavar="N",
                    help="intervalos de 95%% com N reamostragens, e diferença pareada contra a 1a execução")
    ap.add_argument("--test", action="store_true", help="mostra o teste (use só na configuração final)")
    a = ap.parse_args(argv)

    splits = ["val", "test"] if a.test else ["val"]
    data = {s: [load(r, s, a.tta, a.score) for r in a.runs] for s in splits}
    names = [os.path.basename(os.path.normpath(r)) for r in a.runs]
    if a.greedy:
        chosen, steps = greedy(data["val"], a.rank, a.greedy_key)
        print("seleção gulosa (validação, " + a.greedy_key + "):")
        for i, v in zip(chosen, steps):
            print(f"  + {names[i]:40s} -> {v:.4f}")
    extra = []
    if a.ensemble:
        extra.append(("ensemble", list(range(len(a.runs)))))
    if a.greedy:
        extra.append(("ensemble guloso", chosen))
    for name, idx in extra:
        names.append(name + (" (postos)" if a.rank else ""))
        for s in splits:
            data[s].append(ensemble([data[s][i] for i in idx], a.rank))

    results = [evaluate(data["val"][k], data["test"][k] if a.test else None) for k in range(len(names))]
    print(f"{'execução':40s} {'split':5s} {'n':>6s} {'AUC':>6s} {'bAcc':>6s} {'Sens':>6s} {'Espec':>6s}")
    for name, res in zip(names, results):
        for split, m in res.items():
            print(f"{name:40s} {split:5s} {m['n']:6d} {m['auc']:6.3f} {m['bacc']:6.3f} "
                  f"{m['sens']:6.3f} {m['spec']:6.3f}")

    if a.bootstrap:
        for split in splits:
            thrs = [youden_threshold(*arrays(v, sorted(v))) for v in data["val"]]
            bs = bootstrap(data[split], thrs, a.bootstrap)
            print(f"\nbootstrap ({split}, {a.bootstrap} reamostragens, IC 95%; diferença contra {names[0]}):")
            print(f"{'execução':40s} {'AUC':>15s} {'bAcc':>15s} {'dAUC':>17s} {'dbAcc':>17s} {'P(melhor)':>9s}")
            for name, b in zip(names, bs):
                f = lambda c: f"{c[0]:.3f}-{c[1]:.3f}"
                g = lambda c: f"{c[0]:+.3f} {c[1]:+.3f}"
                print(f"{name:40s} {f(b['auc']):>15s} {f(b['bacc']):>15s} {g(b['d_auc']):>17s} "
                      f"{g(b['d_bacc']):>17s} {b['p_melhor_bacc']:9.2f}")


if __name__ == "__main__":
    main()
