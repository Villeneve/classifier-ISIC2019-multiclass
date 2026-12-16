"""Mosaico de antes e depois dos filtros, para inspeção visual. Só CPU (numpy e OpenCV).

    python -m tmp.mosaico --data-root ISIC-2019 --out mosaico
    python -m tmp.mosaico --images pasta_com_jpgs --out mosaico   # sem rótulos

Cada linha é uma imagem. As colunas reproduzem o pipeline do cache (filtros geométricos na imagem original,
redimensionamento para 450 px com recorte central, filtros de pixel depois), cada filtro aplicado **sozinho**,
como nas rodadas de um filtro por vez, e no fim o pipeline padrão (vinheta + pelos):

    original | caixa da lesão | máscara de pelos | vinheta | lesao | pelos | cor suave | pipeline
    | máscara de pelos (freq) | pelos (freq) | fda

`lesao` e `cor suave` estão fora do pipeline (a cor suave é usada como augmentation no treino) e aparecem só
para inspeção. `pelos (freq)` é a alternativa ao `pelos` (banco log-Gabor na FFT; use um dos dois). `fda` mostra
a augmentation FDA limitada (etapa 3) com beta = 0,01 e a mistura máxima do treino, com o estilo de outra
imagem sorteada da amostra.

Saídas em --out:
    mosaico_<CLASSE>_<n>.png   as folhas, por classe
    estatisticas.csv           uma linha por imagem: o que cada filtro fez
    resumo.txt                 médias por classe (o mesmo que é mostrado no terminal)

O redimensionamento aqui usa INTER_AREA do OpenCV, não o do PyTorch: a imagem pode diferir do cache em
±1 nível de cinza, o que não muda a inspeção.
"""
import argparse
import csv
import os
import random

import cv2 as cv
import numpy as np

from tmp import filter as f
from tmp import freq

CLASSES = ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC"]
COLUMNS = ["original", "caixa lesao", "mascara pelos", "vinheta", "lesao (fora)", "pelos", "cor suave (aug)",
           "pipeline", "mascara pelos freq", "pelos freq", "fda (aug)"]
PIPELINE = ["vinheta", "pelos"]  # pipeline padrão mostrado na coluna "pipeline"
FDA_BETA, FDA_LAM = 0.01, 1.0  # como no treino (--aug-fda 0.01, ganho limitado a 1,25), mistura máxima
COLOR_STRENGTH = 0.5  # cor suave: metade da correção do Shades of Gray
SIZE = 450  # lado do cache
TILE = 180  # lado de cada quadro no mosaico
HEADER = 26


# ----------------------------------------------------------------------------- entrada
def find_images(a):
    """Lista de (id, classe, caminho)."""
    if a.images:
        names = sorted(n for n in os.listdir(a.images) if n.lower().endswith((".jpg", ".jpeg", ".png")))
        return [(os.path.splitext(n)[0], "?", os.path.join(a.images, n)) for n in names]
    sub = "test" if a.split == "test" else "train"
    name = "Test" if a.split == "test" else "Training"
    root = os.path.join(a.data_root, sub)
    gt = os.path.join(root, f"ISIC_2019_{name}_GroundTruth.csv")
    img_dir = os.path.join(root, f"ISIC_2019_{name}_Input")
    out = []
    with open(gt, newline="") as fh:
        for row in csv.DictReader(fh):
            cls = [c for c in CLASSES if float(row[c] or 0) > 0]
            path = os.path.join(img_dir, row["image"] + ".jpg")
            if cls and os.path.exists(path):
                out.append((row["image"], cls[0], path))
    return out


def sample(items, per_class, seed):
    by_class = {}
    for item in items:
        by_class.setdefault(item[1], []).append(item)
    rng = random.Random(seed)
    order = [c for c in [*CLASSES, "?"] if c in by_class]
    return {c: rng.sample(by_class[c], min(per_class, len(by_class[c]))) for c in order}


def read_rgb(path):
    img = cv.imread(path, cv.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"não foi possível ler {path}")
    return cv.cvtColor(img, cv.COLOR_BGR2RGB)


# ----------------------------------------------------------------------------- pipeline
def square(img, size=SIZE):
    """Lado menor = size e recorte central quadrado (como no cache)."""
    h, w = img.shape[:2]
    s = size / min(h, w)
    nh, nw = max(size, round(h * s)), max(size, round(w * s))
    img = cv.resize(img, (nw, nh), interpolation=cv.INTER_AREA if s < 1 else cv.INTER_LINEAR)
    top, left = (nh - size) // 2, (nw - size) // 2
    return img[top:top + size, left:left + size]


def pipeline(img, names):
    return f.apply(square(f.apply(img, names, f.GEOMETRIC)), names, f.PIXEL)


def overlay(img, mask):
    out = img.copy()
    out[mask] = (255, 0, 0)
    return out


def process(raw, style=None):
    """Retorna (quadros na ordem de COLUMNS, estatísticas). style: imagem 450x450 de onde a FDA tira o estilo
    (sem ela, a coluna fda repete a original)."""
    h, w = raw.shape[:2]
    base = square(raw)
    stats = {"largura": w, "altura": h}

    # Caixa da lesão, desenhada sobre a imagem original.
    boxed = raw.copy()
    box = f.segment_lesion(raw)
    thick = max(2, round(min(h, w) / 150))
    if box:
        x, y, bw, bh = box
        cv.rectangle(boxed, (x, y), (x + bw, y + bh), (0, 255, 0), thick)
    stats["lesao_encontrada"] = int(box is not None)
    stats["lesao_area_frac"] = round(box[2] * box[3] / (h * w), 4) if box else ""

    # Máscara de pelos (calculada na imagem já em 450 px, como no pipeline), em vermelho.
    mask = f.hair_mask(base) > 0
    hair = overlay(base, mask)
    stats["pelos_frac"] = round(float(mask.mean()), 4)
    mask_freq = f.hair_mask_freq(base) > 0
    stats["pelos_freq_frac"] = round(float(mask_freq.mean()), 4)

    vin = f.crop_vignette(raw)
    stats["vinheta_agiu"] = int(vin is not raw)
    stats["vinheta_area_mantida"] = round(vin.shape[0] * vin.shape[1] / (h * w), 4)

    les = f.crop_lesion(raw)
    stats["lesao_agiu"] = int(les is not raw)
    stats["lesao_lado_frac"] = round(les.shape[0] / min(h, w), 4)

    cor = f.shades_of_gray(base, strength=COLOR_STRENGTH)
    ganho = cor.reshape(-1, 3).mean(0) / np.maximum(base.reshape(-1, 3).mean(0), 1e-6)
    stats["cor_ganho_r"], stats["cor_ganho_g"], stats["cor_ganho_b"] = (round(float(g), 3) for g in ganho)

    fda = freq.fda(base, style, FDA_BETA, FDA_LAM) if style is not None else base

    tiles = [base, square(boxed), hair, square(vin), square(les), f.inpaint(base, mask), cor,
             pipeline(raw, PIPELINE), overlay(base, mask_freq), f.inpaint(base, mask_freq), fda]
    return tiles, stats


# ----------------------------------------------------------------------------- desenho
def text(img, s, org, scale=0.45, color=(0, 0, 0)):
    cv.putText(img, s, org, cv.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv.LINE_AA)


def sheet(rows, title):
    """rows: lista de (rótulo, quadros). Retorna a folha RGB."""
    label_w = 150
    width = label_w + len(COLUMNS) * TILE
    out = np.full((HEADER * 2 + len(rows) * TILE, width, 3), 255, np.uint8)
    text(out, title, (8, 18), 0.55)
    for j, name in enumerate(COLUMNS):
        text(out, name, (label_w + j * TILE + 6, HEADER + 18))
    for i, (label, tiles) in enumerate(rows):
        y = HEADER * 2 + i * TILE
        for k, line in enumerate(label):
            text(out, line, (6, y + 20 + 18 * k), 0.4)
        for j, t in enumerate(tiles):
            out[y + 2:y + TILE - 2, label_w + j * TILE + 2:label_w + (j + 1) * TILE - 2] = cv.resize(
                t, (TILE - 4, TILE - 4), interpolation=cv.INTER_AREA)
    return out


def label_for(iid, cls, st):
    return [iid, f"classe {cls}",
            f"vinheta {'sim' if st['vinheta_agiu'] else 'nao'}",
            f"lesao {'sim' if st['lesao_encontrada'] else 'NAO achou'}",
            f"pelos {st['pelos_frac'] * 100:.1f}% / freq {st['pelos_freq_frac'] * 100:.1f}%",
            f"{st['largura']}x{st['altura']}"]


# ----------------------------------------------------------------------------- resumo
def summary(rows):
    lines = [(f"{'classe':6s} {'n':>4s} {'vinheta':>8s} {'achou':>6s} {'recorte':>8s} {'pelos':>6s} "
              f"{'pelos>3%':>8s} {'freq':>6s} {'ganho R':>8s} {'ganho B':>8s}"),
             "         (vinheta: % das imagens em que agiu; achou: % com lesão segmentada; recorte: lado mediano",
             "          do recorte da lesão / lado menor; pelos: % mediano de pixels marcados como pelo;",
             "          freq: o mesmo com a máscara do domínio da frequência)"]
    by_class = {}
    for r in rows:
        by_class.setdefault(r["classe"], []).append(r)
    for c, rs in by_class.items():
        def med(k, rs=rs):
            return float(np.median([r[k] for r in rs]))

        lines.append(
            f"{c:6s} {len(rs):4d} {100 * np.mean([r['vinheta_agiu'] for r in rs]):7.0f}% "
            f"{100 * np.mean([r['lesao_encontrada'] for r in rs]):5.0f}% {med('lesao_lado_frac'):8.2f} "
            f"{100 * med('pelos_frac'):5.1f}% {100 * np.mean([r['pelos_frac'] > 0.03 for r in rs]):7.0f}% "
            f"{100 * med('pelos_freq_frac'):5.1f}% "
            f"{med('cor_ganho_r'):8.2f} {med('cor_ganho_b'):8.2f}")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--data-root", help="pasta ISIC-2019 (com train/ e test/)")
    src.add_argument("--images", help="pasta com .jpg soltos (sem rótulos)")
    ap.add_argument("--split", choices=("train", "test"), default="train")
    ap.add_argument("--per-class", type=int, default=24, help="imagens sorteadas por classe")
    ap.add_argument("--rows", type=int, default=12, help="imagens por folha")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="mosaico")
    a = ap.parse_args(argv)

    os.makedirs(a.out, exist_ok=True)
    chosen = sample(find_images(a), a.per_class, a.seed)
    if not chosen:
        raise SystemExit("nenhuma imagem encontrada")
    all_stats = []
    pool = [path for items in chosen.values() for _, _, path in items]
    rng = random.Random(a.seed + 1)
    for cls, items in chosen.items():
        rows = []
        for iid, _, path in items:
            try:
                others = [p for p in pool if p != path]
                style = square(read_rgb(rng.choice(others))) if others else None
                tiles, st = process(read_rgb(path), style)
            except Exception as e:  # noqa: BLE001  uma imagem ruim não derruba o mosaico
                print(f"aviso: {iid} ignorada ({e})")
                continue
            all_stats.append({"id": iid, "classe": cls, **st})
            rows.append((label_for(iid, cls, st), tiles))
        for n, start in enumerate(range(0, len(rows), a.rows), 1):
            name = os.path.join(a.out, f"mosaico_{cls}_{n}.png")
            img = sheet(rows[start:start + a.rows], f"{cls} - folha {n}")
            cv.imwrite(name, cv.cvtColor(img, cv.COLOR_RGB2BGR))
        print(f"{cls}: {len(rows)} imagens")

    if not all_stats:
        raise SystemExit("nenhuma imagem pôde ser processada")
    with open(os.path.join(a.out, "estatisticas.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(all_stats[0]))
        w.writeheader()
        w.writerows(all_stats)
    text_summary = summary(all_stats)
    with open(os.path.join(a.out, "resumo.txt"), "w") as fh:
        fh.write(text_summary + "\n")
    print("\n" + text_summary + f"\n\nsaídas em {os.path.abspath(a.out)}")


if __name__ == "__main__":
    main()
