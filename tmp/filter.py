"""Filtros de pré-processamento para imagens dermatoscópicas.

Todos recebem e devolvem uint8 RGB [H, W, 3] e dependem só de numpy e OpenCV.

Os filtros geométricos (`vinheta`, `lesao`) recortam a imagem e devem rodar na imagem original,
antes do redimensionamento. Os de pixel (`pelos`, `cor`) mantêm o tamanho e rodam na imagem já
redimensionada, para os tamanhos de kernel valerem o mesmo em todas as imagens.
"""
import cv2 as cv
import numpy as np

DARK = 40  # nível de cinza abaixo do qual um pixel conta como borda preta
_REF = 450  # lado (px) para o qual os kernels foram definidos


def _odd(v):
    return max(3, round(v) | 1)


def border_mask(img):
    """Máscara booleana [H, W] das regiões escuras ligadas à borda (vinheta ou tarjas)."""
    dark = (cv.cvtColor(img, cv.COLOR_RGB2GRAY) < DARK).astype(np.uint8)
    _, labels = cv.connectedComponents(dark, connectivity=8)
    edge = np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    edge = np.unique(edge[edge > 0])
    return np.isin(labels, edge)


def shades_of_gray(img, power=6):
    """Constância de cor: estima o iluminante pela norma-p de cada canal e o neutraliza."""
    x = img.astype(np.float64)
    illum = np.power(np.power(x, power).mean(axis=(0, 1)), 1 / power)
    norm = np.linalg.norm(illum)
    if norm == 0 or illum.min() == 0:
        return img.copy()
    gain = norm / (np.sqrt(3) * illum)
    return np.clip(x * gain, 0, 255).round().astype(np.uint8)


def crop_vignette(img, keep=0.85):
    """Recorta a borda preta do dermatoscópio.

    Só age quando ao menos 3 cantos são escuros. `keep` é a fração da caixa da área iluminada que
    é mantida: 1.0 recorta só até a caixa; 0.707 é o quadrado inscrito em um círculo.
    """
    gray = cv.cvtColor(img, cv.COLOR_RGB2GRAY)
    h, w = gray.shape
    ch, cw = max(1, h // 20), max(1, w // 20)
    corners = (gray[:ch, :cw], gray[:ch, -cw:], gray[-ch:, :cw], gray[-ch:, -cw:])
    if sum(c.mean() < DARK for c in corners) < 3:
        return img
    lit = (~border_mask(img)).astype(np.uint8)
    n, _, stats, _ = cv.connectedComponentsWithStats(lit, connectivity=8)
    if n < 2:
        return img
    x, y, bw, bh, area = stats[1 + np.argmax(stats[1:, cv.CC_STAT_AREA])]
    if area < 0.1 * h * w:  # imagem quase toda escura: melhor não mexer
        return img
    nw, nh = max(1, round(bw * keep)), max(1, round(bh * keep))
    left, top = x + (bw - nw) // 2, y + (bh - nh) // 2
    return img[top:top + nh, left:left + nw]


def hair_mask(img, threshold=10):
    """Máscara uint8 (0/255) dos pelos: estruturas escuras, finas e compridas (black-hat)."""
    gray = cv.cvtColor(img, cv.COLOR_RGB2GRAY)
    scale = min(gray.shape) / _REF
    k = _odd(17 * scale)
    hat = cv.morphologyEx(gray, cv.MORPH_BLACKHAT, cv.getStructuringElement(cv.MORPH_ELLIPSE, (k, k)))
    mask = (hat > threshold).astype(np.uint8)
    edge = cv.dilate(border_mask(img).astype(np.uint8), np.ones((k, k), np.uint8))
    mask[edge > 0] = 0
    # Descarta pontos e glóbulos: só ficam componentes compridos.
    _, labels, stats, _ = cv.connectedComponentsWithStats(mask, connectivity=8)
    long = np.maximum(stats[:, cv.CC_STAT_WIDTH], stats[:, cv.CC_STAT_HEIGHT]) >= 1.5 * k
    long[0] = False  # fundo
    out = long[labels].astype(np.uint8) * 255
    return cv.dilate(out, np.ones((3, 3), np.uint8))


def remove_hair(img, threshold=10):
    """DullRazor: detecta os pelos e preenche os pixels por inpainting."""
    mask = hair_mask(img, threshold)
    if not mask.any():
        return img.copy()
    return cv.inpaint(img, mask, 5, cv.INPAINT_TELEA)


def segment_lesion(img):
    """Caixa (x, y, largura, altura) da lesão, ou None se a segmentação não for confiável.

    Otsu sobre o cinza (lesão mais escura que a pele), ignorando a borda preta.
    """
    h, w = img.shape[:2]
    s = min(1.0, 256 / max(h, w))
    small = cv.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv.INTER_AREA)
    gray = cv.GaussianBlur(cv.cvtColor(small, cv.COLOR_RGB2GRAY), (5, 5), 0)
    edge = cv.dilate(border_mask(small).astype(np.uint8), np.ones((9, 9), np.uint8))
    valid = edge == 0
    if valid.sum() < 100:
        return None
    t, _ = cv.threshold(gray[valid].reshape(-1, 1), 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)
    mask = ((gray <= t) & valid).astype(np.uint8)
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5))
    mask = cv.morphologyEx(cv.morphologyEx(mask, cv.MORPH_OPEN, kernel), cv.MORPH_CLOSE, kernel)
    n, _, stats, centers = cv.connectedComponentsWithStats(mask, connectivity=8)
    if n < 2:
        return None
    sh, sw = gray.shape
    dist = np.linalg.norm(centers[1:] - (sw / 2, sh / 2), axis=1) / np.hypot(sw / 2, sh / 2)
    best = 1 + np.argmax(stats[1:, cv.CC_STAT_AREA] * (1 - dist))
    x, y, bw, bh, area = stats[best]
    if not 0.01 <= area / (sh * sw) <= 0.8:
        return None
    return tuple(round(v / s) for v in (x, y, bw, bh))


def crop_lesion(img, margin=0.2, min_frac=0.4):
    """Recorte quadrado centrado na lesão, com margem; sem segmentação confiável, não mexe.

    `min_frac` limita o zoom: o lado nunca é menor que essa fração do lado menor da imagem.
    """
    box = segment_lesion(img)
    if box is None:
        return img
    x, y, bw, bh = box
    h, w = img.shape[:2]
    side = round(max(bw, bh) * (1 + 2 * margin))
    side = min(max(side, int(min_frac * min(h, w))), min(h, w))
    left = min(max(x + bw // 2 - side // 2, 0), w - side)
    top = min(max(y + bh // 2 - side // 2, 0), h - side)
    return img[top:top + side, left:left + side]


# nome usado na linha de comando -> função. A ordem do dicionário é a ordem de aplicação.
GEOMETRIC = {"vinheta": crop_vignette, "lesao": crop_lesion}
PIXEL = {"pelos": remove_hair, "cor": shades_of_gray}
FILTERS = (*GEOMETRIC, *PIXEL)


def apply(img, names, stage):
    """Aplica em `img` os filtros de `names` que pertencem a `stage` (GEOMETRIC ou PIXEL)."""
    unknown = set(names) - set(FILTERS)
    if unknown:
        raise ValueError(f"filtros desconhecidos: {sorted(unknown)} (opções: {', '.join(FILTERS)})")
    for name, fn in stage.items():
        if name in names:
            img = fn(img)
    return img
