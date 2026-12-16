"""Filtros de pré-processamento para imagens dermatoscópicas.

Todos recebem e devolvem uint8 RGB [H, W, 3] e dependem só de numpy e OpenCV.

Os filtros geométricos (`vinheta`) recortam a imagem e devem rodar na imagem original, antes do
redimensionamento. Os de pixel (`pelos`) mantêm o tamanho e rodam na imagem já redimensionada, para os
tamanhos de kernel valerem o mesmo em todas as imagens. `crop_lesion` e `shades_of_gray` continuam aqui,
mas fora do pipeline (ver GEOMETRIC/PIXEL no fim do arquivo).
"""

from functools import cache

import cv2 as cv
import numpy as np

# Aumente a cada mudança que altere a saída de um filtro do pipeline: o classificador põe a versão no nome do
# cache, então um cache feito com código antigo não é reaproveitado por engano.
# 1: versão do treino de 15/12/2026 (_tmp_vinheta_lesao_pelos_cor).
# 2: máscara de pelos por segmentos retos; borda preta não engole pelo escuro; lesao e cor fora do pipeline.
VERSION = 2

DARK = 40  # nível de cinza abaixo do qual um pixel conta como borda preta
_REF = 450  # lado (px) para o qual os kernels foram definidos


def _odd(v):
    return max(3, round(v) | 1)


def _shrink(img, max_side):
    """Versão reduzida (lado maior <= max_side) e o fator de escala usado."""
    h, w = img.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s == 1.0:
        return img, 1.0
    return cv.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv.INTER_AREA), s


def _edge_connected(binary):
    """Pixels (uint8 0/1) das regiões de `binary` que tocam a borda da imagem."""
    _, labels = cv.connectedComponents(binary, connectivity=8)
    edge = np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    return np.isin(labels, np.unique(edge[edge > 0])).astype(np.uint8)


def border_mask(img, max_side=256):
    """Máscara booleana [H, W] das regiões escuras ligadas à borda (vinheta ou tarjas).

    Calculada em versão reduzida da imagem (a borda é uma região grande) e ampliada de volta.
    """
    small, s = _shrink(img, max_side)
    dark = (cv.cvtColor(small, cv.COLOR_RGB2GRAY) < DARK).astype(np.uint8)
    disk = cv.getStructuringElement(cv.MORPH_ELLIPSE, (11, 11))
    # Pelos escuros que encostam na borda não podem entrar na máscara: a abertura apaga as estruturas finas,
    # e da máscara completa só fica o que está perto do que sobrou (assim as faixas estreitas entre a vinheta
    # e a borda da imagem continuam dentro).
    wide = _edge_connected(cv.morphologyEx(dark, cv.MORPH_OPEN, disk))
    mask = _edge_connected(dark) & cv.dilate(wide, disk)
    if s < 1.0:
        mask = cv.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv.INTER_NEAREST)
    return mask.astype(bool)


@cache
def _power_table(power):
    return np.arange(256, dtype=np.float64) ** power


def shades_of_gray(img, power=6, strength=1.0):
    """Constância de cor: estima o iluminante pela norma-p de cada canal e o neutraliza.

    `strength` controla quanto da correção é aplicada: 1.0 é a correção completa, 0.5 corrige metade do
    caminho (versão suave) e 0 não muda nada. A versão completa deixa a pele cinza e apaga o eritema
    (ruim para AK e VASC); por isso a cor entra como augmentation (ver data/augment.py no classificador)
    e não como filtro do cache.
    """
    # Histograma por canal: evita elevar à potência cada pixel (só os 256 níveis possíveis).
    table, n = _power_table(power), img.shape[0] * img.shape[1]
    hist = [np.bincount(img[..., c].ravel(), minlength=256) for c in range(3)]
    illum = np.array([(h @ table / n) ** (1 / power) for h in hist])
    norm = np.linalg.norm(illum)
    if norm == 0 or illum.min() == 0:
        return img.copy()
    gain = 1 + strength * (norm / (np.sqrt(3) * illum) - 1)
    levels = np.arange(256, dtype=np.float64)[:, None] * gain
    lut = np.clip(levels, 0, 255).round().astype(np.uint8)[:, None, :]  # [256, 1, 3]
    return cv.LUT(img, lut)


def crop_vignette(img, keep=0.85):
    """Recorta a borda preta do dermatoscópio.

    Só age quando ao menos 3 cantos são escuros. `keep` é a fração da caixa da área iluminada que
    é mantida: 1.0 recorta só até a caixa; 0.707 é o quadrado inscrito em um círculo.
    """
    h, w = img.shape[:2]
    small, s = _shrink(img, 256)
    gray = cv.cvtColor(small, cv.COLOR_RGB2GRAY)
    sh, sw = gray.shape
    ch, cw = max(1, sh // 20), max(1, sw // 20)
    corners = (gray[:ch, :cw], gray[:ch, -cw:], gray[-ch:, :cw], gray[-ch:, -cw:])
    if sum(c.mean() < DARK for c in corners) < 3:
        return img
    lit = (~border_mask(small)).astype(np.uint8)
    n, _, stats, _ = cv.connectedComponentsWithStats(lit, connectivity=8)
    if n < 2:
        return img
    box = stats[1 + np.argmax(stats[1:, cv.CC_STAT_AREA])]
    if box[cv.CC_STAT_AREA] < 0.1 * sh * sw:  # imagem quase toda escura: melhor não mexer
        return img
    # A caixa foi medida na versão reduzida: volta para as coordenadas da imagem.
    x, y = int(box[0] / s), int(box[1] / s)
    bw, bh = min(w - x, round(box[2] / s)), min(h - y, round(box[3] / s))
    nw, nh = max(1, round(bw * keep)), max(1, round(bh * keep))
    left, top = x + (bw - nw) // 2, y + (bh - nh) // 2
    return img[top:top + nh, left:left + nw]


@cache
def _line_kernels(length, n_angles=36):
    """Elementos estruturantes em forma de segmento de reta, em `n_angles` direções."""
    kernels, c = [], length // 2
    for i in range(n_angles):
        t = np.pi * i / n_angles
        dx, dy = round(c * np.cos(t)), round(c * np.sin(t))
        k = np.zeros((length, length), np.uint8)
        cv.line(k, (c - dx, c - dy), (c + dx, c + dy), 1, 1)
        kernels.append(k)
    return tuple(kernels)


def hair_mask(img, threshold=10, max_frac=0.15):
    """Máscara uint8 (0/255) dos pelos: estruturas escuras, finas e compridas.

    O black-hat realça tudo o que é escuro e fino: pelos, mas também rede pigmentar, glóbulos e bordas da
    lesão, que não podem ser apagados (a 1ª versão apagava; ver docs/progresso.md). Por isso a máscara do
    black-hat passa por aberturas com segmentos de reta em 36 direções: só sobrevive o que contém um trecho reto
    de pelo menos ~3.5 kernels (~60 px a 450 px) em alguma direção. Pelo é assim; a malha da rede pigmentar e os glóbulos
    são feitos de trechos curtos. Se ainda assim a máscara cobrir mais de `max_frac` da imagem, ela é
    descartada inteira: é mais provável ser estrutura da lesão do que pelo.
    """
    gray = cv.cvtColor(img, cv.COLOR_RGB2GRAY)
    scale = min(gray.shape) / _REF
    k = _odd(17 * scale)
    hat = cv.morphologyEx(gray, cv.MORPH_BLACKHAT, cv.getStructuringElement(cv.MORPH_ELLIPSE, (k, k)))
    # Abertura em níveis de cinza: o segmento de ~60 px precisa caber dentro do perfil do pelo. Com 36
    # direções (5°) cabe em pelos a partir de ~3 px de largura no cache de 450 px (no ISIC original, ~1000 px,
    # os pelos têm 4-10 px). Engrossar a máscara antes para pegar pelos mais finos junta a rede pigmentar em
    # trechos retos (testado em 15/12/2026), então não vale.
    line = np.zeros_like(hat)
    for kernel in _line_kernels(_odd(3.5 * k)):
        np.maximum(line, cv.morphologyEx(hat, cv.MORPH_OPEN, kernel), out=line)
    mask = (line > threshold).astype(np.uint8)
    edge = cv.dilate(border_mask(img).astype(np.uint8), np.ones((k, k), np.uint8))
    mask[edge > 0] = 0
    # Descarta o que sobrou curto (pedaços de borda de lesão que por acaso tinham um trecho reto).
    _, labels, stats, _ = cv.connectedComponentsWithStats(mask, connectivity=8)
    long = np.maximum(stats[:, cv.CC_STAT_WIDTH], stats[:, cv.CC_STAT_HEIGHT]) >= 3.5 * k
    long[0] = False  # fundo
    out = cv.dilate(long[labels].astype(np.uint8) * 255, np.ones((3, 3), np.uint8))
    if (out > 0).mean() > max_frac:
        return np.zeros_like(out)
    return out


def inpaint(img, mask):
    """Preenche os pixels de `mask` (não nulos) por inpainting de Telea; sem máscara, devolve uma cópia."""
    mask = mask.astype(np.uint8)
    if not mask.any():
        return img.copy()
    return cv.inpaint(img, mask, 5, cv.INPAINT_TELEA)


def remove_hair(img, threshold=10):
    """DullRazor: detecta os pelos e preenche os pixels por inpainting."""
    return inpaint(img, hair_mask(img, threshold))


# ----------------------------------------------------------------------------- pelos no domínio da frequência
@cache
def _log_gabor_bank(h, w, wavelength, n_angles=12, sigma_angle=np.pi / 24, bandwidth=0.55):
    """Banco de filtros log-Gabor orientados, no layout da FFT (sem fftshift): n arrays float32 [h, w, 2].

    Cada filtro é **de um lado só** (cobre a orientação θ e não θ + π). Assim a resposta inversa é complexa: a
    parte real é a resposta **par** (detector de linha, tipo chapéu mexicano alongado) e a imaginária a resposta
    **ímpar** (detector de borda), o par em quadratura.

    - Radial: log-Gabor centrado em 1/wavelength ciclos/pixel, com largura `bandwidth` (σ/f0 na escala log).
      Não tem componente DC, então o brilho médio não influencia.
    - Angular: gaussiana estreita (σ = 7,5°). Estreita em frequência = **comprida no espaço**: o filtro integra a
      linha ao longo de ~wavelength / sin(σ) pixels, então só estruturas longas e retas respondem forte. É o
      equivalente linear das aberturas com segmentos de reta de `hair_mask`.
    """
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    rho = np.hypot(fx, fy)
    rho[0, 0] = 1.0  # evita log(0); o DC é zerado abaixo
    phi = np.arctan2(fy, fx)
    f0 = 1.0 / wavelength
    radial = np.exp(-(np.log(rho / f0) ** 2) / (2 * np.log(1 / bandwidth) ** 2))
    radial[0, 0] = 0.0
    bank = []
    for i in range(n_angles):
        theta = np.pi * i / n_angles
        d = np.angle(np.exp(1j * (phi - theta)))  # diferença angular em (-π, π]
        g = (radial * np.exp(-(d ** 2) / (2 * sigma_angle ** 2))).astype(np.float32)
        bank.append(np.dstack([g, g]))  # mesmo ganho na parte real e na imaginária do espectro do OpenCV
    return tuple(bank)


def _line_response(gray, wavelength, n_angles=12):
    """Resposta par (linha escura), |resposta ímpar| (borda) e índice da melhor orientação; [h, w] cada.

    FFT do OpenCV em float32 (bem mais rápida que a do numpy, que trabalha em float64).
    """
    spec = cv.dft(gray.astype(np.float32), flags=cv.DFT_COMPLEX_OUTPUT)
    even = np.full(gray.shape, -np.inf, np.float32)
    odd = np.zeros(gray.shape, np.float32)
    best = np.zeros(gray.shape, np.int32)
    for i, g in enumerate(_log_gabor_bank(*gray.shape, wavelength, n_angles)):
        r = cv.idft(cv.multiply(spec, g), flags=cv.DFT_SCALE | cv.DFT_COMPLEX_OUTPUT)
        e = np.negative(r[..., 0])  # linha escura -> resposta par negativa, por isso o sinal
        better = e > even
        np.copyto(even, e, where=better)
        np.copyto(odd, np.abs(r[..., 1]), where=better)
        np.copyto(best, i, where=better)
    return even, odd, best


def _side_contrast(gray, ys, xs, theta, dist):
    """Nos pixels (ys, xs): quanto os dois lados, a `dist` px na direção `theta` (a normal da linha), são mais
    claros que o centro: min(lado1, lado2) - centro.

    Numa linha escura os dois lados são claros (valor alto); na lateral de uma borda, como a da lesão, um dos
    lados continua escuro (valor baixo). É o que separa pelo de borda.
    """
    dx, dy = dist * np.cos(theta), dist * np.sin(theta)
    side = [_bilinear(gray, ys + sy, xs + sx) for sx, sy in ((dx, dy), (-dx, -dy))]
    return np.minimum(*side) - gray[ys, xs]


def _bilinear(img, y, x):
    """Amostra `img` [h, w] nos pontos (y, x) em ponto flutuante, com interpolação bilinear e borda replicada."""
    h, w = img.shape
    y, x = np.clip(y, 0, h - 1), np.clip(x, 0, w - 1)
    y0, x0 = np.minimum(y.astype(np.int64), h - 2).clip(0), np.minimum(x.astype(np.int64), w - 2).clip(0)
    fy, fx = y - y0, x - x0
    top = img[y0, x0] * (1 - fx) + img[y0, x0 + 1] * fx
    bottom = img[y0 + 1, x0] * (1 - fx) + img[y0 + 1, x0 + 1] * fx
    return top * (1 - fy) + bottom * fy


@cache
def _line_gain(h, w, wavelength, width):
    """Resposta par a uma linha escura ideal de contraste 1: converte a resposta para níveis de cinza."""
    img = np.zeros((h, w), np.float32)
    c = w // 2
    img[:, c - width // 2:c - width // 2 + width] = -1.0
    even, _, _ = _line_response(img, wavelength)
    return float(even[h // 2, c])


def hair_mask_freq(img, threshold=10, max_frac=0.15):
    """Máscara uint8 (0/255) dos pelos detectados no domínio da frequência (banco log-Gabor orientado).

    Alternativa ao black-hat de `hair_mask`, para comparar. Um pixel é pelo quando, na melhor orientação:

    1. a resposta par indica uma linha **escura** com contraste equivalente a mais de `threshold` níveis de cinza
       (a resposta é calibrada numa linha ideal de ~3 px na escala fina e ~6 px na grossa, a 450 px);
    2. a resposta par domina a ímpar (fase perto de π: centro de linha, não borda);
    3. os **dois lados**, na normal à linha, são mais claros que o centro em mais de `threshold / 2` (na
       lateral da borda de uma lesão só um lado é claro);

    em duas escalas (pelos finos e grossos); depois, como em `hair_mask`: fora da borda preta, só componentes longos (≥ 3,5 kernels) e, se a máscara
    passar de `max_frac` da imagem, nada é removido.
    """
    gray = cv.cvtColor(img, cv.COLOR_RGB2GRAY).astype(np.float32)
    h, w = gray.shape
    scale = min(h, w) / _REF
    k = _odd(17 * scale)
    blurred = cv.GaussianBlur(gray, (3, 3), 0)
    mask = np.zeros((h, w), np.uint8)
    # Duas escalas: período 8 px para pelos finos (2-5 px a 450 px) e 16 px para os grossos (5-9 px).
    for wavelength, width in ((8 * scale, 3 * scale), (16 * scale, 6 * scale)):
        even, odd, best = _line_response(gray, wavelength)
        gain = _line_gain(h, w, wavelength, max(1, round(width)))
        ys, xs = np.nonzero((even > threshold * gain) & (even > odd))
        sides = _side_contrast(blurred, ys, xs, np.pi * best[ys, xs] / 12, wavelength / 2)
        keep = sides > threshold / 2
        mask[ys[keep], xs[keep]] = 1
    edge = cv.dilate(border_mask(img).astype(np.uint8), np.ones((k, k), np.uint8))
    mask[edge > 0] = 0
    _, labels, stats, _ = cv.connectedComponentsWithStats(mask, connectivity=8)
    long = np.maximum(stats[:, cv.CC_STAT_WIDTH], stats[:, cv.CC_STAT_HEIGHT]) >= 3.5 * k
    long[0] = False
    out = cv.dilate(long[labels].astype(np.uint8) * 255, np.ones((3, 3), np.uint8))
    if (out > 0).mean() > max_frac:
        return np.zeros_like(out)
    return out


def remove_hair_freq(img, threshold=10):
    """Remoção de pelos com a máscara do domínio da frequência e o mesmo inpainting do DullRazor."""
    return inpaint(img, hair_mask_freq(img, threshold))


def segment_lesion(img):
    """Caixa (x, y, largura, altura) da lesão, ou None se a segmentação não for confiável.

    Otsu sobre o cinza (lesão mais escura que a pele), ignorando a borda preta.
    """
    small, s = _shrink(img, 256)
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
    x0, y0, bw0, bh0 = (stats[1:, i] for i in range(4))
    # Faixas escuras na borda da imagem (sombra, régua, dobra de pele) costumam vencer pela área:
    # componentes que tocam a borda valem bem menos, a não ser que sejam a lesão grande que preenche a foto.
    touches = (x0 <= 1) | (y0 <= 1) | (x0 + bw0 >= sw - 1) | (y0 + bh0 >= sh - 1)
    big = stats[1:, cv.CC_STAT_AREA] > 0.25 * sh * sw
    penalty = np.where(touches & ~big, 0.25, 1.0)
    best = 1 + np.argmax(stats[1:, cv.CC_STAT_AREA] * (1 - dist) * penalty)
    x, y, bw, bh, area = stats[best]
    if not 0.01 <= area / (sh * sw) <= 0.8:
        return None
    return tuple(round(v / s) for v in (x, y, bw, bh))


def crop_lesion(img, margin=0.3, min_frac=0.7):
    """Recorte quadrado centrado na lesão, com margem; sem segmentação confiável, não mexe.

    `min_frac` limita o zoom: o lado nunca é menor que essa fração do lado menor da imagem. Com 0.4 as
    lesões pequenas viravam gigantes e a rede perdia a noção de tamanho (mosaico de 15/12/2026); 0.7
    só tira as margens. **Fora do pipeline por enquanto** (não está em GEOMETRIC).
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
# Fora do pipeline (decisão de 15/12/2026, ver docs/progresso.md): `crop_lesion` (caixa ainda erra e muda a
# escala) e `shades_of_gray` (usado como augmentation de cor no treino, não como normalização).
GEOMETRIC = {"vinheta": crop_vignette}
PIXEL = {"pelos": remove_hair, "pelos_freq": remove_hair_freq}  # use um dos dois (apply recusa os dois juntos)
FILTERS = (*GEOMETRIC, *PIXEL)


def apply(img, names, stage):
    """Aplica em `img` os filtros de `names` que pertencem a `stage` (GEOMETRIC ou PIXEL)."""
    unknown = set(names) - set(FILTERS)
    if unknown:
        raise ValueError(f"filtros desconhecidos: {sorted(unknown)} (opções: {', '.join(FILTERS)})")
    if {"pelos", "pelos_freq"} <= set(names):
        raise ValueError("use só um dos removedores de pelos: pelos ou pelos_freq")
    for name, fn in stage.items():
        if name in names:
            img = fn(img)
    return img
