"""Domínio da frequência: FDA (Fourier Domain Adaptation) e mistura de amplitude.

Referência em numpy da augmentation que roda na GPU no classificador (`data/augment.py`, `--aug-fda`). Aqui ela
serve para os testes e para o mosaico.

Ideia (Yang & Soatto, "FDA: Fourier Domain Adaptation for Semantic Segmentation", CVPR 2020): na FFT de uma
imagem, a **fase** guarda a estrutura (bordas, forma, textura da lesão) e a **amplitude das baixas frequências**
guarda o "estilo" (iluminação, tom geral, vinheta suave, balanço de cor da câmera). Trocar só essa parte da
amplitude pela de outra imagem gera a mesma lesão com o estilo de outra câmera/hospital, que é a diferença
principal entre as fontes do ISIC-2019 (HAM10000, BCN_20000, MSK).

Com `lam < 1` a amplitude é misturada em vez de trocada (mistura de amplitude, como no FACT, Xu et al. CVPR 2021):
`A = (1 - lam) * A_origem + lam * A_alvo` só dentro do quadrado de baixas frequências.

Adaptação para dermatoscopia: por padrão a mudança de amplitude é limitada a ±25% (ver `fda`).
"""

import numpy as np


def low_freq_mask(h, w, beta):
    """Máscara booleana [h, w] (no layout do np.fft.fft2, sem fftshift) do quadrado de baixas frequências.

    O quadrado tem meio-lado `floor(beta * min(h, w))` em torno da frequência zero (como no artigo da FDA);
    beta = 0 seleciona só a componente DC.
    """
    b = int(np.floor(beta * min(h, w)))
    # índice inteiro de cada frequência (com sinal) -> distância a 0. O round é necessário: fftfreq(n) * n dá
    # 3.0000000000000004 em vez de 3 para alguns n, e a linha de frequência 3 sumiria da máscara.
    fy = np.abs(np.round(np.fft.fftfreq(h) * h))
    fx = np.abs(np.round(np.fft.fftfreq(w) * w))
    return (fy[:, None] <= b) & (fx[None, :] <= b)


def fda(src, tgt, beta=0.01, lam=1.0, max_gain=1.25):
    """Transfere o estilo (amplitude das baixas frequências) de `tgt` para `src`.

    src, tgt: uint8 RGB [H, W, 3] do mesmo tamanho. beta: meio-lado do quadrado de baixas frequências como fração
    do lado menor. lam: 1 troca a amplitude, entre 0 e 1 mistura. Retorna uint8.

    max_gain (padrão 1,25): limita a mudança de amplitude de cada frequência a [1/max_gain, max_gain] vezes a da
    origem ("FDA limitada"). max_gain=None é a FDA original.

    Por que limitar (mosaico de 16/12/2026, ver docs/progresso.md): em dermatoscopia a lesão e a vinheta também
    ocupam as baixas frequências, então a amplitude delas não é só "estilo". Na FDA original, um alvo com vinheta
    tem amplitude várias vezes maior nessas frequências e, com a fase da origem, isso multiplica o contraste da lesão
    (ela fica preta), cria halos e manchas de cor, mesmo com quadrado 5x5 (beta 0,007 a 300 px) e mistura de 0,3. Manter só a luminância
    da origem também não resolve: surgem lesões azul-esverdeadas falsas (e azul é pista de melanoma). Com o ganho
    limitado a ±25%, sobram variações plausíveis de tom e iluminação.
    """
    if src.shape != tgt.shape:
        raise ValueError(f"src {src.shape} e tgt {tgt.shape} precisam ter o mesmo tamanho")
    if max_gain is not None and max_gain < 1:
        raise ValueError(f"max_gain deve ser >= 1 ou None (FDA original), não {max_gain}")
    x, t = src.astype(np.float64) / 255, tgt.astype(np.float64) / 255
    fs = np.fft.fft2(x, axes=(0, 1))
    ft = np.fft.fft2(t, axes=(0, 1))
    amp, pha = np.abs(fs), np.angle(fs)
    mixed = (1 - lam) * amp + lam * np.abs(ft)
    if max_gain is not None:
        mixed = amp * np.clip(mixed / np.maximum(amp, 1e-8), 1 / max_gain, max_gain)
    mask = low_freq_mask(*src.shape[:2], beta)[..., None]
    out = np.fft.ifft2(np.where(mask, mixed, amp) * np.exp(1j * pha), axes=(0, 1)).real
    return (np.clip(out, 0, 1) * 255).round().astype(np.uint8)
