"""Cola entre o main.py e os módulos de tmp/: filtros no cache de imagens e gravação de preds.npz."""
import multiprocessing as mp

import cv2 as cv
import numpy as np
import torch

from tmp import filter as flt


DEFAULT = ("vinheta", "pelos")  # --tmp sozinho (pelos_freq é alternativa ao pelos)


def check(names):
    unknown = set(names) - set(flt.FILTERS)
    if unknown:
        raise SystemExit(f"--tmp: filtros desconhecidos {sorted(unknown)} (opções: {', '.join(flt.FILTERS)})")


def tag(names):
    """Sufixo do cache/pasta de resultados (na ordem de aplicação, não na da linha de comando)."""
    return "".join(f"_{n}" for n in flt.FILTERS if n in names)


def _run(img, names, stage):
    """img: uint8 [3,H,W] (torch) -> filtros de `stage` (numpy HWC) -> uint8 [3,H',W'] (torch)."""
    hwc = img.permute(1, 2, 0).contiguous().cpu().numpy()
    out = flt.apply(hwc, names, stage)
    return torch.from_numpy(np.ascontiguousarray(out)).permute(2, 0, 1).contiguous()


def geometric(img, names):
    """Antes do redimensionamento (recortes)."""
    return _run(img, names, flt.GEOMETRIC).to(img.device)


def pixel(img, names):
    """Depois do redimensionamento (pelos, cor)."""
    return _run(img, names, flt.PIXEL)


def save_preds(path, classes, ids_val, yv, pv, ids_test, yt, pt):
    """Probabilidades por imagem (validação e teste), lidas por tmp.evaluate."""
    np.savez(path, classes=np.array(classes), activation="sigmoid",
             ids_val=np.array(ids_val), y_val=yv, p_val=pv, ids_test=np.array(ids_test), y_test=yt, p_test=pt)


# ----------------------------------------------------------------------------- cache em paralelo
def _init():
    cv.setNumThreads(1)  # um processo por núcleo; sem threads do OpenCV competindo


def _geo(job):
    return flt.apply(job[0], job[1], flt.GEOMETRIC)


def _pix(job):
    return flt.apply(job[0], job[1], flt.PIXEL)


def build_parallel(mm, paths, size, device, names, workers, read, square, bar, chunk=32):
    """Preenche `mm` [N,3,S,S]: decodifica e redimensiona na GPU; os filtros rodam em `workers` processos.

    `read(path, device)` -> uint8 [3,H,W]; `square(img, size)` -> uint8 [3,S,S] (CPU).
    """
    geo = any(n in flt.GEOMETRIC for n in names)
    pix = any(n in flt.PIXEL for n in names)
    ctx = mp.get_context("fork") if "fork" in mp.get_all_start_methods() else mp.get_context()
    with ctx.Pool(workers, initializer=_init) as pool:
        for start in range(0, len(paths), chunk):
            part = paths[start:start + chunk]
            imgs = [read(p, device).permute(1, 2, 0).contiguous().cpu().numpy() for p in part]
            if geo:
                imgs = pool.map(_geo, [(a, names) for a in imgs])
            sq = [square(torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1).contiguous().to(device), size)
                  .permute(1, 2, 0).contiguous().numpy() for a in imgs]
            if pix:
                sq = pool.map(_pix, [(a, names) for a in sq])
            for k, a in enumerate(sq):
                mm[start + k] = np.ascontiguousarray(a).transpose(2, 0, 1)
            bar.update(len(part))
    bar.close()


# ----------------------------------------------------------------------------- augmentation de cor (GPU)
def color_aug(x, max_strength, power=6):
    """Shades of Gray com força aleatória U(0, max_strength) por imagem. x: float [B,3,H,W] em [0,1].

    Mesma conta de filter.shades_of_gray(img, strength): ganho = 1 + força * (norma / (sqrt(3) * iluminante) - 1).
    """
    b = x.shape[0]
    illum = x.pow(power).mean(dim=(2, 3)).pow(1 / power)  # [B,3]
    ok = illum.min(dim=1, keepdim=True).values > 0
    gain = illum.norm(dim=1, keepdim=True) / (3 ** 0.5 * illum.clamp_min(1e-8))
    strength = torch.empty(b, 1, device=x.device).uniform_(0, max_strength)
    gain = torch.where(ok, 1 + strength * (gain - 1), torch.ones_like(gain))
    return (x * gain.view(b, 3, 1, 1)).clamp(0, 1)


# ----------------------------------------------------------------------------- augmentation FDA (GPU)
def fda_aug(x, beta, max_gain=1.25, p=0.5):
    """FDA limitada em metade do batch: o alvo é outra imagem do mesmo batch, mistura lam ~ U(0,1).

    x: float [B,3,H,W] em [0,1]. Troca a amplitude das baixas frequências (quadrado de meio-lado
    floor(beta*min(H,W))), limitada a [1/max_gain, max_gain] vezes a original (max_gain=0: FDA original).
    Mesma conta de tmp.freq.fda.
    """
    b, _, h, w = x.shape
    if b < 2:
        return x
    dev = x.device
    tgt = x[(torch.arange(b, device=dev) + torch.randint(1, b, (b,), device=dev)) % b]
    lam = torch.rand(b, 1, 1, 1, device=dev)
    fs, ft = torch.fft.fft2(x), torch.fft.fft2(tgt)
    amp, pha = fs.abs(), fs.angle()
    mixed = (1 - lam) * amp + lam * ft.abs()
    if max_gain and max_gain > 0:
        mixed = amp * (mixed / amp.clamp_min(1e-8)).clamp(1 / max_gain, max_gain)
    k = int(beta * min(h, w))
    fy = torch.fft.fftfreq(h, device=dev).mul(h).round().abs()
    fx = torch.fft.fftfreq(w, device=dev).mul(w).round().abs()
    mask = ((fy[:, None] <= k) & (fx[None, :] <= k))
    out = torch.fft.ifft2(torch.where(mask, mixed, amp) * torch.exp(1j * pha)).real.clamp(0, 1)
    use = (torch.rand(b, 1, 1, 1, device=dev) < p)
    return torch.where(use, out, x)
