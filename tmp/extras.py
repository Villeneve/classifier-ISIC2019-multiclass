"""Cola entre o main.py e os módulos de tmp/: filtros no cache de imagens e gravação de preds.npz."""
import numpy as np
import torch

from tmp import filter as flt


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
