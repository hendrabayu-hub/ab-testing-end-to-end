"""Data: dari ringkasan agregat (n, y) ke data user-level dan ringkasan deskriptif."""
from __future__ import annotations

import numpy as np


def make_user_level(yA: int, nA: int, yB: int, nB: int) -> tuple[np.ndarray, np.ndarray]:
    """Bangun outcome biner per user untuk grup A dan B (1 = konversi)."""
    for y, n, g in [(yA, nA, "A"), (yB, nB, "B")]:
        if not (0 <= y <= n) or n <= 0:
            raise ValueError(f"data grup {g} tidak valid: y={y}, n={n}")
    a = np.concatenate([np.ones(yA), np.zeros(nA - yA)])
    b = np.concatenate([np.ones(yB), np.zeros(nB - yB)])
    return a, b


def summarize_data(yA: int, nA: int, yB: int, nB: int) -> dict:
    pA, pB = yA / nA, yB / nB
    return {
        "nA": nA, "yA": yA, "pA_hat": pA,
        "nB": nB, "yB": yB, "pB_hat": pB,
        "delta_hat": pB - pA,
        "relative_lift": (pB - pA) / pA if pA > 0 else float("nan"),
        "pooled_p": (yA + yB) / (nA + nB),
    }
