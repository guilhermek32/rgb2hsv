"""
masks_config.py
---------------
Definição centralizada das máscaras HSV fixas e função para construí-las.

Todas as máscaras usam a escala do OpenCV:
  H: 0–179  (padrão OpenCV = H_standard / 2)
  S: 0–255
  V: 0–255

O marrom é a única cor que exige DUAS sub-máscaras, pois sua tonalidade
está distribuída nos dois extremos do eixo H (0–9 e 140–180).
As duas partes são unidas com cv2.bitwise_or() para formar a máscara final.
"""

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Definições das máscaras
# Formato: "nome" -> {"lower": (H,S,V), "upper": (H,S,V)}
# Para cores de duas faixas: {"part1": {...}, "part2": {...}}
# ---------------------------------------------------------------------------
MASK_DEFINITIONS: dict = {
    "blue": {
        "label": "Azul",
        "lower": (90, 66, 153),
        "upper": (130, 255, 255),
    },
    "green": {
        "label": "Verde",
        "lower": (57, 50, 140),
        "upper": (75, 255, 255),
    },
    "yellow": {
        "label": "Amarelo",
        "lower": (22, 30, 190),
        "upper": (30, 255, 255),
    },
    "red": {
        "label": "Vermelho",
        "lower": (150, 40, 130),
        "upper": (180, 255, 255),
    },
    "orange": {
        "label": "Laranja",
        "lower": (3, 70, 100),
        "upper": (13, 255, 255),
    },
    # Marrom: duas faixas no eixo H (0–9 e 140–180)
    "brown": {
        "label": "Marrom",
        "part1": {"lower": (140, 15, 80), "upper": (180, 91, 215)},
        "part2": {"lower": (0, 15, 75),   "upper": (9,  91, 170)},
    },
}

# Ordem de exibição na interface
MASK_ORDER = ["blue", "green", "yellow", "red", "orange", "brown"]


def build_all_masks(img_hsv: np.ndarray) -> dict[str, np.ndarray]:
    """
    Aplica todas as máscaras definidas em MASK_DEFINITIONS sobre img_hsv.

    Retorna:
        dict {nome_cor: máscara_binária (uint8)}
    """
    masks: dict[str, np.ndarray] = {}

    for name, cfg in MASK_DEFINITIONS.items():
        if "part1" in cfg:
            # Cores que exigem duas faixas (ex: marrom)
            m1 = cv2.inRange(
                img_hsv,
                np.array(cfg["part1"]["lower"], dtype=np.uint8),
                np.array(cfg["part1"]["upper"], dtype=np.uint8),
            )
            m2 = cv2.inRange(
                img_hsv,
                np.array(cfg["part2"]["lower"], dtype=np.uint8),
                np.array(cfg["part2"]["upper"], dtype=np.uint8),
            )
            masks[name] = cv2.bitwise_or(m1, m2)
        else:
            masks[name] = cv2.inRange(
                img_hsv,
                np.array(cfg["lower"], dtype=np.uint8),
                np.array(cfg["upper"], dtype=np.uint8),
            )

    return masks


def get_label(name: str) -> str:
    """Retorna o label legível pelo humano de uma máscara pelo nome interno."""
    return MASK_DEFINITIONS[name].get("label", name)
