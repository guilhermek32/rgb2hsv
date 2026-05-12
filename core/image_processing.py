"""
image_processing.py
--------------------
Funções principais de processamento de imagem com OpenCV:
  - Carregamento sem redimensionamento
  - Conversão BGR→HSV
  - Aplicação de máscara
  - Salvamento em disco (outputs/)
  - Geração de histograma HSV via matplotlib
"""

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")  # backend sem GUI — obrigatório para uso com Gradio
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime

# Diretório de saída para imagens salvas
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# Carregamento
# ---------------------------------------------------------------------------

def load_image(image_input) -> tuple[np.ndarray, np.ndarray]:
    """
    Carrega a imagem a partir de um caminho de arquivo ou array numpy (PIL/Gradio).
    Retorna (img_bgr, img_hsv) no tamanho original — sem redimensionamento.

    Args:
        image_input: str (caminho) ou np.ndarray (RGB de 8 bits, vindo do Gradio)

    Returns:
        img_bgr: imagem em BGR  (np.ndarray)
        img_hsv: imagem em HSV  (np.ndarray)
    """
    if isinstance(image_input, np.ndarray):
        # Gradio entrega imagens como RGB numpy array
        img_bgr = cv2.cvtColor(image_input, cv2.COLOR_RGB2BGR)
    else:
        img_bgr = cv2.imread(str(image_input))
        if img_bgr is None:
            raise ValueError(f"Não foi possível ler a imagem: {image_input}")

    img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    return img_bgr, img_hsv


# ---------------------------------------------------------------------------
# Aplicação de máscara
# ---------------------------------------------------------------------------

def apply_mask(img_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """
    Aplica uma máscara binária à imagem BGR.

    Args:
        img_bgr: imagem original em BGR
        mask:    máscara binária (uint8, valores 0 ou 255)

    Returns:
        Imagem com apenas os pixels selecionados pela máscara.
    """
    return cv2.bitwise_and(img_bgr, img_bgr, mask=mask)


def bgr_to_rgb(img: np.ndarray) -> np.ndarray:
    """Converte BGR → RGB para exibição correta no Gradio."""
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# ---------------------------------------------------------------------------
# Salvamento em disco
# ---------------------------------------------------------------------------

def save_image(img_bgr: np.ndarray, label: str) -> str:
    """
    Salva a imagem BGR em disco dentro de outputs/ com timestamp.

    Args:
        img_bgr: imagem em BGR
        label:   prefixo descritivo do nome do arquivo

    Returns:
        Caminho absoluto do arquivo salvo.
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    filename = OUTPUT_DIR / f"{label}_{timestamp}.png"
    cv2.imwrite(str(filename), img_bgr)
    return str(filename.resolve())


def save_rgb_image(img_rgb: np.ndarray, label: str) -> str:
    """Converte RGB→BGR e salva em disco."""
    return save_image(cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR), label)


# ---------------------------------------------------------------------------
# Histograma HSV
# ---------------------------------------------------------------------------

def generate_hsv_histogram(img_hsv: np.ndarray) -> np.ndarray:
    """
    Gera um painel com 3 histogramas (H, S, V) da imagem HSV.

    Os histogramas ajudam o usuário a identificar os intervalos HSV
    presentes na imagem, facilitando o ajuste das máscaras.

    Args:
        img_hsv: imagem no espaço de cores HSV (OpenCV)

    Returns:
        Imagem numpy RGB (uint8) com o painel de histogramas.
    """
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5), facecolor="#0f0f1a")
    fig.suptitle(
        "Histograma HSV  —  distribuição dos canais na imagem",
        color="#e0e0ff", fontsize=13, fontweight="bold", y=1.02
    )

    channel_cfg = [
        {"idx": 0, "bins": 180, "range": (0, 180),  "label": "H  —  Hue (Tonalidade)\n0 … 179",      "color": "#e74c3c"},
        {"idx": 1, "bins": 256, "range": (0, 256),  "label": "S  —  Saturation (Saturação)\n0 … 255",  "color": "#2ecc71"},
        {"idx": 2, "bins": 256, "range": (0, 256),  "label": "V  —  Value (Valor/Brilho)\n0 … 255",    "color": "#3498db"},
    ]

    for ax, cfg in zip(axes, channel_cfg):
        hist = cv2.calcHist(
            [img_hsv], [cfg["idx"]], None, [cfg["bins"]], cfg["range"]
        )
        hist = hist[:, 0]

        x = np.arange(cfg["bins"])
        ax.fill_between(x, hist, color=cfg["color"], alpha=0.75, linewidth=0)
        ax.plot(x, hist, color=cfg["color"], linewidth=1.0, alpha=0.95)

        ax.set_title(cfg["label"], color="#c8c8ff", fontsize=9.5, pad=6)
        ax.set_xlim(0, cfg["bins"] - 1)
        ax.set_ylim(bottom=0)
        ax.set_facecolor("#16213e")
        ax.tick_params(colors="#aaaacc", labelsize=8)
        for spine in ax.spines.values():
            spine.set_edgecolor("#333355")
        ax.grid(axis="y", color="#1e2a50", linewidth=0.5, linestyle="--")

    plt.tight_layout(pad=1.2)

    # Renderiza a figura em um array numpy RGB
    fig.canvas.draw()
    buf = fig.canvas.buffer_rgba()
    w, h = fig.canvas.get_width_height()
    img_arr = np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 4)
    img_rgb = img_arr[:, :, :3]  # descarta canal alpha
    plt.close(fig)

    return img_rgb
