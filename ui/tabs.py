"""
tabs.py
--------
Define as duas abas da aplicação Gradio:
  1. Aba "Processamento" — upload, processamento HSV e visualização de máscaras
  2. Aba "Teoria HSV"   — explicação dos parâmetros H=0, H=2, H=4 + conversor RGB→HSV
"""

from __future__ import annotations

import math
import cv2
import numpy as np
import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 – registers 3D projection
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib.colors import hsv_to_rgb as mpl_hsv_to_rgb

from core.image_processing import (
    load_image,
    apply_mask,
    bgr_to_rgb,
    save_image,
    generate_hsv_histogram,
)
from core.masks_config import MASK_DEFINITIONS, MASK_ORDER, build_all_masks, get_label

# ---------------------------------------------------------------------------
# Helpers: matplotlib figure → numpy
# ---------------------------------------------------------------------------

def _fig_to_array(fig) -> np.ndarray:
    """Render a matplotlib figure to an RGB numpy array and close it."""
    fig.canvas.draw()
    buf = fig.canvas.buffer_rgba()
    w, h = fig.canvas.get_width_height()
    img = np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 4)[:, :, :3]
    plt.close(fig)
    return img


# ---------------------------------------------------------------------------
# 3-D visualisation: RGB cube
# ---------------------------------------------------------------------------

def _render_rgb_cube(r: int, g: int, b: int) -> np.ndarray:
    """
    Draw a wireframe RGB colour cube (0-255 per axis) with the given
    (R, G, B) value plotted as a bright dot.  Returns an RGB image.
    """
    fig = plt.figure(figsize=(5, 5), facecolor="#0f0f1a")
    ax = fig.add_subplot(111, projection="3d", facecolor="#0f0f1a")

    # ── Draw cube edges with colour gradients ──────────────────────────
    n = 10  # segments per edge for colour interpolation
    t = np.linspace(0, 1, n)

    # 12 edges of a unit cube – each defined by (start, direction)
    edges = [
        # bottom face (V=0 plane)
        ([0, 0, 0], [1, 0, 0]),
        ([0, 0, 0], [0, 1, 0]),
        ([1, 0, 0], [0, 1, 0]),
        ([0, 1, 0], [1, 0, 0]),
        # top face (V=1 plane)
        ([0, 0, 1], [1, 0, 0]),
        ([0, 0, 1], [0, 1, 0]),
        ([1, 0, 1], [0, 1, 0]),
        ([0, 1, 1], [1, 0, 0]),
        # vertical edges
        ([0, 0, 0], [0, 0, 1]),
        ([1, 0, 0], [0, 0, 1]),
        ([0, 1, 0], [0, 0, 1]),
        ([1, 1, 0], [0, 0, 1]),
    ]

    for start, direction in edges:
        pts = np.array([np.array(start) + ti * np.array(direction) for ti in t])
        xs, ys, zs = pts[:, 0] * 255, pts[:, 1] * 255, pts[:, 2] * 255
        colors = pts  # (R, G, B) normalised 0-1
        for i in range(n - 1):
            ax.plot(
                xs[i:i+2], ys[i:i+2], zs[i:i+2],
                color=colors[i], linewidth=1.4, alpha=0.7,
            )

    # ── Coloured corner dots ──────────────────────────────────────────
    corners = np.array([
        [0,0,0],[1,0,0],[0,1,0],[0,0,1],
        [1,1,0],[1,0,1],[0,1,1],[1,1,1],
    ])
    for c in corners:
        clr = np.clip(c, 0.05, 1.0)
        ax.scatter(*c * 255, color=clr, s=30, alpha=0.5, edgecolors="none")

    # ── Plot the selected point ────────────────────────────────────────
    pt_color = (r / 255, g / 255, b / 255)
    ax.scatter(
        r, g, b,
        color=pt_color, s=220, edgecolors="white", linewidths=2.0,
        zorder=10, depthshade=False,
    )
    # white guide lines to each axis
    ax.plot([r, r], [g, g], [0, b], color="white", linewidth=0.6, alpha=0.45, linestyle="--")
    ax.plot([r, r], [0, g], [b, b], color="white", linewidth=0.6, alpha=0.45, linestyle="--")
    ax.plot([0, r], [g, g], [b, b], color="white", linewidth=0.6, alpha=0.45, linestyle="--")

    # ── Axes labels & style ────────────────────────────────────────────
    ax.set_xlabel("Red",   color="#ff6b6b", fontsize=10, labelpad=8)
    ax.set_ylabel("Green", color="#51cf66", fontsize=10, labelpad=8)
    ax.set_zlabel("Blue",  color="#5c7cfa", fontsize=10, labelpad=8)
    ax.set_xlim(0, 255); ax.set_ylim(0, 255); ax.set_zlim(0, 255)
    ax.set_title(
        f"RGB Cube  —  ({r}, {g}, {b})",
        color="#e0e0ff", fontsize=12, fontweight="bold", pad=14,
    )
    ax.tick_params(colors="#888", labelsize=7)
    ax.xaxis.pane.fill = False; ax.yaxis.pane.fill = False; ax.zaxis.pane.fill = False
    ax.xaxis.pane.set_edgecolor("#333"); ax.yaxis.pane.set_edgecolor("#333"); ax.zaxis.pane.set_edgecolor("#333")
    ax.view_init(elev=25, azim=-50)
    fig.tight_layout()
    return _fig_to_array(fig)


# ---------------------------------------------------------------------------
# 3-D visualisation: HSV inverted cone
# ---------------------------------------------------------------------------

def _render_hsv_cone(r: int, g: int, b: int) -> np.ndarray:
    """
    Draw an inverted HSV cone and plot the converted HSV value.
    Hue → angle, Saturation → radius, Value → height (tip at bottom).
    Returns an RGB image.
    """
    # Convert RGB → HSV (standard scale: H 0-360, S 0-1, V 0-1)
    pixel = np.array([[[b, g, r]]], dtype=np.uint8)
    hsv_ocv = cv2.cvtColor(pixel, cv2.COLOR_BGR2HSV)[0, 0]
    h_deg = float(hsv_ocv[0]) * 2       # 0-360
    s_std = float(hsv_ocv[1]) / 255     # 0-1
    v_std = float(hsv_ocv[2]) / 255     # 0-1

    fig = plt.figure(figsize=(5, 5), facecolor="#0f0f1a")
    ax = fig.add_subplot(111, projection="3d", facecolor="#0f0f1a")

    # ── Draw the cone surface with HSV colours ─────────────────────────
    n_hue = 48     # angular resolution
    n_val = 16     # height resolution
    hue_angles = np.linspace(0, 2 * math.pi, n_hue + 1)
    val_levels = np.linspace(0, 1, n_val + 1)

    for i in range(n_hue):
        for j in range(n_val):
            h0, h1 = hue_angles[i], hue_angles[i + 1]
            v0, v1 = val_levels[j], val_levels[j + 1]
            # At each value level the max radius = value (cone shape)
            r0, r1 = v0, v1
            # Four corners of the patch (cylindrical → cartesian)
            verts = [
                (r0 * math.cos(h0), r0 * math.sin(h0), v0),
                (r0 * math.cos(h1), r0 * math.sin(h1), v0),
                (r1 * math.cos(h1), r1 * math.sin(h1), v1),
                (r1 * math.cos(h0), r1 * math.sin(h0), v1),
            ]
            # colour = HSV at patch centre (full saturation for surface)
            hue_mid = ((h0 + h1) / 2) / (2 * math.pi)  # 0-1
            val_mid = (v0 + v1) / 2
            face_rgb = mpl_hsv_to_rgb([hue_mid, 1.0, val_mid])
            poly = Poly3DCollection([verts], alpha=0.55, linewidths=0.15, edgecolors="#333")
            poly.set_facecolor(face_rgb)
            ax.add_collection3d(poly)

    # ── Draw a saturation ring at the top (V=1) ───────────────────────
    ring_theta = np.linspace(0, 2 * math.pi, 200)
    ax.plot(
        np.cos(ring_theta), np.sin(ring_theta),
        np.ones_like(ring_theta),
        color="#aaa", linewidth=0.8, alpha=0.6,
    )

    # ── Plot the HSV point ─────────────────────────────────────────────
    theta = math.radians(h_deg)
    radius = s_std * v_std   # sat scales the max radius at that value level
    px = radius * math.cos(theta)
    py = radius * math.sin(theta)
    pz = v_std

    ax.scatter(
        px, py, pz,
        color=(r / 255, g / 255, b / 255), s=220,
        edgecolors="white", linewidths=2.0, zorder=10, depthshade=False,
    )
    # guide line down to tip
    ax.plot(
        [px, 0], [py, 0], [pz, 0],
        color="white", linewidth=0.6, alpha=0.45, linestyle="--",
    )

    # ── Axes labels & style ────────────────────────────────────────────
    h_ocv = int(hsv_ocv[0])
    s_ocv = int(hsv_ocv[1])
    v_ocv = int(hsv_ocv[2])
    ax.set_title(
        f"HSV Cone  —  H={h_ocv}  S={s_ocv}  V={v_ocv}",
        color="#e0e0ff", fontsize=12, fontweight="bold", pad=14,
    )
    ax.set_xlim(-1.1, 1.1); ax.set_ylim(-1.1, 1.1); ax.set_zlim(0, 1.15)
    ax.set_xlabel("", labelpad=0); ax.set_ylabel("", labelpad=0); ax.set_zlabel("Value", color="#e0e0ff", fontsize=9, labelpad=6)

    # Hue / Saturation labels on the rim
    for angle_deg, label in [(0, "0°"), (90, "90°"), (180, "180°"), (270, "270°")]:
        a = math.radians(angle_deg)
        ax.text(
            1.18 * math.cos(a), 1.18 * math.sin(a), 1.0,
            label, color="#aaa", fontsize=7, ha="center", va="center",
        )
    ax.text(0, -1.3, 1.0, "← Hue →", color="#ddd", fontsize=8, ha="center", style="italic")
    ax.text(0.0, 0.0, 1.12, "Sat →", color="#ddd", fontsize=7, ha="center", style="italic")

    ax.tick_params(colors="#888", labelsize=7)
    ax.set_xticks([]); ax.set_yticks([])
    ax.xaxis.pane.fill = False; ax.yaxis.pane.fill = False; ax.zaxis.pane.fill = False
    ax.xaxis.pane.set_edgecolor("#333"); ax.yaxis.pane.set_edgecolor("#333"); ax.zaxis.pane.set_edgecolor("#333")
    ax.view_init(elev=22, azim=-55)
    fig.tight_layout()
    return _fig_to_array(fig)


# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------
_MASK_LABELS = {name: get_label(name) for name in MASK_ORDER}

THEORY_MD = """
## Como funciona a conversão RGB → HSV?

O espaço de cores **HSV** (Hue, Saturation, Value) representa as cores de forma mais intuitiva
do que o RGB, pois separa a tonalidade da cor (H) da intensidade (S e V).

---

### Fórmula matemática do Hue (H)

A fórmula calcula H com base em **qual canal RGB é o máximo** (`Cmax`):

```
Cmax = max(R, G, B)
Cmin = min(R, G, B)
Δ    = Cmax − Cmin

─── Casos ───────────────────────────────────────────
Se Cmax = R:  H' = ((G − B) / Δ) mod 6    → OFFSET 0
Se Cmax = G:  H' = ((B − R) / Δ) + 2      → OFFSET 2
Se Cmax = B:  H' = ((R − G) / Δ) + 4      → OFFSET 4

H (graus) = H' × 60°
```

---

### Por que os offsets 0, 2 e 4?

O círculo cromático de **360°** é dividido em **6 segmentos de 60°** cada.
Os offsets posicionam cada cor primária no segmento correto do círculo:

| Offset | Canal dominante | Ângulo base | Explicação |
|--------|-----------------|-------------|------------|
| **0**  | Vermelho (R)    | 0° / 360°   | Vermelho está na posição inicial do círculo. O `mod 6` corrige valores negativos (quando G < B), mapeando-os ao final do círculo (300°–360°). |
| **2**  | Verde (G)       | 120°        | `2 × 60° = 120°`. O verde ocupa o segundo terço do círculo cromático. |
| **4**  | Azul (B)        | 240°        | `4 × 60° = 240°`. O azul ocupa os dois terços finais do círculo. |

> **Intuição**: Os offsets são os "endereços" de cada cor primária no hexágono RGB,
> convertendo a geometria hexagonal do RGB para a geometria cilíndrica do HSV.

---

### Escala OpenCV vs. Padrão Internacional

Alguns softwares (ex: GIMP, Photoshop) usam a escala completa de 360° para H.
O OpenCV usa metade dessa escala para caber em 8 bits (`uint8`):

| Canal | Padrão (0–360 / 0–100%) | OpenCV (0–179 / 0–255) | Conversão |
|-------|--------------------------|------------------------|-----------|
| **H** | 0 – 360°                 | 0 – 179                | `H_ocv = H_std ÷ 2` |
| **S** | 0 – 100%                 | 0 – 255                | `S_ocv = S_std × 2.55` |
| **V** | 0 – 100%                 | 0 – 255                | `V_ocv = V_std × 2.55` |

---

### Máscaras predefinidas nesta aplicação

| Cor       | H min | H max | S min | S max | V min | V max | Obs. |
|-----------|-------|-------|-------|-------|-------|-------|------|
| Azul      | 90    | 130   | 66    | 255   | 153   | 255   | — |
| Verde     | 57    | 75    | 50    | 255   | 140   | 255   | — |
| Amarelo   | 22    | 30    | 30    | 255   | 190   | 255   | — |
| Vermelho  | 150   | 180   | 40    | 255   | 130   | 255   | — |
| Laranja   | 3     | 13    | 70    | 255   | 100   | 255   | — |
| Marrom P1 | 140   | 180   | 15    | 91    | 80    | 215   | Extremo superior H |
| Marrom P2 | 0     | 9     | 15    | 91    | 75    | 170   | Extremo inferior H |

> **Marrom** usa duas faixas unidas com `cv2.bitwise_or` porque sua tonalidade
> está distribuída nos dois extremos do eixo H no espaço OpenCV.

---

### Código de exemplo: conversão e máscaras

```python
import cv2
import numpy as np

img = cv2.imread("imagem.jpg")

# Conversão BGR → HSV
img_hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

# Criação das máscaras
blue_mask         = cv2.inRange(img_hsv, (90,  66,  153), (130, 255, 255))
green_mask        = cv2.inRange(img_hsv, (57,  50,  140), (75,  255, 255))
yellow_mask       = cv2.inRange(img_hsv, (22,  30,  190), (30,  255, 255))
red_mask          = cv2.inRange(img_hsv, (150, 40,  130), (180, 255, 255))
orange_mask       = cv2.inRange(img_hsv, (3,   70,  100), (13,  255, 255))
first_brown_mask  = cv2.inRange(img_hsv, (140, 15,  80),  (180, 91,  215))
second_brown_mask = cv2.inRange(img_hsv, (0,   15,  75),  (9,   91,  170))
brown_mask        = cv2.bitwise_or(first_brown_mask, second_brown_mask)

# Aplicar máscara
result = cv2.bitwise_and(img, img, mask=blue_mask)
```
"""


# ---------------------------------------------------------------------------
# Lógica de processamento
# ---------------------------------------------------------------------------

def _process(image_input):
    """
    Função principal chamada pelo botão 'Processar'.
    Recebe o array RGB do componente Image do Gradio.
    Retorna todos os outputs na ordem dos componentes definidos na aba.
    """
    if image_input is None:
        raise gr.Error("Por favor, envie uma imagem antes de processar.")

    # 1. Carregar (img_bgr preserva tamanho original)
    img_bgr, img_hsv = load_image(image_input)

    # 2. Preparar versões para exibição (Gradio espera RGB)
    img_rgb = bgr_to_rgb(img_bgr)
    # Para exibir a imagem em HSV visualmente (o aspecto psicdélico rosa/magenta)
    # basta passar o array HSV diretamente — o Gradio interpreta os valores
    # H/S/V como bytes R/G/B, mostrando a representação bruta do espaço HSV.
    # NÃO usar COLOR_HSV2BGR aqui: isso reconverteria de volta para as cores
    # originais, tornando as duas imagens idênticas.
    img_hsv_display = img_hsv.copy()

    # 3. Salvar imagem original e HSV (raw bytes HSV) em disco
    save_image(img_bgr, "original")
    save_image(img_hsv, "hsv")

    # 4. Histograma HSV
    hist_img = generate_hsv_histogram(img_hsv)

    # 5. Aplicar todas as máscaras
    masks = build_all_masks(img_hsv)

    masked_results: dict[str, np.ndarray] = {}
    for name in MASK_ORDER:
        result_bgr = apply_mask(img_bgr, masks[name])
        save_image(result_bgr, f"mask_{name}")
        masked_results[name] = bgr_to_rgb(result_bgr)

    # Retorna na ordem exata dos outputs definidos em build_processing_tab()
    return (
        img_rgb,
        img_hsv_display,
        hist_img,
        masked_results["blue"],
        masked_results["green"],
        masked_results["yellow"],
        masked_results["red"],
        masked_results["orange"],
        masked_results["brown"],
        "Processamento concluído! Imagens salvas em outputs/",
    )


# ---------------------------------------------------------------------------
# Aba 1: Processamento
# ---------------------------------------------------------------------------

def build_processing_tab():
    """Constrói a aba de processamento de imagem."""
    with gr.Column():
        gr.Markdown(
            "### 📷 Envie uma imagem para segmentar as cores com as máscaras HSV predefinidas\n"
            "A imagem será processada no **tamanho original** (sem redimensionamento)."
        )

        with gr.Row():
            with gr.Column(scale=1):
                img_input = gr.Image(
                    label="Imagem de entrada",
                    type="numpy",
                    height=320,
                    value="outputs/default_img.png",
                )
                btn_process = gr.Button(
                    "Processar",
                    variant="primary",
                    size="lg",
                )
                status_box = gr.Textbox(
                    label="Status",
                    interactive=False,
                    lines=1,
                )

        gr.Markdown("---\n#### Resultados: Original, HSV e Histograma")
        with gr.Row():
            out_original = gr.Image(label="Original (BGR→RGB)", height=280)
            out_hsv      = gr.Image(label="Imagem em HSV",      height=280)
            out_hist     = gr.Image(label="Histograma HSV",     height=280)

        gr.Markdown("---\n#### Segmentação por cor")
        with gr.Row():
            out_blue    = gr.Image(label="Azul",    height=220)
            out_green   = gr.Image(label="Verde",   height=220)
            out_yellow  = gr.Image(label="Amarelo", height=220)
        with gr.Row():
            out_red     = gr.Image(label="Vermelho", height=220)
            out_orange  = gr.Image(label="Laranja",  height=220)
            out_brown   = gr.Image(label="Marrom",   height=220)

        btn_process.click(
            fn=_process,
            inputs=[img_input],
            outputs=[
                out_original, out_hsv, out_hist,
                out_blue, out_green, out_yellow,
                out_red, out_orange, out_brown,
                status_box,
            ],
        )


# ---------------------------------------------------------------------------
# Aba 2: Teoria HSV + Conversor RGB→HSV interativo
# ---------------------------------------------------------------------------

def _rgb_to_hsv_converter(r: int, g: int, b: int) -> str:
    """
    Converte valores RGB (0–255) para HSV na escala OpenCV (H: 0–179, S/V: 0–255).
    Usa a mesma lógica matemática do OpenCV.
    """
    pixel = np.array([[[b, g, r]]], dtype=np.uint8)   # BGR para OpenCV
    hsv = cv2.cvtColor(pixel, cv2.COLOR_BGR2HSV)
    h, s, v = int(hsv[0, 0, 0]), int(hsv[0, 0, 1]), int(hsv[0, 0, 2])

    # Qual canal é dominante?
    rgb_max = max(r, g, b)
    dominant = (
        "Vermelho (offset H=0)" if rgb_max == r else
        "Verde    (offset H=2)" if rgb_max == g else
        "Azul     (offset H=4)"
    )

    return (
        f"**H = {h}**  (0–179 OpenCV  |  {h * 2}° escala padrão)\n\n"
        f"**S = {s}**  (0–255 OpenCV  |  {s / 2.55:.1f}% escala padrão)\n\n"
        f"**V = {v}**  (0–255 OpenCV  |  {v / 2.55:.1f}% escala padrão)\n\n"
        f"Canal dominante: **{dominant}**"
    )


def _preview_color(r: int, g: int, b: int) -> np.ndarray:
    """Gera uma imagem sólida 120×120 com a cor RGB fornecida."""
    canvas = np.full((120, 120, 3), [r, g, b], dtype=np.uint8)
    return canvas


def build_theory_tab():
    """Constrói a aba educativa sobre BGR→HSV."""
    with gr.Column():
        gr.Markdown(THEORY_MD)

        gr.Markdown("---\n### 🧮 Conversor interativo: RGB → HSV (escala OpenCV)")
        gr.Markdown(
            "Digite valores RGB (0–255) e veja o equivalente HSV calculado "
            "com a mesma fórmula usada pelo OpenCV, incluindo qual offset (0, 2 ou 4) é aplicado."
        )

        with gr.Row():
            with gr.Column(scale=1):
                slider_r = gr.Slider(0, 255, value=30,  step=1, label="R — Vermelho")
                slider_g = gr.Slider(0, 255, value=144, step=1, label="G — Verde")
                slider_b = gr.Slider(0, 255, value=255, step=1, label="B — Azul")
                btn_convert = gr.Button("Converter →", variant="secondary")

            with gr.Column(scale=1):
                out_hsv_text  = gr.Markdown(label="Resultado HSV")
                out_color_img = gr.Image(
                    label="Prévia da cor",
                    height=120,
                    width=120,
                    show_label=True,
                )

        gr.Markdown("---\n### 🔲 Visualização 3D: Cubo RGB  &  Cone HSV")
        gr.Markdown(
            "O ponto no **cubo** mostra a posição da cor no espaço RGB. "
            "O ponto no **cone invertido** mostra o valor correspondente no espaço HSV "
            "(Hue = ângulo, Saturation = raio, Value = altura)."
        )
        with gr.Row():
            out_cube = gr.Image(label="Cubo RGB", height=420)
            out_cone = gr.Image(label="Cone HSV (invertido)", height=420)

        btn_convert.click(
            fn=lambda r, g, b: (
                _rgb_to_hsv_converter(r, g, b),
                _preview_color(r, g, b),
                _render_rgb_cube(r, g, b),
                _render_hsv_cone(r, g, b),
            ),
            inputs=[slider_r, slider_g, slider_b],
            outputs=[out_hsv_text, out_color_img, out_cube, out_cone],
        )

