"""
app.py
------
Ponto de entrada da aplicação BGR→HSV Color Segmentation.

Execução:
    uv run python app.py
"""

import gradio as gr
from ui.tabs import build_processing_tab, build_theory_tab

# ---------------------------------------------------------------------------
# CSS customizado — tema escuro premium
# ---------------------------------------------------------------------------
CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

* { font-family: 'Inter', sans-serif !important; }

body, .gradio-container {
    background: linear-gradient(135deg, #0a0a1a 0%, #0d1b2a 50%, #0a0a1a 100%) !important;
    min-height: 100vh;
}

.gradio-container {
    max-width: 1400px !important;
    margin: 0 auto !important;
}

/* Header */
.app-header {
    text-align: center;
    padding: 2rem 1rem 1rem;
    background: linear-gradient(135deg, #1a1a3e 0%, #0d1b2a 100%);
    border-radius: 16px;
    border: 1px solid #2a2a5a;
    margin-bottom: 1.5rem;
}

/* Botão principal */
button.primary {
    background: linear-gradient(135deg, #6c63ff 0%, #3d5af1 100%) !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    letter-spacing: 0.5px !important;
    transition: all 0.25s ease !important;
    box-shadow: 0 4px 20px rgba(108, 99, 255, 0.35) !important;
}
button.primary:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 30px rgba(108, 99, 255, 0.55) !important;
}

/* Cards de imagem */
.image-container {
    border-radius: 12px !important;
    overflow: hidden !important;
    border: 1px solid #2a2a5a !important;
    transition: border-color 0.2s ease, box-shadow 0.2s ease;
}
.image-container:hover {
    border-color: #6c63ff !important;
    box-shadow: 0 0 20px rgba(108, 99, 255, 0.2) !important;
}

/* Tabs */
.tab-nav button {
    font-weight: 500 !important;
    font-size: 14px !important;
}

/* Status textbox */
textarea {
    border-radius: 8px !important;
    font-size: 13px !important;
}

/* Markdown code blocks */
pre code {
    font-size: 12px !important;
    line-height: 1.5 !important;
}

/* Dividers */
hr { border-color: #2a2a5a !important; margin: 1.5rem 0 !important; }
"""

# ---------------------------------------------------------------------------
# Aplicação principal
# ---------------------------------------------------------------------------
with gr.Blocks(title="BGR→HSV Color Segmentation") as demo:

    # ── Cabeçalho ──────────────────────────────────────────────────────────
    gr.HTML("""
    <div class="app-header">
        <h1 style="
            font-size: 2.2rem;
            font-weight: 700;
            background: linear-gradient(135deg, #a78bfa, #60a5fa, #34d399);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin: 0 0 0.5rem 0;
        ">🎨 Segmentação de Cores BGR → HSV</h1>
        <p style="color: #94a3b8; font-size: 1rem; margin: 0;">
            Ferramenta interativa com <strong style="color:#a78bfa">OpenCV</strong>
            e <strong style="color:#60a5fa">Gradio</strong> —
            converta imagens de BGR para HSV e segmente objetos por cor
        </p>
    </div>
    """)

    # ── Abas ───────────────────────────────────────────────────────────────
    with gr.Tabs():
        with gr.Tab("Processamento"):
            build_processing_tab()

        with gr.Tab("Teoria HSV"):
            build_theory_tab()

# ---------------------------------------------------------------------------
# Inicialização
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True,
        theme=gr.themes.Soft(
            primary_hue=gr.themes.colors.violet,
            secondary_hue=gr.themes.colors.blue,
            neutral_hue=gr.themes.colors.slate,
            font=gr.themes.GoogleFont("Inter"),
        ),
        css=CUSTOM_CSS,
    )
