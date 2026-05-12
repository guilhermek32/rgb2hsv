# BGR→HSV Color Segmentation

Ferramenta interativa de segmentação de cores usando **Python**, **OpenCV** e **Gradio**.

## Funcionalidades

- Upload de imagem (tamanho original preservado, sem redimensionamento)
- Conversão automática BGR → HSV
- Visualização do **histograma HSV** (canais H, S e V)
- Aplicação de **7 máscaras de cor predefinidas**: Azul, Verde, Amarelo, Vermelho, Laranja e Marrom (2 faixas)
- Salvamento automático de todos os resultados em `outputs/`
- Aba educativa com fórmula matemática da conversão RGB→HSV e **conversor interativo**

## Máscaras predefinidas

| Cor       | H min | H max | S min | S max | V min | V max |
|-----------|-------|-------|-------|-------|-------|-------|
| Azul      | 90    | 130   | 66    | 255   | 153   | 255   |
| Verde     | 57    | 75    | 50    | 255   | 140   | 255   |
| Amarelo   | 22    | 30    | 30    | 255   | 190   | 255   |
| Vermelho  | 150   | 180   | 40    | 255   | 130   | 255   |
| Laranja   | 3     | 13    | 70    | 255   | 100   | 255   |
| Marrom P1 | 140   | 180   | 15    | 91    | 80    | 215   |
| Marrom P2 | 0     | 9     | 15    | 91    | 75    | 170   |

> O Marrom usa duas sub-máscaras unidas com `cv2.bitwise_or`.

## Setup e execução

```bash
# Instalar dependências (gerenciado por uv)
uv sync

# Executar a aplicação
uv run python app.py
```

Acesse em: http://localhost:7860

## Estrutura do projeto

```
cg_extra/
├── app.py                  # Ponto de entrada Gradio
├── core/
│   ├── image_processing.py # Funções OpenCV (load, apply_mask, save, histograma)
│   └── masks_config.py     # Definição centralizada das máscaras
├── ui/
│   └── tabs.py             # Abas Gradio (Processamento + Teoria HSV)
├── outputs/                # Imagens salvas automaticamente
├── pyproject.toml          # Configuração uv
└── README.md
```

## Requisitos

- Python >= 3.10
- uv >= 0.4
