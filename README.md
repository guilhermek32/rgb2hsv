# Conversor RGB→HSV e Segmentação de Cores

**Equipe:** Antônio Guilherme e Davi William

## Objetivo do Projeto

Criar um programa com interface gráfica interativa para receber uma imagem RGB, convertê-la para o espaço de cores HSV, manipular a imagem aplicando máscaras de cor e visualizar os resultados gerados de forma dinâmica.

## Funcionalidades

* **Upload e Visualização:** Interface para envio de imagens (tamanho original preservado, sem redimensionamento) e visualização em tempo real do resultado.
* **Conversão Automática:** Processamento direto de BGR/RGB para HSV.
* **Análise de Dados:** Visualização do histograma HSV dividido nos canais H, S e V.
* **Manipulação via Máscaras:** Aplicação de 7 máscaras de cor predefinidas (Azul, Verde, Amarelo, Vermelho, Laranja e Marrom em 2 faixas).
* **Exportação:** Salvamento automático de todos os resultados manipulados no diretório `outputs/`.
* **Módulo Educativo:** Aba dedicada à teoria com as fórmulas matemáticas da conversão RGB→HSV e um conversor de cor interativo.

## A Matemática do Matiz (Hue): Explicando os parâmetros 0, 2 e 4

O cálculo do **Matiz (Hue)** no algoritmo de transformação RGB $\rightarrow$ HSV mapeia a cor dominante em um círculo cromático cilíndrico que vai de $0^\circ$ a $360^\circ$. A fórmula divide o espectro em 6 setores de $60^\circ$.

Considerando $\Delta=C_{max}-C_{min}$ (onde $C_{max}$ e $C_{min}$ são os valores máximo e mínimo entre os canais R, G e B):

* **Parâmetro 0 (Quando R é o máximo):**
O vermelho puro localiza-se na origem, a $0^\circ$. A cor resultante oscila no setor entre o amarelo e o magenta. O deslocamento base é 0.

$$H=60^\circ\times\left(\frac{G-B}{\Delta}+0\right)$$


* **Parâmetro 2 (Quando G é o máximo):**
O verde puro localiza-se a $120^\circ$ no círculo cromático, o que equivale exatamente a $2\times60^\circ$. Somamos o parâmetro 2 para deslocar a referência matemática para este setor.

$$H=60^\circ\times\left(\frac{B-R}{\Delta}+2\right)$$


* **Parâmetro 4 (Quando B é o máximo):**
O azul puro localiza-se a $240^\circ$, equivalendo a $4\times60^\circ$. Somamos o parâmetro 4 para garantir o deslocamento angular para o setor correspondente ao azul.

$$H=60^\circ\times\left(\frac{R-G}{\Delta}+4\right)$$



*(Nota: Se o resultado final de $H$ for negativo, soma-se $360^\circ$ para normalizar o ângulo dentro do círculo).*

## Máscaras Predefinidas

| Cor | H min | H max | S min | S max | V min | V max |
| --- | --- | --- | --- | --- | --- | --- |
| Azul | 90 | 130 | 66 | 255 | 153 | 255 |
| Verde | 57 | 75 | 50 | 255 | 140 | 255 |
| Amarelo | 22 | 30 | 30 | 255 | 190 | 255 |
| Vermelho | 150 | 180 | 40 | 255 | 130 | 255 |
| Laranja | 3 | 13 | 70 | 255 | 100 | 255 |
| Marrom P1 | 140 | 180 | 15 | 91 | 80 | 215 |
| Marrom P2 | 0 | 9 | 15 | 91 | 75 | 170 |

> O tom Marrom utiliza duas sub-máscaras unidas com a operação `cv2.bitwise_or` para cobrir adequadamente as extremidades do espectro do Hue.

## Setup e Execução

Este projeto utiliza o gerenciador de pacotes rápido `uv`. Para rodar localmente:

```bash
# Instalar dependências
uv sync

# Executar a aplicação Gradio
uv run python app.py

```

Após iniciar, acesse a interface web em: `http://localhost:7860`

> **Aviso sobre a Interface:** O tema padrão do Gradio para esta aplicação é o **escuro**. De preferência, não utilize o tema claro do seu navegador ou sistema para visualizar a página, pois o layout e a formatação dos textos ficarão quebrados.

## Estrutura do Projeto

```text
cg_extra/
├── app.py                  # Ponto de entrada Gradio
├── core/
│   ├── image_processing.py # Funções OpenCV (load, apply_mask, save, histograma)
│   └── masks_config.py     # Definição centralizada das máscaras
├── ui/
│   └── tabs.py             # Abas Gradio (Processamento + Teoria HSV)
├── outputs/                # Imagens salvas automaticamente
├── pyproject.toml          # Configuração uv
└── README.md               # Documentação do projeto

```

## Requisitos

* Python >= 3.10
* uv >= 0.4
* OpenCV
* Gradio

## Referência Bibliográfica

* [Processamento de Imagens com OpenCV no Raspberry Pi Zero - Embarcados](https://embarcados.com.br/processamento-de-imagens-com-opencv-no-raspberry-pi-zero/)
