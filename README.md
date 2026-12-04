# Fourier AI Lab

**Generador Paramétrico de Datasets e Inteligencia Artificial Neuro-Espectral en PyTorch basada en Series de Fourier.**

Repositorio oficial: [https://github.com/jjho05/fourier-ai-lab](https://github.com/jjho05/fourier-ai-lab)

---

## Tabla de Contenidos

1. [Propósito Científico](#1-propósito-científico)
2. [Arquitectura General del Sistema](#2-arquitectura-general-del-sistema)
3. [Familias Matemáticas y Extracción de Contornos](#3-familias-matemáticas-y-extracción-de-contornos)
4. [Construcción y Formato del Dataset Paramétrico](#4-construcción-y-formato-del-dataset-paramétrico)
5. [Arquitectura de la IA en PyTorch (`ConditionalFourierGenerator`)](#5-arquitectura-de-la-ia-en-pytorch-conditionalfouriergenerator)
6. [Funcionalidades del Laboratorio Interactivo](#6-funcionalidades-del-laboratorio-interactivo)
7. [Instalación y Ejecución Rápida](#7-instalación-y-ejecución-rápida)
8. [Referencia de la API REST](#8-referencia-de-la-api-rest)
9. [Pruebas Automatizadas](#9-pruebas-automatizadas)
10. [Estructura del Repositorio](#10-estructura-del-repositorio)

---

## 1. Propósito Científico

**Fourier AI Lab** nace como una extensión aplicada desarrollada para la *Feria de las Ciencias Básicas 2026*. Su hipótesis central conecta directamente la geometría analítica y el análisis armónico con el aprendizaje profundo generativo:

1. **Parametrización matemática controlada:** Al modificar variables concretas de una serie de Fourier o ecuación paramétrica (número de pétalos, modulación radial, ganancia de armónicos, torsión espectral, anisotropía o rotación), se altera de manera determinista tanto el contorno resultante `(x, y)` como su representación visual rasterizada (`64×64` px).
2. **Construcción automática de datasets etiquetados:** Cada variación de parámetros genera un registro emparejado `(vector de parámetros → 128 puntos del contorno + imagen PNG 64×64 + fórmula y energía espectral)`.
3. **Entrenamiento e inferencia generativa local:** Una red neuronal construida desde cero en PyTorch (**sin APIs externas ni modelos de lenguaje en la nube**) aprende a sintetizar geometrías e imágenes nuevas para combinaciones de parámetros nunca vistas durante el entrenamiento, así como el **problema inverso**: recibir un trazo o imagen y estimar los parámetros matemáticos que lo originan.

---

## 2. Arquitectura General del Sistema

```mermaid
flowchart LR
    A["Parámetros / Imagen PNG / Trazo Libre"] --> B["Motor Fourier + OpenCV (fourier_engine.py)"]
    B --> C["Evaluación: 128 puntos + PNG 64×64 + |cₖ|"]
    C --> D["Constructor de Dataset (dataset_builder.py)\nLHS Balanceado · CSV · JSONL · NPZ · ZIP"]
    D --> E["Entrenador PyTorch MPS/CPU (ai_trainer.py)\nConditionalFourierGenerator"]
    E --> F["Síntesis Directa: Parámetros inéditos → Puntos + Imagen + |cₖ|"]
    E --> G["Problema Inverso: Dibujo / PNG → Parámetros estimados"]
    E --> H["Benchmark de Escalamiento & Paquete Standalone infer.py"]
```

---

## 3. Familias Matemáticas y Extracción de Contornos

Definidas en [`backend/fourier_engine.py`](backend/fourier_engine.py):

### A) Fórmulas Paramétricas Analíticas (convertidas a Series de Fourier)

| ID | Nombre | Ecuación Base | Parámetros Configurables (`min .. max`) |
| :--- | :--- | :--- | :--- |
| `rosa_polar` | Rosa Polar Paramétrica | `r(θ) = 1 + β·cos(m·θ)` | `petals` (`2..8`, entero), `modulation` (`0.15..0.85`), `anisotropy` (`0.65..1.45`), `phase_twist` (`-1.10..1.10` rad), `rotation_deg` (`-90..90°`), `harmonics_m` (`2..48`, entero) |
| `superformula` | Superfórmula de Gielis | `r(θ) = (\|cos(mθ/4)\|^n₂ + \|sin(mθ/4)\|^n₂)^(-1/n₁)` | `symmetry` (`2..10`, entero), `n1` (`0.60..3.80`), `n2` (`0.60..4.50`), `anisotropy` (`0.65..1.40`), `rotation_deg` (`-90..90°`), `harmonics_m` (`2..48`, entero) |
| `lissajous` | Lissajous en Plano Complejo | `z(t) = sin(fₓ·t + δ) + i·γ·sin(fᵧ·t)` | `freq_x` (`1..5`, entero), `freq_y` (`1..6`, entero), `phase_delta` (`0.15..2.95` rad), `anisotropy` (`0.65..1.40`), `rotation_deg` (`-90..90°`), `harmonics_m` (`2..48`, entero) |

### B) Contornos FFT Reales y Personalizados

| ID | Origen | Deformación Espectral | Parámetros Configurables |
| :--- | :--- | :--- | :--- |
| `contorno_pi` | Polígono discreto del símbolo `π` | Perturbación por bandas sobre `cₖ = FFT(z)/128` | `harmonics_m` (`2..56`), `harm1_gain` (`0.65..1.40`), `harm2_gain` (`0.20..2.20`), `harm3_gain` (`0.10..2.20`), `phase_twist` (`-1.10..1.10`), `anisotropy` (`0.65..1.45`), `rotation_deg` (`-90..90°`) |
| `contorno_engranaje` | Silueta mecánica dentada (8 dientes) | Perturbación espectral sobre `FFT` | Igual conjunto espectral (`harm3_gain` desde `0.15`) |
| `custom_*` | Imagen PNG/JPG subida o trazo dibujado en el **Draw Pad** | Remuestreo uniforme por longitud de arco a `128` muestras + extracción de contorno OpenCV | Mismo esquema espectral `contorno_pi`, persistido en `custom_contours/custom_<id>.json` (y embebido en `manifest.json` de cada dataset generado) |

**Extracción robusta en imágenes (`_contours_from_gray`):**
- Soporta canales alfa transparentes, imágenes con fondo claro u oscuro (detección automática por mediana de bordes), umbral de **Otsu** y respaldo automático con **umbral adaptativo gaussiano + cierre morfológico** (`mode="adaptive"`) para fotografías reales con sombras desiguales, además de inversión manual de polaridad (`invert=True`).

---

## 4. Construcción y Formato del Dataset Paramétrico

Gestionado por [`backend/dataset_builder.py`](backend/dataset_builder.py):

- **Muestreo estratificado sin sesgo (`_sample_param_vectors`):** utiliza *Latin Hypercube Sampling (LHS)* sobre `[min, max]` para variables continuas y partición uniforme balanceada por categoría en variables enteras (asegurando igual representación en los extremos, p. ej. `petals=2` y `petals=8`, frente al resto).
- **Curación incremental (`append_manual_sample`):** permite agregar manualmente combinaciones afinadas desde los sliders sobre el mismo dataset.
- **Validación de seguridad:** todos los `dataset_id` se validan con `^[a-zA-Z0-9_-]{1,56}$` y resolución canónica de rutas para impedir *path traversal*.

Cada dataset guardado en `datasets/<dataset_id>/` contiene:

| Archivo | Formato | Contenido |
| :--- | :--- | :--- |
| `images/sample_XXXX.png` | PNG `64×64` escala de grises | Ráster suavizado (`LANCZOS` desde lienzo `256×256`, relleno parcial + trazo de alto contraste) |
| `metadata.csv` | CSV UTF-8 | `sample_id`, `image_file`, `family_id`, `energy_pct`, `formula_str` y cada parámetro |
| `dataset.jsonl` | JSON Lines | Registro estructurado por muestra |
| `tensors.npz` | NumPy comprimido | `X_params` `(N, P)` en `[-1, 1]`, `raw_params` `(N, P)`, `Y_points` `(N, 128, 2)`, `Y_images` `(N, 64, 64)`, `param_keys`, `param_mins`, `param_maxs` |
| `manifest.json` | JSON | Metadatos de familia, rangos, conteo, fecha UTC y `custom_contour_points` (si aplica) |

---

## 5. Arquitectura de la IA en PyTorch (`ConditionalFourierGenerator`)

Implementada en [`backend/model_arch.py`](backend/model_arch.py) y entrenada en [`backend/ai_trainer.py`](backend/ai_trainer.py) (~774k–815k parámetros según la dimensionalidad `P` de la familia).

### Componentes internos

1. **Codificación Posicional Multi-Armónica (`encode_fourier_features`)**:
   Expande cada parámetro normalizado `x ∈ [-1, 1]` a `5` canales: `[x, sin(πx), cos(πx), sin(2πx), cos(2πx)]` (`PARAM_HARMONIC_ORDER = 2`).
2. **Encoder Variacional Condicional (`encoder`, `fc_mu`, `fc_logvar`)**:
   Proyecta `[Y_points (256) + cond_feat] → 160 → 64 → latent_dim=8`. Entrena alternando pasos con encoder (`q(z | y, x)`) y pasos condicionales puros (`z = 0`) para evitar que el espacio latente oculte la señal de los parámetros.
3. **Tronco Geométrico + Cabeza Espectral IFFT (`geom_trunk` + `spectral_head`)**:
   - Dos bloques `Linear(256) + LayerNorm + SiLU + Dropout` alimentan `spectral_head`, que predice `57` coeficientes complejos `(Re cₖ, Im cₖ)` para `k ∈ [-28..28]` ponderados por `1 / (1 + 0.04·|k|)`.
   - **`idft_points`** sintetiza los `128` puntos `(x, y)` mediante transformada inversa trigonométrica exacta en tensores reales (`torch.matmul` con buffers `basis_cos` y `basis_sin`), garantizando curvas cerradas suaves y compatibilidad nativa en Apple Silicon **MPS** y CPU.
4. **Decodificador Visual CNN (`img_proj` + `img_decoder`)**:
   Proyecta `[h_geom, cond_feat]` a un mapa `48×8×8` y lo escala a `64×64` mediante 3 etapas de `Upsample(scale_factor=2, mode="bilinear") + Conv2d + BatchNorm2d + SiLU`.
5. **Cabeza Inversa Invariante (`param_inverter`)**:
   Extrae un vector de `54` rasgos por contorno (`extract_contour_features`, `INV_HARMONIC = 16`): amplitudes separadas `|c₋ₖ|` y `|c₊ₖ|` normalizadas por radio RMS, sumas simétricas, producto cruzado `c₊₁·c₋₁` (invariante al punto de inicio del trazo) y momentos espaciales normalizados (`var_x`, `var_y`, `cov_xy`, `log_aspect`). Una red `54 → 160 → 96 → P` estima los parámetros normalizados de origen.

### Función de pérdida y optimización (`_train_single_split`)

- **Optimizador:** `AdamW(lr=3e-3, weight_decay=1e-3)` con `CosineAnnealingLR` y `clip_grad_norm_(2.0)`.
- **Pérdida compuesta:**
  - Geometría `Smooth-L1` sobre los 128 puntos (`3.8×`)
  - Alineación espectral `Smooth-L1` sobre coeficientes `(c_re, c_im)` (`3.0×`)
  - Consistencia de derivadas tangenciales `L1(diff(pts))` (`1.1×`)
  - Reconstrucción visual `0.55·L1 + 0.25·BCEWithLogits + 0.45·SoftDice` (`1.05×`)
  - Entrenamiento conjunto del inversor con perturbación gaussiana leve `σ=0.014` (`1.4×`)
  - Divergencia `KL` en los pasos del encoder (`0.008×`)
- **Selección del mejor modelo:** restaura automáticamente los pesos con menor `val_loss` (`best_epoch`) al finalizar las épocas y los guarda junto con `history` y métricas en `models/<dataset_id>.pt` (y el benchmark de escalamiento en `models/<dataset_id>.bench.json`).
- **Aceleración:** detecta automáticamente Apple Silicon **`mps`** (`torch.backends.mps.is_available()`) con respaldo transparente a **`cpu`**.

---

## 6. Funcionalidades del Laboratorio Interactivo

- **Simulación por Epiciclos en Tiempo Real:** animación vectorial rotatoria sobre los armónicos dominantes, ecuación analítica base, tabla en vivo de los 4 armónicos principales (`k`, `|cₖ|`, peso `%` y fase), porcentaje de energía de Parseval y vista `64×64` equivalente al tensor visual.
- **Draw Pad (Trazo a Mano Alzada):** dibuja cualquier figura cerrada con mouse/trackpad/pantalla táctil (validando trazos de extensión no nula) para guardarla como contorno FFT persistente o pasársela al inversor IA.
- **Demo instantánea:** botón superior que genera y entrena `demo_rosa_polar` (`320` muestras, `80` épocas) o lo carga inmediatamente si ya existe.
- **Inspector de Dataset (CSV + Tensores):** modal que muestra las dimensiones exactas de `tensors.npz` y una tabla legible de `metadata.csv`.
- **Comparativa Directa + Espectro `|cₖ|`:** enfrenta en vivo la curva y PNG generados por PyTorch contra la evaluación exacta de Fourier, calcula error medio de contorno (`px` en lienzo `256×256`) y similitud visual `IoU (%)`, y grafica lado a lado las amplitudes armónicas `k = 1..16`.
- **Morphing `A → B` Automático y Manual:** guarda estados `A` y `B`, anima su transición continua o permite arrastrar manualmente el slider `t ∈ [0, 1]` cuadro por cuadro.
- **Explorador Latente 2D (`z₁, z₂`) + Ruido Latente:** pad cartesiano `[-2, 2]²` para dirigir deformaciones en el espacio latente aprendido por el CVAE.
- **Benchmark de Escalamiento (`25% → 60% → 100%`):** entrena 3 subconjuntos crecientes sobre una validación fija compartida para visualizar experimentalmente la reducción del error conforme crece el dataset (con resultados persistidos por dataset en `.bench.json`).
- **Exportación Doble:**
  1. `Exportar .py`: `.zip` autocontenido con `model.pt`, `model_arch.py`, script CLI `infer.py` y `README.txt`.
  2. `Lámina PNG`: genera un póster comparativo `1200×640` listo para presentaciones o reportes.

---

## 7. Instalación y Ejecución Rápida

### Requisitos previos
- **Python 3.10+** (probado en Python `3.11` con `torch 2.8.0` en macOS Apple Silicon M2).

### Instalación de dependencias

```bash
git clone https://github.com/jjho05/fourier-ai-lab.git
cd fourier-ai-lab
python3 -m venv .venv
source .venv/bin/activate   # En Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Cómo iniciar la aplicación

- **En macOS (doble clic):** abre `Abrir_Fourier_AI_Lab.command` desde Finder.
- **Desde terminal (macOS / Linux / Windows):**
  ```bash
  python3 iniciar.py
  ```
  El lanzador [`iniciar.py`](iniciar.py) selecciona automáticamente un puerto libre en `127.0.0.1` (`4320..4339`) y abre el navegador web apuntando a la aplicación.

---

## 8. Referencia de la API REST

Definida en [`backend/server.py`](backend/server.py):

| Método | Ruta | Descripción |
| :--- | :--- | :--- |
| `GET` | `/` | Sirve la aplicación web (`web/index.html`) |
| `GET` | `/api/families` | Lista las 5 familias base y los contornos personalizados cargados |
| `POST` | `/api/upload-image` | Extrae contorno (`128×2`) desde PNG/JPG (`mode`: `auto`/`otsu`/`adaptive`, `invert`) y lo persiste |
| `POST` | `/api/upload-points` | Normaliza un trazo `[x, y]` del Draw Pad y lo registra como contorno FFT persistente |
| `DELETE` | `/api/custom-contours/{family_id}` | Elimina un contorno personalizado de memoria y disco |
| `POST` | `/api/preview` | Evalúa parámetros actuales y regresa puntos, epiciclos, espectro `|cₖ|`, fórmula y PNG base64 |
| `POST` | `/api/datasets/generate` | Genera un dataset completo (`16..1500` muestras) con muestreo LHS |
| `POST` | `/api/datasets/append` | Añade manualmente la variación actual al dataset indicado |
| `GET` | `/api/datasets` | Lista datasets disponibles con sus manifiestos |
| `GET` | `/api/datasets/{dataset_id}` | Devuelve manifiesto y muestras paginadas |
| `GET` | `/api/datasets/{dataset_id}/inspect` | Devuelve encabezados/filas de `metadata.csv` y shapes de `tensors.npz` |
| `POST` | `/api/demo/bootstrap` | Crea y entrena el dataset demostrativo `demo_rosa_polar` (`320` muestras, `80` épocas) |
| `DELETE` | `/api/datasets/{dataset_id}` | Elimina un dataset y su checkpoint asociado |
| `GET` | `/api/datasets/{dataset_id}/images/{image_name}` | Sirve una imagen `.png` específica del dataset |
| `GET` | `/api/datasets/{dataset_id}/zip` | Descarga todo el dataset comprimido en `.zip` |
| `POST` | `/api/train` | Lanza entrenamiento asíncrono en PyTorch (`epochs`, `batch_size`, `lr`) |
| `GET` | `/api/train/{dataset_id}` | Consulta progreso por época, pérdidas y métricas finales |
| `POST` | `/api/predict` | Sintetiza puntos, espectro `|cₖ|` e imagen `64×64` con la IA y compara frente a Fourier |
| `POST` | `/api/invert` | Problema inverso desde arreglo `[x, y]` (Draw Pad) |
| `POST` | `/api/invert-image` | Problema inverso directo desde archivo PNG/JPG (`mode`, `invert`) |
| `POST` | `/api/benchmark` | Ejecuta el experimento de curva de escalamiento (`25% / 60% / 100%`) |
| `GET` | `/api/benchmark/{dataset_id}` | Consulta resultados de la curva de escalamiento |
| `GET` | `/api/train/{dataset_id}/export` | Descarga el paquete autocontenido `.zip` (`model.pt`, `model_arch.py`, `infer.py`) |

---

## 9. Pruebas Automatizadas

La suite en [`tests/test_pipeline.py`](tests/test_pipeline.py) valida de extremo a extremo:
1. Evaluación paramétrica, monotonía de energía espectral de Parseval y formato exponencial complejo.
2. Extracción de contorno desde PNG, modo adaptativo en iluminación desigual, persistencia y recarga desde disco.
3. Generación LHS balanceada, guardado incremental, validación CSV/JSONL/NPZ y exportación `.zip`.
4. Entrenamiento real PyTorch con selección Best-Val, inferencia inédita, variación latente 2D, inversión (`points` y `/api/invert-image`), benchmark de escalamiento y ejecución en subproceso de `infer.py` exportado.
5. Validación de endpoints FastAPI, protección contra *path traversal* y borrado limpio de recursos.

Ejecutar la suite:

```bash
python3 -m unittest discover -s tests -v
```

---

## 10. Estructura del Repositorio

```text
fourier-ai-lab/
├── Abrir_Fourier_AI_Lab.command   # Lanzador directo con doble clic (macOS)
├── iniciar.py                     # Selector de puerto libre y arranque Uvicorn
├── requirements.txt               # Dependencias Python (FastAPI, PyTorch, OpenCV, etc.)
├── LICENSE                        # Licencia MIT
├── README.md                      # Documentación completa del proyecto
├── .gitignore                     # Exclusión de artefactos generados en ejecución y cachés
├── backend/
│   ├── __init__.py
│   ├── fourier_engine.py          # Catálogo paramétrico, FFT/DFT, OpenCV adaptativo y render 64x64
│   ├── dataset_builder.py         # LHS balanceado, CSV/JSONL/NPZ/ZIP e inspector tabular
│   ├── model_arch.py              # ConditionalFourierGenerator (CVAE + IFFT + CNN + Inversor)
│   ├── ai_trainer.py              # Entrenamiento MPS/CPU, Best-Val, benchmark y paquete infer.py
│   └── server.py                  # Servidor FastAPI y API REST
├── web/
│   ├── index.html                 # Mesa de trabajo científica (rail paramétrico, simulación + dataset/PyTorch, evaluación y modal CSV/NPZ)
│   ├── styles.css                 # Sistema visual dark-mode Obsidian científico responsivo
│   └── app.js                     # Animación de epiciclos, tabla armónica, Draw Pad, Morphing, Pad 2D y gráficas
├── tests/
│   └── test_pipeline.py           # Pruebas de integración backend, PyTorch, CLI y API HTTP
├── custom_contours/               # Contornos personalizados persistidos en ejecución (.gitkeep)
├── datasets/                      # Datasets generados localmente (.gitkeep)
└── models/                        # Checkpoints .pt entrenados localmente (.gitkeep)
```
