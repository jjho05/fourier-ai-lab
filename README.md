# Fourier AI Lab

**De las Series de Fourier de 1807 a la Inteligencia Artificial Generativa local en PyTorch.**

**Fourier AI Lab** es un laboratorio interactivo de matemáticas y aprendizaje profundo desarrollado para la *Feria de las Ciencias Básicas 2026*. Permite parametrizar curvas y siluetas mediante análisis armónico, construir automáticamente datasets científicos etiquetados y entrenar **localmente desde cero** una red neuronal generativa e inversa en PyTorch —**sin usar LLMs ni APIs externas en la nube**— capaz de sintetizar geometrías inéditas y estimar la fórmula oculta detrás de un trazo o una imagen.

Repositorio oficial: [https://github.com/jjho05/fourier-ai-lab](https://github.com/jjho05/fourier-ai-lab)

<p align="center">
  <img src="docs/workbench-top.png" alt="Mesa de trabajo de Fourier AI Lab mostrando simulación con epiciclos, galería de dataset y entrenamiento PyTorch en vivo" width="100%" />
</p>

---

## Tabla de Contenidos

1. [La Idea Científica: Por qué unir Fourier con IA](#1-la-idea-científica-por-qué-unir-fourier-con-ia)
2. [Recorrido por la Aplicación (Qué hace cada panel)](#2-recorrido-por-la-aplicación-qué-hace-cada-panel)
3. [Fundamentos Matemáticos](#3-fundamentos-matemáticos)
4. [Cómo Funciona la IA por Dentro (`ConditionalFourierGenerator`)](#4-cómo-funciona-la-ia-por-dentro-conditionalfouriergenerator)
5. [Qué Produce la App y Cómo Usarlo Fuera del Navegador](#5-qué-produce-la-app-y-cómo-usarlo-fuera-del-navegador)
6. [Instalación, Ejecución Rápida y Experimentos Sugeridos](#6-instalación-ejecución-rápida-y-experimentos-sugeridos)
7. [Pruebas Automatizadas, Arquitectura y API Técnica](#7-pruebas-automatizadas-arquitectura-y-api-técnica)

---

## 1. La Idea Científica: Por qué unir Fourier con IA

El enfoque clásico de las series de Fourier en dibujo computacional suele quedarse en **memorizar una sola figura estática**: tomas una silueta fija (como el símbolo $\pi$), calculas su Transformada Discreta de Fourier (DFT) y pones a girar círculos (epiciclos) para volver a dibujarla. Ahí no hay aprendizaje ni generalización.

**Fourier AI Lab da el salto de la memorización a la generalización:**

1. **Parametrizas una familia completa de formas:** en lugar de una sola figura, modificas variables reales como el número de pétalos ($m$), modulación radial ($\beta$), deformación espectral por bandas armónicas ($\alpha_1, \alpha_2, \alpha_3$), torsión de fase ($\Delta\phi$), anisotropía ($X/Y$) o el número de armónicos conservados ($M$).
2. **Construyes un dataset etiquetado con matemáticas exactas:** cada muestra empareja de forma determinista un vector numérico de parámetros $\mathbf{x} \in \mathbb{R}^P$ con su geometría exacta (`128` puntos cerrados), su descomposición espectral y su imagen rasterizada (`64×64` píxeles).
3. **Entrenas una red neuronal condicional para hacer dos cosas que la fórmula por sí sola no hace:**
   - **Problema Directo (Generalización Generativa):** le das una combinación de parámetros que **nunca vio durante el entrenamiento** y sintetiza tanto la curva vectorial como la imagen `64×64` correspondiente, además de permitir explorar variaciones continuas en un espacio latente 2D $(z_1, z_2)$.
   - **Problema Inverso (Reconocimiento Paramétrico):** dibujas una curva a mano o subes una imagen `PNG/JPG` cualquiera y la red estima qué parámetros matemáticos de la familia la generan mejor.

---

## 2. Recorrido por la Aplicación (Qué hace cada panel)

La interfaz está organizada como una **mesa de trabajo científica en tres bloques**: un panel lateral fijo con el control matemático, dos módulos superiores sincronizados (simulación exacta vs entrenamiento de IA) y un banco inferior de evaluación neuro-espectral.

### A) Rail Izquierdo: Modelo Matemático, Imagen y Trazo Libre
- **Selector de Familias:** cambia entre fórmulas paramétricas analíticas (`Rosa Polar`, `Superfórmula de Gielis`, `Lissajous`), siluetas reales (`Contorno π`, `Engranaje Técnico`) o tus propios contornos `custom_*`.
- **Subir `PNG/JPG` (`OpenCV`):** extrae automáticamente la silueta principal de cualquier imagen (incluso con fondo transparente, oscuro/claro o sombras irregulares mediante umbral de **Otsu**, respaldo **Adaptativo** gaussiano e inversión manual) y la convierte en una serie de Fourier deformable con sliders.
- **Draw Pad (`Dibujar trazo`):** lienzo continuo para dibujar una figura cerrada con mouse, trackpad o pantalla táctil; puedes guardarla como nueva familia FFT reutilizable o enviarla directamente al estimador inverso de la IA.
- **Sliders de Parámetros:** actualizan en milisegundos el contorno exacto, los epiciclos rotatorios y el render `64×64`. Con **`+ Guardar variación al dataset`** añades ejemplos curados manualmente.

### B) Módulo 1: Simulación Matemática Activa & Tabla Armónica
- **Lienzo Vectorial con Epiciclos (`400×400`):** muestra la curva cerrada resultante junto con los vectores rotatorios de los armónicos dominantes girando alrededor del origen.
- **Entrada Visual `64×64`:** enseña exactamente el ráster en escala de grises que recibe la red neuronal (suavizado con `LANCZOS` desde un lienzo de alta resolución).
- **Serie Activa & Ecuación Analítica Base:** traduce el estado actual a su expresión exponencial compleja real $z(t) \approx \sum c_k e^{i k t}$ junto con la fórmula analítica de origen.
- **Tabla de Armónicos Dominantes (Top 4):** desglosa en tiempo real frecuencia ($k$), magnitud ($|c_k|$), peso porcentual en la energía total y fase ($\angle c_k$ en radianes), junto al indicador global de **Energía de Parseval (%)**.

### C) Módulo 2: Constructor de Dataset, Galería y Entrenamiento PyTorch
- **Constructor y Galería Interactiva:** genera datasets de `16` a `1,500` muestras balanceadas por *Latin Hypercube Sampling*, permite inspeccionar cada miniatura con sus parámetros reales y abrir el modal **`CSV / Tensores`** para auditar las columnas de `metadata.csv` y las dimensiones de `tensors.npz`.
- **Entrenamiento Local en PyTorch:** elige entre `15` y `300` épocas; el entrenador detecta automáticamente GPU Apple Silicon (**`MPS`**) o **`CPU`**, dibuja época a época la pérdida de entrenamiento (`Train` en teal) vs validación (`Val` en ámbar) y reporta métricas reales (**Error de contorno en píxeles** sobre `256×256` e **IoU %** de similitud visual).
- **Curva de Escalamiento (`25% → 60% → 100%`):** entrena tres modelos progresivos sobre una misma partición de validación fija para comprobar experimentalmente cómo cae el error geométrico y sube el IoU al aumentar el tamaño $N$ del dataset. Los resultados persisten en disco para compararlos después.

### D) Módulo 3: Validación en Parámetros Inéditos & Espacio Latente

<p align="center">
  <img src="docs/workbench-eval.png" alt="Banco de evaluación comparando síntesis IA PyTorch frente a fórmula exacta de Fourier, espectro de amplitudes, morphing A-B y pad latente 2D" width="100%" />
</p>

- **Cara a Cara (`IA PyTorch` vs `Fourier Exacto`):** al pulsar **`Probar parámetro inédito`** o mover cualquier slider con un modelo entrenado, compara la curva + imagen `64×64` generada por la IA (ámbar) frente a la evaluación matemática exacta (teal), superponiendo ambas siluetas para medir al instante **Error contorno (`px`)** y **Similitud visual (`IoU %`)**.
- **Espectro Armónico $|c_k|$ (`k = 1..16`):** diagrama de barras pareadas para detectar en qué frecuencias exactas (graves vs detalles finos) la red neuronal acierta o suaviza respecto a Fourier.
- **Morphing Paramétrico `A → B`:** fija dos configuraciones (`Fijar A`, `Fijar B`) e interpola suavemente de una forma a otra (`t ∈ [0, 1]`) de manera automática o cuadro por cuadro.
- **Explorador Latente 2D `(z₁, z₂)` + Ruido Latente:** arrastra el punto dentro del plano `[-2, 2]²` para observar cómo las direcciones latentes aprendidas por el *Encoder Variacional* deforman la figura generada manteniendo la coherencia paramétrica.
- **Exportación Doble:** descarga **`Exportar .py`** (paquete `.zip` con tu modelo `.pt` + código PyTorch + script CLI `infer.py` autónomo) o **`Lámina PNG`** (póster comparativo `1200×640` listo para diapositivas o reportes).

---

## 3. Fundamentos Matemáticos

### Del contorno al plano complejo y coeficientes de Fourier
Toda curva cerrada en 2D se discretiza en $N = 128$ puntos ordenados por longitud de arco uniforme y se mapea al plano complejo $z_n = x_n + i y_n$. Su representación exacta en dominio de frecuencias se obtiene mediante la Transformada Discreta de Fourier normalizada:

$$c_k = \frac{1}{N} \sum_{n=0}^{N-1} z_n \, e^{-i \frac{2\pi k n}{N}}, \qquad z_{\text{rec}}(t) = \sum_{|k| \le M} c_k \, e^{i k t}$$

Cada coeficiente $c_k \in \mathbb{C}$ representa un **epiciclo** (un vector rotatorio de frecuencia entera $k$, longitud inicial $|c_k|$ y ángulo inicial $\arg(c_k)$). Al reducir el límite de armónicos $M$, la curva filtra frecuencias altas y conserva solo los rasgos suaves de baja frecuencia.

### Energía Espectral (Relación de Parseval)
Para cuantificar qué tanta geometría sobrevive tras truncar a $M$ armónicos, la barra superior calcula la fracción de energía retenida respecto al espectro completo (sin componente DC $k=0$):

$$E_{\%}(M) = \frac{\sum_{0 < |k| \le M} |c_k|^2}{\sum_{k \neq 0} |c_k|^2} \times 100\%$$

### Familias disponibles y significado físico de sus parámetros

| Familia | Origen / Ecuación Base | Parámetros y efecto geométrico |
| :--- | :--- | :--- |
| **Rosa Polar Paramétrica** (`rosa_polar`) | $r(\theta) = 1 + \beta\cos(m\theta)$ | `petals` ($m \in [2..8]$): lóbulos; `modulation` ($\beta$): profundidad radial; `anisotropy` ($\gamma$): estiramiento X/Y; `phase_twist` ($\Delta\phi$): torsión armónica; `rotation_deg` ($\alpha$); `harmonics_m` ($M \in [2..48]$). |
| **Superfórmula de Gielis** (`superformula`) | $r(\theta) = \left(\left\lvert\cos\frac{m\theta}{4}\right\rvert^{n_2} + \left\lvert\sin\frac{m\theta}{4}\right\rvert^{n_2}\right)^{-1/n_1}$ | `symmetry` ($m \in [2..10]$): simetría rotacional; `n1`, `n2`: convexidad y agudeza de puntas; además de $\gamma$, $\alpha$ y $M$. |
| **Lissajous Complejo** (`lissajous`) | $z(t) = \sin(f_x t + \delta) + i\,\gamma\sin(f_y t)$ | `freq_x` ($f_x \in [1..5]$), `freq_y` ($f_y \in [1..6]$): razón de frecuencias; `phase_delta` ($\delta$): fase relativa; $\gamma$, $\alpha$ y $M$. |
| **Contorno Símbolo $\pi$** (`contorno_pi`) | Polígono discreto real deformado por bandas FFT | `harm1_gain` ($\alpha_1$, fundamental), `harm2_gain` ($\alpha_2$, 2.º armónico), `harm3_gain` ($\alpha_3$, detalle armónicos `3..6`), torsión $\Delta\phi$, $\gamma$, $\alpha$ y corte $M \in [2..56]$. |
| **Engranaje Técnico** (`contorno_engranaje`) | Silueta mecánica de 8 dientes deformada por FFT | Misma parametrización espectral por bandas para variar excentricidad, perfilado de dientes, torsión y truncamiento. |
| **Contornos Propios** (`custom_*`) | Silueta extraída por OpenCV (`PNG/JPG`) o Draw Pad | Se normaliza a $N=128$ puntos centrados, se guarda en `custom_contours/` y **se embebe dentro del `manifest.json`** de cada dataset generado para que el proyecto siga abriéndose incluso si limpias el catálogo visual. |

### Muestreo sin sesgos: Latin Hypercube Sampling (LHS)
Si un dataset se genera completamente al azar, suelen quedar regiones vacías y valores enteros desbalanceados (por ejemplo, muchas curvas de `4` pétalos y pocas de `2` o `8`). El constructor de datasets combina **partición uniforme estratificada** para enteros y **Latin Hypercube Sampling** para variables continuas: cada intervalo se divide en $N$ estratos equiprobables garantizando una cobertura homogénea en todo el hipercubo de parámetros.

---

## 4. Cómo Funciona la IA por Dentro (`ConditionalFourierGenerator`)

En lugar de pedirle a una red neuronal que adivine coordenadas `(x, y)` punto por punto —lo que suele producir trazos ruidosos o abiertos—, el modelo trabaja **en el dominio espectral de Fourier** y acopla una rama visual convolucional más una rama inversa invariante (~775k a ~815k parámetros según el número de variables de la familia):

```mermaid
flowchart LR
    X["Parámetros norm. [-1,1]^P"] --> PE["Codificación Fourier\n5 canales × P"]
    PE --> TR["Geom Trunk\nLinear + LayerNorm + SiLU"]
    Y["Contorno 128×2 (en entrenamiento)"] -.-> ENC["Encoder CVAE\n(mu, logvar -> z ∈ R^8)"]
    ENC -.-> TR
    TR --> SPEC["Cabeza Espectral\n57 modos complejos k ∈ [-28..28]"]
    SPEC --> IFFT["Capa IFFT Trigonométrica Exacta\n→ 128 puntos cerrados (x,y)"]
    TR --> CNN["Decodificador CNN\n48×8×8 → Bilinear ×2 → 64×64 PNG"]
    IFFT --> INV["Inversor Espectral Invariante\n54 rasgos → Parámetros estimados"]
```

### Por qué está diseñada así cada pieza
1. **Codificación Posicional Multi-Armónica (`encode_fourier_features`):** las redes MLP simples sufren de *sesgo espectral* (aprenden mal cambios rápidos cuando reciben números crudos). Expandir cada parámetro $x \in [-1, 1]$ a `[x, sin(πx), cos(πx), sin(2πx), cos(2πx)]` permite capturar fronteras agudas, pétalos múltiples y rotaciones desde la primera capa.
2. **Encoder Variacional Condicional (`latent_dim = 8`) sin colapso:** durante las primeras `55%` épocas, los lotes alternan épocas impares usando el encoder $q(\mathbf{z} \mid \mathbf{y}, \mathbf{x})$ con épocas condicionales puras ($\mathbf{z} = \mathbf{0}$). Así la red nunca delega la forma básica al vector latente (garantizando fidelidad directa al parámetro), pero sí aprende variaciones estructurales suaves manipulables desde el **Pad Latente 2D** $(z_1, z_2)$.
3. **Síntesis Geométrica por IFFT Trigonométrica (`idft_points`):** la cabeza espectral predice `57` coeficientes complejos $(c_{-28}, \dots, c_{+28})$ escalados por $1 / (1 + 0.04|k|)$ y una multiplicación matricial exacta de senos/cosenos precalculados sintetiza los `128` puntos cerrados. Esto **garantiza curvas cerradas y continuas por diseño** y evita operaciones FFT complejas que aún presentan restricciones en backend **MPS** (Apple Silicon).
4. **Decodificador Visual CNN con `Soft Dice`:** al predecir una curva blanca delgada sobre un lienzo oscuro `64×64`, más del 80% de los píxeles valen `0` y un error `MSE` puro tiende a apagar las líneas. La pérdida combina `0.55·L1 + 0.25·BCEWithLogits + 0.45·SoftDice` tras tres pasos `Upsample(bilinear, ×2) + Conv2d + BatchNorm2d + SiLU` (`8×8 → 16×16 → 32×32 → 64×64`).
5. **Cabeza Inversa Invariante (`54` rasgos → Parámetros):** un trazo dibujado a mano casi nunca empieza exactamente en $t=0$ ni tiene la misma escala o centrado que la fórmula analítica. Por eso `param_inverter` primero normaliza la escala por radio RMS y construye `54` descriptores resistentes al punto de inicio:
   - Amplitudes por frecuencia positiva y negativa $|c_{+k}|, |c_{-k}|$ y su suma $|c_{+k}| + |c_{-k}|$ (`k = 1..16`),
   - Producto cruzado normalizado entre armónicos fundamentales $c_{+1} \cdot c_{-1}$ (invariante a traslación temporal del trazo),
   - Momentos espaciales de segundo orden (`var_x`, `var_y`, `cov_xy`, `log_aspect`).
   Además, durante el entrenamiento recibe perturbaciones gaussianas leves ($\sigma = 0.014$) en los contornos para tolerar el pulso humano del Draw Pad.

### Función de pérdida total y criterio de guardado
Optimizada con `AdamW(lr = 3e-3, weight_decay = 1e-3)`, `CosineAnnealingLR` y `clip_grad_norm_(2.0)`:

$$\mathcal{L} = 3.8\,\mathcal{L}_{\text{puntos}} + 3.0\,\mathcal{L}_{\text{espectral}} + 1.1\,\mathcal{L}_{\text{tangente}} + 1.05\,\mathcal{L}_{\text{imagen}} + 1.4\,\mathcal{L}_{\text{inversa}} + 0.008\,\mathcal{D}_{\text{KL}}$$

Al terminar todas las épocas, **no se guarda el último epoch ciegamente**: se restauran automáticamente los pesos de la época con menor pérdida combinada de validación (`best_epoch`).

---

## 5. Qué Produce la App y Cómo Usarlo Fuera del Navegador

### Datasets reutilizables (`datasets/<dataset_id>/`)
Cada dataset generado se guarda listo para investigación en NumPy, PyTorch, pandas o descarga `.zip`:
- `images/sample_XXXX.png` — imágenes limpias `64×64` en escala de grises.
- `metadata.csv` y `dataset.jsonl` — parámetros exactos, fórmula compleja e energía de Parseval por muestra.
- `manifest.json` — esquema paramétrico completo, conteo y (cuando aplica) puntos embebidos del contorno personalizado.
- `tensors.npz` — archivo comprimido cargado en una línea desde Python:

```python
import numpy as np

data = np.load("datasets/demo_rosa_polar/tensors.npz")
X = data["X_params"]      # (N, P) float32 normalizado en [-1, 1]
raw = data["raw_params"]  # (N, P) float32 en unidades físicas reales
P = data["Y_points"]      # (N, 128, 2) float32 contornos cerrados
Y = data["Y_images"]      # (N, 64, 64) float32 normalizado en [0, 1]
```

### Inferencia independiente fuera de la app (`Exportar .py`)
Al descargar el paquete **`Exportar .py`** obtienes `model.pt`, `model_arch.py` y el script `infer.py` autocontenido para ejecutar inferencia desde tu propia terminal o integrar el modelo en otro proyecto:

```bash
python3 infer.py --params '{"petals": 7, "modulation": 0.62, "harmonics_m": 24}' --out rosa_7.png
```

Salida en stdout + archivo `rosa_7.png` (`64×64`):
```json
{"family_id": "rosa_polar", "points_shape": [128, 2], "saved_image": "rosa_7.png"}
```

---

## 6. Instalación, Ejecución Rápida y Experimentos Sugeridos

### Requisitos previos e instalación
Requiere **Python 3.10+** (verificado en macOS Apple Silicon con Python `3.11` y `torch 2.8.0`; usa aceleración `mps` automáticamente si está disponible o `cpu` en Linux/Windows):

```bash
git clone https://github.com/jjho05/fourier-ai-lab.git
cd fourier-ai-lab
python3 -m venv .venv
source .venv/bin/activate   # En Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Arrancar la aplicación
- **macOS (doble clic):** abre `Abrir_Fourier_AI_Lab.command`.
- **Terminal (macOS / Linux / Windows):**
  ```bash
  python3 iniciar.py
  ```
  El lanzador busca automáticamente un puerto libre en `127.0.0.1` (`4320..4339`) y abre la aplicación en tu navegador.

### 3 Experimentos Listos para Demostración en Vivo
1. **Truncamiento de Fourier y Energía de Parseval:** selecciona *Rosa Polar* (`m = 5`, $\beta = 0.48$) y baja el slider `Armónicos conservados (M)` de `24` a `4`; observa cómo desaparecen las frecuencias secundarias en la tabla de armónicos y baja el porcentaje de energía mientras el contorno pierde agudeza.
2. **Escalamiento de Datos en Vivo (`Benchmark 25% → 100%`):** pulsa **`Demo instantánea`** para cargar/entrenar `demo_rosa_polar` (`320` muestras) y ejecuta el benchmark; verás caer el error en píxeles y subir el IoU conforme la red ve `N=64`, `N=154` y `N=256` ejemplos sobre la misma validación.
3. **Problema Inverso desde Dibujo o Imagen:** con el modelo entrenado, abre **`Dibujar trazo`**, traza una estrella de ~5 o 6 puntas y presiona **`Estimar paráms`**: la red calcula los parámetros matemáticos más cercanos y superpone el contorno estimado contra tu dibujo original.

---

## 7. Pruebas Automatizadas, Arquitectura y API Técnica

### Ejecutar las pruebas end-to-end
La suite [`tests/test_pipeline.py`](tests/test_pipeline.py) verifica motor matemático, validación contra trazos degenerados, generación LHS, extracción OpenCV (estándar y adaptativa), entrenamiento PyTorch real, persistencia en disco (`.pt` y `.bench.json`), problema inverso, ejecución standalone de `infer.py` exportado, seguridad contra *path traversal* y endpoints FastAPI:

```bash
python3 -m unittest discover -s tests -v
```

### Responsabilidades de los módulos
- **`backend/fourier_engine.py`** — Catálogo paramétrico, evaluación DFT/IFFT, extracción adaptativa de siluetas con OpenCV y renderizador raster `64×64`.
- **`backend/dataset_builder.py`** — Muestreo estratificado LHS, exportación CSV/JSONL/NPZ/ZIP y persistencia autocontenida de contornos personalizados.
- **`backend/model_arch.py`** — Definición compartida del modelo `ConditionalFourierGenerator` (exportada también dentro del paquete standalone).
- **`backend/ai_trainer.py`** — Entrenamiento asíncrono `MPS/CPU`, seguimiento de métricas, curvas de escalamiento, inversión de contornos/imágenes y generador de `infer.py`.
- **`backend/server.py` & `web/`** — Servidor FastAPI, API REST e interfaz científica en HTML/CSS/Canvas Vanilla sin frameworks pesados ni dependencias CDN externas.

<details>
<summary><strong>Referencia completa de endpoints REST y estructura de carpetas</strong></summary>

| Método | Ruta | Función principal |
| :--- | :--- | :--- |
| `GET` | `/` | Sirve la mesa de trabajo (`web/index.html`) |
| `GET` | `/api/families` | Lista familias paramétricas y contornos `custom_*` |
| `POST` | `/api/upload-image` | Extrae contorno (`128×2`) desde `PNG/JPG` (`auto` / `otsu` / `adaptive`, `invert`) |
| `POST` | `/api/upload-points` | Valida y normaliza un trazo `[x, y]` del Draw Pad como contorno FFT persistente |
| `DELETE` | `/api/custom-contours/{family_id}` | Elimina un contorno personalizado del catálogo activo |
| `POST` | `/api/preview` | Evalúa parámetros actuales y devuelve contorno, epiciclos, espectro, fórmula y `PNG 64×64` |
| `POST` | `/api/datasets/generate` | Genera un dataset (`16..1500` muestras) con muestreo LHS |
| `POST` | `/api/datasets/append` | Añade manualmente la variación actual al dataset activo |
| `GET` | `/api/datasets` | Lista datasets disponibles y sus manifiestos |
| `GET` | `/api/datasets/{dataset_id}` | Devuelve manifiesto y muestras paginadas |
| `GET` | `/api/datasets/{dataset_id}/inspect` | Entrega vista previa de `metadata.csv` y formas de `tensors.npz` |
| `POST` | `/api/demo/bootstrap` | Crea y entrena `demo_rosa_polar` (`320` muestras, `80` épocas) |
| `DELETE` | `/api/datasets/{dataset_id}` | Elimina el dataset y sus checkpoints asociados (`.pt` y `.bench.json`) |
| `GET` | `/api/datasets/{dataset_id}/images/{image_name}` | Sirve una imagen `.png` específica del dataset |
| `GET` | `/api/datasets/{dataset_id}/zip` | Descarga el dataset completo comprimido en `.zip` |
| `POST` | `/api/train` | Inicia entrenamiento asíncrono en PyTorch |
| `GET` | `/api/train/{dataset_id}` | Devuelve estado, historial de pérdida por época y métricas finales |
| `POST` | `/api/predict` | Sintetiza curva + `PNG` desde parámetros inéditos/latentes vs Fourier exacto |
| `POST` | `/api/invert` | Estima parámetros matemáticos desde coordenadas `[x, y]` |
| `POST` | `/api/invert-image` | Estima parámetros directamente desde una imagen subida (`PNG/JPG`) |
| `POST` | `/api/benchmark` | Ejecuta la curva de escalamiento (`25% / 60% / 100%`) |
| `GET` | `/api/benchmark/{dataset_id}` | Devuelve resultados persistidos del benchmark |
| `GET` | `/api/train/{dataset_id}/export` | Descarga paquete `.zip` autocontenido con `model.pt`, `model_arch.py` e `infer.py` |

```text
fourier-ai-lab/
├── Abrir_Fourier_AI_Lab.command   # Lanzador directo en macOS
├── iniciar.py                     # Selector de puerto libre y arranque Uvicorn
├── requirements.txt               # FastAPI, PyTorch, OpenCV, NumPy, Pillow
├── LICENSE                        # Licencia MIT
├── README.md                      # Documentación científica y técnica
├── docs/                          # Capturas verificadas de la mesa de trabajo
├── backend/                       # Motor Fourier, dataset LHS, modelo PyTorch y servidor FastAPI
├── web/                           # Interfaz HTML/CSS/JS Canvas Vanilla
├── tests/                         # Suite end-to-end (unittest + TestClient)
├── custom_contours/               # Contornos extraídos en ejecución (.gitkeep)
├── datasets/                      # Datasets generados localmente (.gitkeep)
└── models/                        # Checkpoints .pt y .bench.json locales (.gitkeep)
```

</details>
