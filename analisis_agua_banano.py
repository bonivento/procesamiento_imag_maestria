"""
=============================================================================
ANÁLISIS DE IMÁGENES MULTIESPECTRALES - DETECCIÓN DE AGUA EN HOJAS DE BANANO
=============================================================================
Drone       : DJI Phantom 4 Multispectral (P4M)
Sensor      : 5 cámaras monocromo sincronizadas
Resolución  : 1600 × 1300 px por banda
Profundidad : uint16 (0 – 65535 DN)

Bandas espectrales del P4M:
  _1 → Azul    (Blue)      450 nm
  _2 → Verde   (Green)     560 nm
  _3 → Rojo    (Red)       650 nm
  _4 → Borde-R (RedEdge)   730 nm
  _5 → IRC     (NIR)       840 nm

Índices vegetativos calculados:
  NDVI  = (NIR − Red) / (NIR + Red)          → vigor vegetativo general
  NDWI  = (Green − NIR) / (Green + NIR)       → contenido de agua en hoja
  NDRE  = (NIR − RedEdge) / (NIR + RedEdge)   → estrés temprano / clorofila
  GNDVI = (NIR − Green) / (NIR + Green)       → índice complementario al NDVI

Flujo de trabajo:
  1. Descubrimiento y agrupación de archivos TIF por captura.
  2. Carga y normalización de las 5 bandas espectrales.
  3. Segmentación de hojas respecto al fondo mediante umbralización de NDVI
     + operaciones morfológicas.
  4. Etiquetado de regiones conexas para aislar hojas individuales.
  5. Cálculo de NDWI por hoja y clasificación como "CON AGUA" / "SIN AGUA".
  6. Visualización y exportación de resultados (figuras PNG + CSV).

Dependencias: numpy, matplotlib, rasterio, scikit-image, scipy, tqdm
              (sin pandas – compatibilidad con entornos con WDAC restringido)

Autor    : Análisis automático asistido por Claude Code
Fecha    : 2026-02-17
=============================================================================
"""

import os
import re
import csv
import json
import warnings
from pathlib import Path
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")                      # backend sin pantalla (sin Tkinter)
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import Normalize, ListedColormap
from matplotlib.cm import ScalarMappable

import rasterio
from skimage import filters, morphology, measure, segmentation, color
from scipy import ndimage
from tqdm import tqdm

warnings.filterwarnings("ignore")          # silenciar warnings de georreferencia

# =============================================================================
# 1. CONFIGURACIÓN GLOBAL
# =============================================================================

# Rutas principales
IMAGE_DIR  = Path(r"C:\maestria\ImaDrones\DCIM\100MEDIA")
OUTPUT_DIR = Path(r"C:\maestria\ImaDrones\resultados")

# Sufijos de banda del P4M (índice del 1 al 5 en el nombre del archivo)
BAND_BLUE     = 1   # 450 nm
BAND_GREEN    = 2   # 560 nm
BAND_RED      = 3   # 650 nm
BAND_REDEDGE  = 4   # 730 nm
BAND_NIR      = 5   # 840 nm

# Parámetros de segmentación de hojas
NDVI_UMBRAL       = 0.10   # NDVI mínimo para considerar píxel como vegetación
AREA_MIN_PX       = 800    # área mínima de región para ser considerada hoja (px²)
RADIO_CIERRE      = 5      # radio del elemento estructural para cierre morfológico
RADIO_APERTURA    = 3      # radio del elemento estructural para apertura morfológica

# Parámetros de detección de agua
NDWI_UMBRAL_AGUA  = -0.05  # NDWI > umbral → presencia de agua en la hoja
                           # Hojas saludables: NDWI ≈ −0.2 a −0.5 (NIR >> Green)
                           # Hojas con agua libre: NDWI → 0 o positivo

# Resolución de figuras
DPI = 150

# Campos del CSV de resultados
CAMPOS_CSV = [
    "captura_id", "id_hoja", "area_px",
    "ndvi_media", "ndvi_std",
    "ndwi_media", "ndwi_max", "ndwi_std",
    "ndre_media", "gndvi_media",
    "fraccion_agua", "tiene_agua",
]

# =============================================================================
# 2. FUNCIONES AUXILIARES
# =============================================================================

def descubrir_grupos(directorio: Path) -> dict:
    """
    Agrupa los archivos TIF por número de captura.

    El P4M genera para cada disparo:
      DJI_XXXX0.JPG  → vista previa RGB
      DJI_XXXX1.TIF  → banda Azul
      DJI_XXXX2.TIF  → banda Verde
      DJI_XXXX3.TIF  → banda Roja
      DJI_XXXX4.TIF  → banda RedEdge
      DJI_XXXX5.TIF  → banda NIR

    Retorna:
        dict { numero_captura (str) : { banda (int) : ruta (Path) } }
    """
    patron = re.compile(r"^DJI_(\d{3})([1-5])\.TIF$", re.IGNORECASE)
    grupos = defaultdict(dict)

    for archivo in sorted(directorio.glob("*.TIF")):
        m = patron.match(archivo.name)
        if m:
            captura = m.group(1)          # ej. "001"
            banda   = int(m.group(2))     # 1-5
            grupos[captura][banda] = archivo

    # Conservar sólo grupos completos (5 bandas)
    grupos_completos = {k: v for k, v in grupos.items() if len(v) == 5}
    return dict(sorted(grupos_completos.items()))


def cargar_banda(ruta: Path) -> np.ndarray:
    """
    Lee una banda TIF y la retorna como array float32 normalizado [0, 1].

    Normalización: divide por el máximo teórico del tipo uint16 (65535).
    Esto convierte DN a valores relativos sin requerir paneles de calibración.
    """
    with rasterio.open(ruta) as ds:
        datos = ds.read(1).astype(np.float32)
    datos = datos / 65535.0
    return datos


def cargar_grupo(bandas: dict) -> dict:
    """
    Carga las 5 bandas de un grupo y retorna un diccionario de arrays float32.

    Args:
        bandas: { numero_banda: Path }

    Retorna:
        { "blue", "green", "red", "rededge", "nir" : np.ndarray }
    """
    return {
        "blue"    : cargar_banda(bandas[BAND_BLUE]),
        "green"   : cargar_banda(bandas[BAND_GREEN]),
        "red"     : cargar_banda(bandas[BAND_RED]),
        "rededge" : cargar_banda(bandas[BAND_REDEDGE]),
        "nir"     : cargar_banda(bandas[BAND_NIR]),
    }


def calcular_indice(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    """
    Calcula un índice normalizado (num/den) con seguridad numérica.
    Donde el denominador es ≈ 0, el índice vale 0.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        idx = np.where(np.abs(den) > 1e-8, num / den, 0.0)
    return idx.astype(np.float32)


def calcular_indices(b: dict) -> dict:
    """
    Calcula los cuatro índices vegetativos a partir de las bandas cargadas.

    NDVI  = (NIR − Red)     / (NIR + Red)
    NDWI  = (Green − NIR)   / (Green + NIR)
    NDRE  = (NIR − RedEdge) / (NIR + RedEdge)
    GNDVI = (NIR − Green)   / (NIR + Green)
    """
    ndvi  = calcular_indice(b["nir"] - b["red"],     b["nir"] + b["red"])
    ndwi  = calcular_indice(b["green"] - b["nir"],   b["green"] + b["nir"])
    ndre  = calcular_indice(b["nir"] - b["rededge"], b["nir"] + b["rededge"])
    gndvi = calcular_indice(b["nir"] - b["green"],   b["nir"] + b["green"])
    return {"ndvi": ndvi, "ndwi": ndwi, "ndre": ndre, "gndvi": gndvi}


def rgb_falso_color(b: dict, gamma: float = 0.5) -> np.ndarray:
    """
    Crea una imagen RGB de falso color: canales NIR, Red, Green.
    Aplica corrección gamma para mejorar el contraste visual.
    Retorna array uint8 (H, W, 3).
    """
    def norm(x):
        mn, mx = x.min(), x.max()
        return (x - mn) / (mx - mn + 1e-8)

    rgb = np.stack([norm(b["nir"]), norm(b["red"]), norm(b["green"])], axis=-1)
    rgb = np.power(np.clip(rgb, 0, 1), gamma)
    return (rgb * 255).astype(np.uint8)


def rgb_color_natural(b: dict, gamma: float = 0.5) -> np.ndarray:
    """
    Crea una imagen RGB aproximada con las bandas Red, Green, Blue.
    """
    def norm(x):
        mn, mx = x.min(), x.max()
        return (x - mn) / (mx - mn + 1e-8)

    rgb = np.stack([norm(b["red"]), norm(b["green"]), norm(b["blue"])], axis=-1)
    rgb = np.power(np.clip(rgb, 0, 1), gamma)
    return (rgb * 255).astype(np.uint8)


# =============================================================================
# 3. SEGMENTACIÓN DE HOJAS
# =============================================================================

def segmentar_hojas(ndvi: np.ndarray) -> tuple:
    """
    Separa las hojas del fondo usando el índice NDVI.

    Proceso:
      a) Umbralización por NDVI_UMBRAL → máscara binaria inicial.
      b) Cierre morfológico → rellena huecos pequeños dentro de hojas.
      c) Apertura morfológica → elimina objetos pequeños (ruido, tierra, etc.).
      d) Relleno de huecos internos (fill holes).
      e) Etiquetado de regiones conexas.
      f) Filtro por área mínima.

    Retorna:
        mascara_bin (H, W, bool)  : máscara de vegetación limpia
        etiquetas   (H, W, int)   : cada región numerada (0 = fondo)
        n_hojas     (int)         : número total de hojas detectadas
    """
    # a) Umbralización
    mascara = ndvi > NDVI_UMBRAL

    # b) Cierre morfológico: une fragmentos cercanos dentro de una hoja
    elem_cierre  = morphology.disk(RADIO_CIERRE)
    mascara = morphology.binary_closing(mascara, elem_cierre)

    # c) Apertura morfológica: elimina ruido de píxeles aislados
    elem_apertura = morphology.disk(RADIO_APERTURA)
    mascara = morphology.binary_opening(mascara, elem_apertura)

    # d) Relleno de huecos cerrados dentro de la máscara
    mascara = ndimage.binary_fill_holes(mascara)

    # e) Etiquetado de regiones conexas
    etiquetas, n_regiones = ndimage.label(mascara)

    # f) Eliminar regiones por debajo del área mínima
    for lbl in range(1, n_regiones + 1):
        if np.sum(etiquetas == lbl) < AREA_MIN_PX:
            etiquetas[etiquetas == lbl] = 0

    # Re-etiquetado consecutivo tras eliminación
    etiquetas, n_hojas = ndimage.label(etiquetas > 0)
    mascara_bin = etiquetas > 0

    return mascara_bin, etiquetas, n_hojas


# =============================================================================
# 4. ANÁLISIS POR HOJA
# =============================================================================

def analizar_hojas(captura_id: str, etiquetas: np.ndarray,
                   indices: dict) -> list:
    """
    Para cada hoja etiquetada calcula estadísticas de los índices espectrales.

    Retorna una lista de diccionarios (un dict por hoja) con los campos:
      captura_id, id_hoja, area_px,
      ndvi_media, ndvi_std,
      ndwi_media, ndwi_max, ndwi_std,
      ndre_media, gndvi_media,
      fraccion_agua, tiene_agua
    """
    registros = []
    ids_hojas = np.unique(etiquetas[etiquetas > 0])

    for lbl in ids_hojas:
        mascara_hoja = etiquetas == lbl
        n_px = int(np.sum(mascara_hoja))

        ndvi_vals  = indices["ndvi"][mascara_hoja]
        ndwi_vals  = indices["ndwi"][mascara_hoja]
        ndre_vals  = indices["ndre"][mascara_hoja]
        gndvi_vals = indices["gndvi"][mascara_hoja]

        frac_agua  = float(np.mean(ndwi_vals > NDWI_UMBRAL_AGUA))
        tiene_agua = bool(frac_agua > 0.10)   # ≥10% del área con NDWI elevado

        registros.append({
            "captura_id"    : captura_id,
            "id_hoja"       : int(lbl),
            "area_px"       : n_px,
            "ndvi_media"    : round(float(np.mean(ndvi_vals)),  4),
            "ndvi_std"      : round(float(np.std(ndvi_vals)),   4),
            "ndwi_media"    : round(float(np.mean(ndwi_vals)),  4),
            "ndwi_max"      : round(float(np.max(ndwi_vals)),   4),
            "ndwi_std"      : round(float(np.std(ndwi_vals)),   4),
            "ndre_media"    : round(float(np.mean(ndre_vals)),  4),
            "gndvi_media"   : round(float(np.mean(gndvi_vals)), 4),
            "fraccion_agua" : round(frac_agua, 4),
            "tiene_agua"    : tiene_agua,
        })

    return registros


# =============================================================================
# 5. VISUALIZACIÓN
# =============================================================================

def mapeo_colores_hojas(etiquetas: np.ndarray, registros: list) -> np.ndarray:
    """
    Crea una imagen RGBA donde cada hoja tiene color según su estado:
      - Verde    → hoja sana (sin agua)
      - Azul     → hoja CON AGUA detectada
      - Gris     → fondo
    """
    H, W = etiquetas.shape
    rgba = np.zeros((H, W, 4), dtype=np.float32)

    # Fondo gris semitransparente
    rgba[etiquetas == 0] = [0.4, 0.4, 0.4, 0.3]

    agua_ids = {r["id_hoja"] for r in registros if r["tiene_agua"]}

    for r in registros:
        lbl  = r["id_hoja"]
        mask = etiquetas == lbl
        if lbl in agua_ids:
            rgba[mask] = [0.1, 0.4, 1.0, 0.75]    # azul → agua
        else:
            rgba[mask] = [0.15, 0.80, 0.15, 0.75]  # verde → sin agua

    return rgba


def generar_figura(captura_id: str, bandas: dict, indices: dict,
                   etiquetas: np.ndarray, registros: list,
                   ruta_salida: Path) -> None:
    """
    Genera y guarda la figura resumen de una captura con 6 paneles:
      [0,0] Color natural (RGB)
      [0,1] Falso color (NIR-R-G)
      [0,2] NDVI con máscara de vegetación
      [1,0] NDWI completo
      [1,1] Clasificación de hojas (verde=sin agua / azul=con agua)
      [1,2] NDWI enmascarado a hojas
    """
    n_hojas   = len(registros)
    con_agua  = sum(1 for r in registros if r["tiene_agua"])
    sin_agua  = n_hojas - con_agua

    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle(
        f"Captura {captura_id}  —  Detección de agua en hojas de banano\n"
        f"Hojas detectadas: {n_hojas}  |  Con agua: {con_agua}  "
        f"|  Sin agua: {sin_agua}",
        fontsize=14, fontweight="bold", y=0.98
    )

    # --- Panel [0,0]: Color natural ---
    ax = axes[0, 0]
    ax.imshow(rgb_color_natural(bandas))
    ax.set_title("Color natural  (R–G–B)", fontsize=11)
    ax.axis("off")

    # --- Panel [0,1]: Falso color NIR-R-G ---
    ax = axes[0, 1]
    ax.imshow(rgb_falso_color(bandas))
    ax.set_title("Falso color  (NIR–R–G)", fontsize=11)
    ax.axis("off")

    # --- Panel [0,2]: NDVI ---
    ax = axes[0, 2]
    im = ax.imshow(indices["ndvi"], cmap="RdYlGn", vmin=-0.3, vmax=0.8)
    ax.contour(etiquetas > 0, colors="black", linewidths=0.5, levels=[0.5])
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="NDVI")
    ax.set_title("NDVI  (vigor vegetativo)", fontsize=11)
    ax.axis("off")

    # --- Panel [1,0]: NDWI completo ---
    ax = axes[1, 0]
    im = ax.imshow(indices["ndwi"], cmap="coolwarm_r", vmin=-0.6, vmax=0.4)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="NDWI")
    ax.set_title("NDWI  (contenido de agua)", fontsize=11)
    ax.axis("off")

    # --- Panel [1,1]: Clasificación de hojas ---
    ax = axes[1, 1]
    ax.imshow(rgb_color_natural(bandas), alpha=0.6)
    ax.imshow(mapeo_colores_hojas(etiquetas, registros))
    # Anotar ID y NDWI en cada hoja
    props = measure.regionprops(etiquetas)
    for prop in props:
        lbl = prop.label
        cy, cx = prop.centroid
        fila = next((r for r in registros if r["id_hoja"] == lbl), None)
        if fila:
            ax.text(cx, cy,
                    f"H{lbl}\n{fila['ndwi_media']:.2f}",
                    ha="center", va="center", fontsize=6.5,
                    color="white", fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.1", fc="black", alpha=0.45))
    patch_agua = mpatches.Patch(color=(0.1, 0.4, 1.0),   label="Con agua")
    patch_sano = mpatches.Patch(color=(0.15, 0.80, 0.15), label="Sin agua")
    ax.legend(handles=[patch_agua, patch_sano], loc="lower right",
              fontsize=8, framealpha=0.8)
    ax.set_title("Clasificación por hoja  (NDWI)", fontsize=11)
    ax.axis("off")

    # --- Panel [1,2]: NDWI enmascarado a hojas ---
    ax = axes[1, 2]
    ndwi_masked = np.where(etiquetas > 0, indices["ndwi"], np.nan)
    im = ax.imshow(ndwi_masked, cmap="coolwarm_r", vmin=-0.6, vmax=0.4)
    ax.contour(etiquetas > 0, colors="black", linewidths=0.4, levels=[0.5])
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="NDWI")
    ax.set_title("NDWI sobre hojas  (sin fondo)", fontsize=11)
    ax.axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(ruta_salida, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def generar_figura_ndwi_detalle(captura_id: str,
                                 registros: list,
                                 ruta_salida: Path) -> None:
    """
    Figura complementaria: barras de NDWI por hoja y scatter NDVI vs NDWI.
    """
    if not registros:
        return

    ids     = [r["id_hoja"] for r in registros]
    ndwis   = [r["ndwi_media"] for r in registros]
    ndvis   = [r["ndvi_media"] for r in registros]
    areas   = [r["area_px"] for r in registros]
    tiene_a = [r["tiene_agua"] for r in registros]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"Captura {captura_id} — Distribución NDWI por hoja",
                 fontsize=13)

    # Barras de NDWI medio
    ax = axes[0]
    colores = ["steelblue" if t else "forestgreen" for t in tiene_a]
    bars = ax.bar([str(i) for i in ids], ndwis, color=colores,
                  edgecolor="k", linewidth=0.5)
    ax.axhline(NDWI_UMBRAL_AGUA, color="red", linestyle="--", linewidth=1.5,
               label=f"Umbral agua  ({NDWI_UMBRAL_AGUA})")
    for bar, val in zip(bars, ndwis):
        ax.text(bar.get_x() + bar.get_width() / 2,
                val + 0.01 if val >= 0 else val - 0.025,
                f"{val:.2f}", ha="center", va="bottom", fontsize=7)
    patch_a = mpatches.Patch(color="steelblue",   label="Con agua")
    patch_s = mpatches.Patch(color="forestgreen", label="Sin agua")
    ax.legend(handles=[patch_a, patch_s], fontsize=8)
    ax.set_xlabel("ID de hoja")
    ax.set_ylabel("NDWI medio")
    ax.set_title("NDWI medio por hoja")

    # Scatter NDVI vs NDWI
    ax2 = axes[1]
    colores_sc = ["steelblue" if t else "forestgreen" for t in tiene_a]
    sc = ax2.scatter(ndvis, ndwis,
                     c=[1 if t else 0 for t in tiene_a],
                     cmap=ListedColormap(["forestgreen", "steelblue"]),
                     s=[a / 50 + 20 for a in areas],
                     edgecolors="k", linewidths=0.5, alpha=0.85,
                     vmin=0, vmax=1)
    ax2.axhline(NDWI_UMBRAL_AGUA, color="red", linestyle="--",
                linewidth=1.2, label=f"Umbral NDWI={NDWI_UMBRAL_AGUA}")
    for i, r in enumerate(registros):
        ax2.annotate(f"H{r['id_hoja']}",
                     (ndvis[i], ndwis[i]),
                     fontsize=7, ha="left", va="bottom")
    ax2.set_xlabel("NDVI medio")
    ax2.set_ylabel("NDWI medio")
    ax2.set_title("NDVI vs NDWI por hoja\n(tamaño ∝ área de hoja)")
    ax2.legend(fontsize=8)
    plt.colorbar(
        ScalarMappable(norm=Normalize(0, 1),
                       cmap=ListedColormap(["forestgreen", "steelblue"])),
        ax=ax2, ticks=[0.25, 0.75],
        format=lambda x, _: "Sin agua" if x < 0.5 else "Con agua"
    )

    plt.tight_layout()
    plt.savefig(ruta_salida, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# 6. PIPELINE POR CAPTURA
# =============================================================================

def procesar_captura(captura_id: str, bandas_rutas: dict,
                     dir_salida: Path) -> list:
    """
    Ejecuta el pipeline completo para una captura multispectral:
      1. Carga las 5 bandas.
      2. Calcula los 4 índices vegetativos.
      3. Segmenta hojas vs. fondo.
      4. Analiza cada hoja.
      5. Genera y guarda figuras.
      6. Retorna lista de registros (dicts) con resultados.
    """
    # 1. Carga de bandas
    bandas = cargar_grupo(bandas_rutas)

    # 2. Cálculo de índices
    indices = calcular_indices(bandas)

    # 3. Segmentación
    mascara, etiquetas, n_hojas = segmentar_hojas(indices["ndvi"])

    if n_hojas == 0:
        return []

    # 4. Análisis estadístico
    registros = analizar_hojas(captura_id, etiquetas, indices)

    # 5. Figuras
    generar_figura(
        captura_id, bandas, indices, etiquetas, registros,
        dir_salida / f"captura_{captura_id}_clasificacion.png"
    )
    generar_figura_ndwi_detalle(
        captura_id, registros,
        dir_salida / f"captura_{captura_id}_ndwi_detalle.png"
    )

    return registros


# =============================================================================
# 7. RESUMEN GLOBAL
# =============================================================================

def generar_resumen_global(todos_registros: list, dir_salida: Path) -> None:
    """
    Genera el gráfico de resumen con todas las capturas procesadas.
    """
    if not todos_registros:
        return

    # Agrupar por captura
    capturas = {}
    for r in todos_registros:
        cid = r["captura_id"]
        if cid not in capturas:
            capturas[cid] = {"total": 0, "con_agua": 0, "sin_agua": 0}
        capturas[cid]["total"] += 1
        if r["tiene_agua"]:
            capturas[cid]["con_agua"] += 1
        else:
            capturas[cid]["sin_agua"] += 1

    # Datos globales
    todos_ndwi_agua    = [r["ndwi_media"] for r in todos_registros if r["tiene_agua"]]
    todos_ndwi_no_agua = [r["ndwi_media"] for r in todos_registros if not r["tiene_agua"]]

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("Resumen global — Detección de agua en hojas de banano",
                 fontsize=14)

    # Barras por captura
    ax = axes[0]
    cids     = sorted(capturas.keys())
    sin_agua = [capturas[c]["sin_agua"]  for c in cids]
    con_agua = [capturas[c]["con_agua"]  for c in cids]
    x = np.arange(len(cids))
    w = 0.35
    ax.bar(x - w/2, sin_agua,  w, label="Sin agua",  color="forestgreen", edgecolor="k")
    ax.bar(x + w/2, con_agua,  w, label="Con agua",  color="steelblue",   edgecolor="k")
    ax.set_xticks(x)
    ax.set_xticklabels(cids, rotation=45, ha="right", fontsize=7)
    ax.set_xlabel("Captura")
    ax.set_ylabel("Número de hojas")
    ax.set_title("Hojas detectadas por captura")
    ax.legend()

    # Histograma global NDWI
    ax2 = axes[1]
    todos_ndwi = [r["ndwi_media"] for r in todos_registros]
    bins = np.linspace(min(todos_ndwi), max(todos_ndwi), 30)
    if todos_ndwi_no_agua:
        ax2.hist(todos_ndwi_no_agua, bins=bins, alpha=0.7,
                 color="forestgreen", label="Sin agua", edgecolor="k")
    if todos_ndwi_agua:
        ax2.hist(todos_ndwi_agua, bins=bins, alpha=0.7,
                 color="steelblue", label="Con agua", edgecolor="k")
    ax2.axvline(NDWI_UMBRAL_AGUA, color="red", linestyle="--",
                label=f"Umbral ({NDWI_UMBRAL_AGUA})")
    ax2.set_xlabel("NDWI medio")
    ax2.set_ylabel("Frecuencia")
    ax2.set_title("Distribución global de NDWI por hoja")
    ax2.legend()

    plt.tight_layout()
    plt.savefig(dir_salida / "resumen_global.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# 8. PUNTO DE ENTRADA
# =============================================================================

def main():
    print("=" * 70)
    print("  DETECCIÓN DE AGUA EN HOJAS DE BANANO — P4 Multispectral")
    print("=" * 70)

    # Crear directorio de salida
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Descubrir grupos de imágenes
    grupos = descubrir_grupos(IMAGE_DIR)
    n_total = len(grupos)
    print(f"\nCapturas completas encontradas: {n_total}")

    if n_total == 0:
        print("ERROR: No se encontraron grupos TIF completos en", IMAGE_DIR)
        return

    # Procesar cada captura
    todos_registros = []
    for captura_id, bandas_rutas in tqdm(grupos.items(),
                                          desc="Procesando capturas",
                                          unit="captura"):
        try:
            registros = procesar_captura(captura_id, bandas_rutas, OUTPUT_DIR)
            todos_registros.extend(registros)
        except Exception as e:
            print(f"\n  [ADVERTENCIA] Captura {captura_id}: {e}")

    # Guardar CSV con todos los resultados
    if todos_registros:
        csv_path = OUTPUT_DIR / "resultados_hojas.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=CAMPOS_CSV)
            writer.writeheader()
            writer.writerows(todos_registros)

        # Estadísticas globales
        n_hojas   = len(todos_registros)
        con_agua  = sum(1 for r in todos_registros if r["tiene_agua"])
        sin_agua  = n_hojas - con_agua
        ndwi_med  = sum(r["ndwi_media"] for r in todos_registros) / n_hojas

        print("\n" + "=" * 70)
        print("  RESULTADOS GLOBALES")
        print("=" * 70)
        print(f"  Capturas procesadas : {len(grupos)}")
        print(f"  Hojas detectadas    : {n_hojas}")
        print(f"  Hojas CON agua      : {con_agua}")
        print(f"  Hojas SIN agua      : {sin_agua}")
        print(f"  NDWI medio global   : {ndwi_med:.4f}")

        # Tabla de hojas con agua
        hojas_agua = [r for r in todos_registros if r["tiene_agua"]]
        if hojas_agua:
            print(f"\n  {'Captura':<10} {'Hoja':<6} {'Area(px)':<10} "
                  f"{'NDWI_med':<10} {'NDWI_max':<10} {'Frac_agua':<10}")
            print("  " + "-" * 58)
            for r in hojas_agua:
                print(f"  {r['captura_id']:<10} {r['id_hoja']:<6} "
                      f"{r['area_px']:<10} {r['ndwi_media']:<10.4f} "
                      f"{r['ndwi_max']:<10.4f} {r['fraccion_agua']:<10.4f}")

        # Guardar resumen JSON
        resumen = {
            "capturas_procesadas" : int(len(grupos)),
            "total_hojas"         : n_hojas,
            "hojas_con_agua"      : con_agua,
            "hojas_sin_agua"      : sin_agua,
            "ndwi_medio_global"   : round(ndwi_med, 4),
            "parametros": {
                "umbral_ndvi"      : NDVI_UMBRAL,
                "umbral_ndwi_agua" : NDWI_UMBRAL_AGUA,
                "area_min_px"      : AREA_MIN_PX,
                "radio_cierre_px"  : RADIO_CIERRE,
                "radio_apertura_px": RADIO_APERTURA,
            }
        }
        with open(OUTPUT_DIR / "resumen.json", "w", encoding="utf-8") as f:
            json.dump(resumen, f, indent=2, ensure_ascii=False)

        # Gráfico global
        generar_resumen_global(todos_registros, OUTPUT_DIR)

        print(f"\n  Archivos generados en: {OUTPUT_DIR}")
        print(f"    resultados_hojas.csv  → datos por hoja")
        print(f"    resumen.json          → estadísticas globales")
        print(f"    resumen_global.png    → figura de resumen")
        print(f"    captura_XXX_*.png     → figuras por captura")
    else:
        print("\nNo se generaron resultados (sin hojas detectadas en ninguna captura).")

    print("\n  Proceso finalizado.")


if __name__ == "__main__":
    main()
