"""
Funciones utilitarias compartidas para el análisis de detección de agua
en imágenes multiespectrales DJI P4 Multispectral.
"""

from __future__ import annotations
import re
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import rasterio
from rasterio.errors import NotGeoreferencedWarning

# Silenciar advertencia de georreferenciación (imágenes sin SRC)
warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)


# ── Mapeo de bandas ───────────────────────────────────────────────────────────
BAND_MAP = {
    "Blue":    1,
    "Green":   2,
    "Red":     3,
    "RedEdge": 4,
    "NIR":     5,
}
BAND_IDX_TO_NAME = {v: k for k, v in BAND_MAP.items()}


# ── Descubrimiento de escenas ────────────────────────────────────────────────

def discover_scenes(data_dir: Path) -> Dict[str, Dict[str, Path]]:
    """
    Detecta todas las escenas en data_dir siguiendo el patrón DJI_XXYY.TIF.

    El dígito final YY (1-5) indica la banda:
        1=Blue, 2=Green, 3=Red, 4=RedEdge, 5=NIR

    Returns
    -------
    dict  { scene_id: { band_name: path } }
        Ordenado por scene_id ascendente.
        Solo incluye escenas con las 5 bandas disponibles.
    """
    pattern = re.compile(r"^DJI_(\d{3})([1-5])\.TIF$", re.IGNORECASE)
    scene_files: Dict[str, Dict[int, Path]] = {}

    for tif in sorted(data_dir.glob("DJI_*.TIF")):
        m = pattern.match(tif.name)
        if not m:
            continue
        scene_id = m.group(1)   # e.g. "001"
        band_idx = int(m.group(2))  # 1-5
        scene_files.setdefault(scene_id, {})[band_idx] = tif

    # Filtrar escenas incompletas
    complete: Dict[str, Dict[str, Path]] = {}
    for sid, bands in sorted(scene_files.items()):
        if set(bands.keys()) == {1, 2, 3, 4, 5}:
            complete[sid] = {BAND_IDX_TO_NAME[b]: bands[b] for b in sorted(bands)}

    return complete


# ── Carga de bandas ──────────────────────────────────────────────────────────

def load_scene(
    scene_bands: Dict[str, Path],
    normalize: bool = True,
    p_low: float = 1,
    p_high: float = 99,
) -> Dict[str, np.ndarray]:
    """
    Carga las 5 bandas de una escena como arrays float32 [0, 1].

    Parameters
    ----------
    scene_bands : dict  { band_name: path }
    normalize   : si True, normaliza por percentiles globales de cada banda
    p_low, p_high : percentiles de normalización

    Returns
    -------
    dict  { band_name: np.ndarray (H, W) float32 }
    """
    arrays: Dict[str, np.ndarray] = {}
    for band_name, path in scene_bands.items():
        with rasterio.open(path) as src:
            arr = src.read(1).astype(np.float32)
        if normalize:
            lo = np.percentile(arr, p_low)
            hi = np.percentile(arr, p_high)
            arr = np.clip((arr - lo) / (hi - lo + 1e-8), 0.0, 1.0)
        else:
            arr = arr / 65535.0  # 16-bit -> [0,1]
        arrays[band_name] = arr
    return arrays


def stack_bands(scene_arrays: Dict[str, np.ndarray]) -> np.ndarray:
    """
    Apila las bandas en orden estándar (Blue, Green, Red, RedEdge, NIR).

    Returns
    -------
    np.ndarray  (5, H, W) float32
    """
    order = ["Blue", "Green", "Red", "RedEdge", "NIR"]
    return np.stack([scene_arrays[b] for b in order], axis=0)


# ── Cálculo de índices espectrales ───────────────────────────────────────────

def safe_ratio(a: np.ndarray, b: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """División segura evitando cero en denominador."""
    return a / (b + eps)


def compute_index(band_id: str, arrays: Dict[str, np.ndarray]) -> np.ndarray:
    """
    Calcula un índice espectral dado su identificador.

    Parameters
    ----------
    band_id : str  – identificador del índice (ver 00_config.SPECTRAL_INDICES)
    arrays  : dict – { band_name: np.ndarray }

    Returns
    -------
    np.ndarray (H, W) float32
    """
    B = arrays.get("Blue",    np.zeros((1, 1), dtype=np.float32))
    G = arrays.get("Green",   np.zeros((1, 1), dtype=np.float32))
    R = arrays.get("Red",     np.zeros((1, 1), dtype=np.float32))
    RE = arrays.get("RedEdge", np.zeros((1, 1), dtype=np.float32))
    N = arrays.get("NIR",     np.zeros((1, 1), dtype=np.float32))

    eps = 1e-8

    # Índices normalizados [-1, 1]: directos
    ndvi_val        = (N - R)  / (N + R  + eps)
    ndwi_val        = (G - N)  / (G + N  + eps)
    ndwi_re_val     = (G - RE) / (G + RE + eps)
    ndre_val        = (N - RE) / (N + RE + eps)
    gndvi_val       = (N - G)  / (N + G  + eps)
    lswi_val        = (N - RE) / (N + RE + eps)
    mndwi_re_val    = (G - N)  / (G + N + RE + eps)
    wi_approx_val   = (N - R)  / (N + R + G + eps)
    slavi_val       = N        / (R + N  + eps)
    bi_val          = np.sqrt(np.clip((B**2 + G**2 + R**2) / 3.0, 0, None))
    spec_cont_val   = B - N

    # Índices de ratio: requieren clipping para evitar divergencia
    # cuando el denominador se aproxima a cero en imágenes normalizadas
    cire_val  = np.clip(safe_ratio(N, RE) - 1,    -10.0, 50.0)
    nir_g_val = np.clip(safe_ratio(N, G),           0.0, 20.0)
    nrvi_val  = np.clip(safe_ratio(N - R, R),      -5.0, 20.0)

    formulas = {
        "NDWI":         ndwi_val,
        "NDWI_RE":      ndwi_re_val,
        "NDVI":         ndvi_val,
        "NDRE":         ndre_val,
        "GNDVI":        gndvi_val,
        "CIre":         cire_val,
        "NIR_G":        nir_g_val,
        "WI_approx":    wi_approx_val,
        "SLAVI":        slavi_val,
        "BI":           bi_val,
        "NRVI":         nrvi_val,
        "LSWI_approx":  lswi_val,
        "MNDWI_RE":     mndwi_re_val,
        "SPEC_CONTRAST": spec_cont_val,
    }

    if band_id not in formulas:
        raise ValueError(f"Índice '{band_id}' no reconocido. Disponibles: {list(formulas)}")

    return formulas[band_id].astype(np.float32)


def compute_all_indices(arrays: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Calcula todos los índices definidos en el proyecto."""
    from analysis.config import SPECTRAL_INDICES  # import tardío para evitar circular
    return {idx["id"]: compute_index(idx["id"], arrays) for idx in SPECTRAL_INDICES}


# ── Estadísticas ─────────────────────────────────────────────────────────────

def array_stats(arr: np.ndarray, mask: Optional[np.ndarray] = None) -> Dict[str, float]:
    """
    Calcula estadísticas descriptivas de un array, opcionalmente enmascarado.

    Parameters
    ----------
    arr  : array 2D de valores
    mask : array booleano True = píxel válido

    Returns
    -------
    dict con: mean, std, min, max, p5, p25, p50, p75, p95, n_pixels
    """
    data = arr[mask] if mask is not None else arr.ravel()
    data = data[np.isfinite(data)]
    if data.size == 0:
        return {k: np.nan for k in ("mean", "std", "min", "max", "p5", "p25", "p50", "p75", "p95", "n_pixels")}
    return {
        "mean":     float(np.mean(data)),
        "std":      float(np.std(data)),
        "min":      float(np.min(data)),
        "max":      float(np.max(data)),
        "p5":       float(np.percentile(data, 5)),
        "p25":      float(np.percentile(data, 25)),
        "p50":      float(np.percentile(data, 50)),
        "p75":      float(np.percentile(data, 75)),
        "p95":      float(np.percentile(data, 95)),
        "n_pixels": int(data.size),
    }


def separation_index(vals_a: np.ndarray, vals_b: np.ndarray) -> float:
    """
    Calcula el índice de separabilidad de Jeffries-Matusita simplificado
    como el índice de Bhattacharyya entre dos distribuciones 1D.

    Valores cercanos a 2.0 indican buena separabilidad.
    """
    if vals_a.size < 5 or vals_b.size < 5:
        return np.nan
    mu1, s1 = float(np.mean(vals_a)), float(np.std(vals_a))
    mu2, s2 = float(np.mean(vals_b)), float(np.std(vals_b))
    if s1 < 1e-12 or s2 < 1e-12:
        return np.nan
    # Distancia de Bhattacharyya
    bd = 0.25 * np.log(0.5 * (s1**2 / s2**2 + s2**2 / s1**2 + 2)) + \
         0.25 * (mu1 - mu2)**2 / (s1**2 + s2**2)
    # Conversión a JM [0, 2]
    jm = 2 * (1 - np.exp(-bd))
    return float(jm)


# ── Guardado de imágenes──────────────────────────────────────────────────────

def save_index_tif(
    arr: np.ndarray,
    output_path: Path,
    dtype: str = "float32",
) -> None:
    """Guarda un array 2D como GeoTIFF de banda única."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    profile = {
        "driver": "GTiff",
        "dtype": dtype,
        "width": arr.shape[1],
        "height": arr.shape[0],
        "count": 1,
        "nodata": np.nan,
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with rasterio.open(output_path, "w", **profile) as dst:
            dst.write(arr.astype(dtype), 1)
