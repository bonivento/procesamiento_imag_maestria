"""
Script 04 – Detección de Agua en Hojas de Banano
=================================================
Objetivo:
    Identificar píxeles con presencia de agua (gotas) sobre hojas de banano
    usando los índices espectrales calculados y la máscara de hojas.

Estrategia:
    1. Cargar máscara de hojas (Script 03)
    2. Dentro de la máscara, aplicar tres métodos complementarios:
       a) Umbral adaptativo por percentil sobre cada índice
       b) K-Means (k=3) multivariado sobre features seleccionadas
       c) Análisis de bimodalidad del histograma (Dip test de Hartigan)
    3. Combinar detecciones con lógica de votación
    4. Generar mapa final de agua y calcular métricas de validación

Fundamento científico para P4 Multispectral:
    - Sin SWIR, la detección directa de agua líquida es limitada
    - Se aprovechan efectos indirectos:
        * Reducción de NIR por absorción del agua (~840nm, débil pero real)
        * Reflectancia especular del agua en VIS → alto BI
        * Reducción de NDVI/NDRE por "enmascaramiento" de la hoja
        * NDWI positivo en zonas con reflectancia Green > NIR

Salidas:
    outputs/mascaras/<scene_id>/mascara_agua.tif
    outputs/figures/04_deteccion_agua_<scene_id>.png
    outputs/reportes/04_deteccion_agua.csv
"""

import sys
import warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from scipy import ndimage
from scipy.stats import ks_2samp
from skimage import morphology
from sklearn.cluster import KMeans
from tqdm import tqdm
import rasterio
from rasterio.errors import NotGeoreferencedWarning

warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)

from analysis.config import (
    DATA_DIR, FIG_DIR, MASK_DIR, REP_DIR, IDX_DIR,
    SPECTRAL_INDICES, DPI_FIG, MAX_SCENES,
    WATER_PERCENTILE, N_CLUSTERS
)
from analysis.utils import (
    discover_scenes, load_scene, compute_index, save_index_tif,
    array_stats, separation_index
)


# ── Índices más prometedores para detección de agua con P4 ──────────────────
# Seleccionados según fundamento teórico (ver docs/metodologia.md):
WATER_CANDIDATE_INDICES = [
    "NDWI",         # (G-NIR)/(G+NIR) → agua reduce NIR, aumenta NDWI
    "NDWI_RE",      # variante con Red Edge
    "BI",           # Brightness: reflexión especular del agua
    "SPEC_CONTRAST",# Blue - NIR: agua especular alta en Blue, absorbe NIR
    "MNDWI_RE",     # MNDWI mejorado con RE
    "WI_approx",    # aproximación WI sin SWIR
]

# Features para K-Means multivariado
KMEANS_FEATURES = ["NDWI", "BI", "NDVI", "SPEC_CONTRAST", "NDWI_RE"]


def load_leaf_mask(scene_id: str) -> np.ndarray | None:
    """Carga la máscara de hojas generada por Script 03."""
    mask_path = MASK_DIR / scene_id / "mascara_hojas.tif"
    if not mask_path.exists():
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with rasterio.open(mask_path) as src:
            return src.read(1).astype(bool)


def hartigan_dip_bimodality(data: np.ndarray, n_bins: int = 100) -> float:
    """
    Aproximación del índice de bimodalidad de Hartigan usando el coeficiente
    de bimodalidad de Freeman-Dale (más robusto computacionalmente).

    BC = (skew^2 + 1) / (kurtosis + 3*(n-1)^2 / ((n-2)*(n-3)))
    BC > 0.555 sugiere distribución bimodal.

    Returns
    -------
    float – Coeficiente de bimodalidad [0, 1]
    """
    from scipy.stats import skew, kurtosis
    n = len(data)
    if n < 10:
        return np.nan
    s = skew(data)
    k = kurtosis(data, fisher=False)  # kurtosis normal = 3
    # Factor de corrección para muestras pequeñas
    correction = 3 * (n - 1)**2 / ((n - 2) * (n - 3)) if n > 3 else 3
    bc = (s**2 + 1) / (k + correction)
    return float(np.clip(bc, 0, 1))


def detect_water_threshold(
    index_arr: np.ndarray,
    leaf_mask: np.ndarray,
    percentile: float = WATER_PERCENTILE,
    index_id: str = "NDWI",
) -> np.ndarray:
    """
    Detección por umbral adaptativo:
    - Para índices de agua (NDWI, NDWI_RE, MNDWI_RE, WI_approx, SPEC_CONTRAST):
      umbral = percentil superior (valores altos = agua)
    - Para BI: umbral = percentil superior (alta reflexión = agua especular)
    - Para NDVI: umbral = percentil inferior (hojas mojadas tienen menor NDVI)

    Returns
    -------
    np.ndarray bool (H, W)
    """
    # Extraer valores solo dentro de hoja
    vals = index_arr[leaf_mask]
    if vals.size == 0:
        return np.zeros_like(leaf_mask)

    # Definir dirección del umbral
    water_high_indices = {"NDWI", "NDWI_RE", "MNDWI_RE", "WI_approx",
                          "SPEC_CONTRAST", "BI"}
    if index_id in water_high_indices:
        threshold = np.percentile(vals, percentile)
        water = (index_arr > threshold) & leaf_mask
    else:
        # NDVI bajo puede indicar agua (absorbe NIR)
        threshold = np.percentile(vals, 100 - percentile)
        water = (index_arr < threshold) & leaf_mask

    return water


def detect_water_kmeans(
    arrays: dict,
    leaf_mask: np.ndarray,
    n_clusters: int = N_CLUSTERS,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Detección por K-Means multivariado sobre features espectrales.
    Identifica el clúster con mayor NDWI mediano como "húmedo".

    Returns
    -------
    water_mask  : np.ndarray bool (H, W)
    cluster_map : np.ndarray uint8 (H, W) – etiquetas de clúster (en hoja)
    """
    ys, xs = np.where(leaf_mask)
    if len(ys) < n_clusters * 20:
        return np.zeros_like(leaf_mask), np.zeros_like(leaf_mask, dtype=np.uint8)

    # Construir feature matrix
    index_arrays = {f: compute_index(f, arrays) for f in KMEANS_FEATURES}
    features = np.column_stack([index_arrays[f][ys, xs] for f in KMEANS_FEATURES])

    # Filtrar NaN/Inf
    valid = np.all(np.isfinite(features), axis=1)
    if valid.sum() < n_clusters * 10:
        return np.zeros_like(leaf_mask), np.zeros_like(leaf_mask, dtype=np.uint8)

    # Normalizar
    feat_mean = features[valid].mean(axis=0)
    feat_std  = features[valid].std(axis=0) + 1e-8
    features_norm = (features - feat_mean) / feat_std

    km = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    labels = np.full(len(ys), -1, dtype=int)
    labels[valid] = km.fit_predict(features_norm[valid])

    # Identificar clúster de agua: mayor NDWI mediano
    ndwi = index_arrays["NDWI"]
    cluster_ndwi = []
    for c in range(n_clusters):
        pix_c = labels == c
        if pix_c.sum() == 0:
            cluster_ndwi.append(-np.inf)
        else:
            cluster_ndwi.append(np.median(ndwi[ys[pix_c], xs[pix_c]]))
    water_cluster = int(np.argmax(cluster_ndwi))

    # Generar máscara
    water_mask = np.zeros_like(leaf_mask, dtype=bool)
    cluster_map = np.zeros(leaf_mask.shape, dtype=np.uint8)

    water_mask[ys[labels == water_cluster], xs[labels == water_cluster]] = True
    for c in range(n_clusters):
        cluster_map[ys[labels == c], xs[labels == c]] = c + 1

    # Limpiar máscara de agua
    water_mask = morphology.binary_opening(water_mask, morphology.disk(2))

    return water_mask, cluster_map


def combine_detections(
    detections: dict,
    leaf_mask: np.ndarray,
    min_votes: int = 2,
) -> np.ndarray:
    """
    Combina múltiples máscaras de detección con votación por mayoría.

    Parameters
    ----------
    detections : dict { method_name: bool_mask }
    min_votes  : mínimo de métodos que deben concordar

    Returns
    -------
    np.ndarray bool (H, W)
    """
    vote_stack = np.stack(list(detections.values()), axis=0).astype(int)
    vote_sum = vote_stack.sum(axis=0)
    combined = (vote_sum >= min_votes) & leaf_mask
    # Limpieza morfológica final
    combined = morphology.binary_opening(combined, morphology.disk(2))
    combined = ndimage.binary_fill_holes(combined)
    return combined


def compute_validation_metrics(
    water_mask: np.ndarray,
    leaf_mask: np.ndarray,
    arrays: dict,
) -> dict:
    """
    Calcula métricas de validación sin necesidad de ground truth:

    1. Separabilidad espectral JM (Jeffries-Matusita) por banda y por índice
       entre píxeles clasificados como agua vs. hoja seca
    2. Contraste local: relación señal/fondo dentro de la hoja
    3. Prueba KS (Kolmogorov-Smirnov): diferencia estadística entre distribuciones
    4. Coeficiente de bimodalidad de Freeman-Dale por índice
    5. Fracción de píxeles de agua sobre hoja total
    6. Contraste espacial: ratio de medias (agua vs. no-agua dentro de hoja)

    Returns
    -------
    dict de métricas
    """
    dry_mask  = leaf_mask & ~water_mask
    wet_mask  = leaf_mask & water_mask

    metrics = {
        "n_pixeles_hoja":  int(leaf_mask.sum()),
        "n_pixeles_agua":  int(wet_mask.sum()),
        "n_pixeles_seco":  int(dry_mask.sum()),
        "pct_agua_en_hoja": float(100 * wet_mask.sum() / (leaf_mask.sum() + 1e-8)),
    }

    if wet_mask.sum() < 10 or dry_mask.sum() < 10:
        metrics["nota"] = "Insuficientes píxeles para métricas"
        return metrics

    # ── Separabilidad JM por banda ────────────────────────────────────────
    from analysis.utils import separation_index
    for band in ["Blue", "Green", "Red", "RedEdge", "NIR"]:
        arr = arrays[band]
        jm = separation_index(arr[wet_mask], arr[dry_mask])
        metrics[f"JM_{band}"] = jm

    # ── Separabilidad JM por índice ───────────────────────────────────────
    for idx_id in WATER_CANDIDATE_INDICES:
        arr = compute_index(idx_id, arrays)
        jm = separation_index(arr[wet_mask], arr[dry_mask])
        metrics[f"JM_{idx_id}"] = jm

        # KS test
        ks_stat, ks_pval = ks_2samp(arr[wet_mask].ravel(), arr[dry_mask].ravel())
        metrics[f"KS_stat_{idx_id}"] = float(ks_stat)
        metrics[f"KS_pval_{idx_id}"] = float(ks_pval)

        # Contraste: ratio de medias
        mean_wet  = float(np.mean(arr[wet_mask]))
        mean_dry  = float(np.mean(arr[dry_mask]))
        metrics[f"ratio_medias_{idx_id}"] = (
            float(mean_wet / (mean_dry + 1e-8)) if abs(mean_dry) > 1e-8 else np.nan
        )

        # Bimodalidad dentro de hoja
        vals_in_leaf = arr[leaf_mask]
        metrics[f"bimodalidad_{idx_id}"] = hartigan_dip_bimodality(vals_in_leaf)

    return metrics


def plot_water_detection(
    scene_id: str,
    arrays: dict,
    leaf_mask: np.ndarray,
    water_mask: np.ndarray,
    cluster_map: np.ndarray,
    metrics: dict,
    out_dir: Path,
) -> None:
    """Genera figura diagnóstica de la detección de agua."""
    fig, axes = plt.subplots(2, 4, figsize=(24, 12))
    fig.suptitle(
        f"Escena {scene_id} – Detección de agua en hojas de banano\n"
        f"(DJI P4 Multispectral | Bandas: 450–840 nm)",
        fontsize=13, fontweight="bold"
    )

    # 1. Falso color NIR-R-G
    ax = axes[0, 0]
    rgb = np.stack([arrays["NIR"], arrays["Red"], arrays["Green"]], axis=-1)
    lo = np.percentile(rgb, 2, axis=(0, 1))
    hi = np.percentile(rgb, 98, axis=(0, 1))
    rgb = np.clip((rgb - lo) / (hi - lo + 1e-8), 0, 1)
    ax.imshow(rgb)
    ax.set_title("NIR–Red–Green (falso color)", fontweight="bold")
    ax.axis("off")

    # 2. NDWI
    ax = axes[0, 1]
    ndwi = compute_index("NDWI", arrays)
    ndwi_disp = np.where(leaf_mask, ndwi, np.nan)
    im = ax.imshow(ndwi_disp, cmap="RdBu", vmin=-0.3, vmax=0.3)
    ax.set_title("NDWI (G-NIR)/(G+NIR)", fontweight="bold")
    ax.axis("off")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # 3. Brightness Index
    ax = axes[0, 2]
    bi = compute_index("BI", arrays)
    bi_disp = np.where(leaf_mask, bi, np.nan)
    im2 = ax.imshow(bi_disp, cmap="inferno")
    ax.set_title("Brightness Index (reflexión especular)", fontweight="bold")
    ax.axis("off")
    plt.colorbar(im2, ax=ax, fraction=0.046, pad=0.04)

    # 4. K-Means cluster map
    ax = axes[0, 3]
    cmap_km = plt.cm.get_cmap("tab10", N_CLUSTERS + 1)
    km_disp = np.where(leaf_mask, cluster_map, 0).astype(float)
    km_disp[~leaf_mask] = np.nan
    ax.imshow(km_disp, cmap=cmap_km, vmin=0.5, vmax=N_CLUSTERS + 0.5)
    ax.set_title(f"K-Means (k={N_CLUSTERS}) dentro de hoja", fontweight="bold")
    ax.axis("off")

    # 5. Máscara de agua final (overlay)
    ax = axes[1, 0]
    ax.imshow(rgb)
    water_rgba = np.zeros((*water_mask.shape, 4))
    water_rgba[water_mask] = [0, 0.5, 1, 0.7]  # azul semitransparente
    ax.imshow(water_rgba)
    ax.set_title(
        f"Detección agua (azul)\n{metrics.get('pct_agua_en_hoja', 0):.1f}% de hoja",
        fontweight="bold"
    )
    ax.axis("off")

    # 6. NDVI con overlay de agua
    ax = axes[1, 1]
    ndvi = compute_index("NDVI", arrays)
    ndvi_disp = np.where(leaf_mask, ndvi, np.nan)
    im3 = ax.imshow(ndvi_disp, cmap="RdYlGn", vmin=0, vmax=0.8)
    ax.imshow(water_rgba)
    ax.set_title("NDVI con detección de agua", fontweight="bold")
    ax.axis("off")
    plt.colorbar(im3, ax=ax, fraction=0.046, pad=0.04)

    # 7. SPEC_CONTRAST
    ax = axes[1, 2]
    sc = compute_index("SPEC_CONTRAST", arrays)
    sc_disp = np.where(leaf_mask, sc, np.nan)
    im4 = ax.imshow(sc_disp, cmap="coolwarm")
    ax.set_title("Blue – NIR (contraste especular)", fontweight="bold")
    ax.axis("off")
    plt.colorbar(im4, ax=ax, fraction=0.046, pad=0.04)

    # 8. Métricas de separabilidad
    ax = axes[1, 3]
    ax.axis("off")
    jm_labels = [k for k in metrics if k.startswith("JM_")]
    jm_vals   = [metrics[k] for k in jm_labels]
    # Filtrar NaN
    pairs = [(l.replace("JM_", ""), v) for l, v in zip(jm_labels, jm_vals) if np.isfinite(v)]
    pairs.sort(key=lambda x: x[1], reverse=True)
    text = "Separabilidad JM\n(0=nula, 2=perfecta)\n\n"
    for label, val in pairs[:10]:
        bar = "█" * int(val * 10)
        text += f"{label:15s}: {val:.3f} {bar}\n"
    text += f"\n% agua en hoja: {metrics.get('pct_agua_en_hoja', 0):.1f}%"
    ax.text(0.05, 0.95, text, transform=ax.transAxes, va="top",
            fontsize=8, family="monospace",
            bbox=dict(boxstyle="round", fc="lightyellow", alpha=0.8))

    plt.tight_layout()
    out_path = out_dir / f"04_deteccion_agua_{scene_id}.png"
    fig.savefig(out_path, dpi=DPI_FIG, bbox_inches="tight")
    plt.close(fig)
    print(f"  Guardado: {out_path.name}")


def process_scene(scene_id: str, scene_bands: dict) -> dict:
    """Pipeline completo de detección de agua para una escena."""
    arrays    = load_scene(scene_bands, normalize=True)
    leaf_mask = load_leaf_mask(scene_id)

    if leaf_mask is None:
        print(f"  [!] Máscara de hojas no encontrada para escena {scene_id}. Ejecute Script 03.")
        return {"escena": scene_id, "error": "sin_mascara"}

    if leaf_mask.sum() < 100:
        print(f"  [!] Escena {scene_id}: muy pocos píxeles de hoja ({leaf_mask.sum()})")
        return {"escena": scene_id, "error": "pocos_pixeles"}

    # ── Método 1: Umbral por índice ──────────────────────────────────────
    threshold_detections = {}
    for idx_id in WATER_CANDIDATE_INDICES:
        arr = compute_index(idx_id, arrays)
        water_thr = detect_water_threshold(arr, leaf_mask, WATER_PERCENTILE, idx_id)
        threshold_detections[f"thr_{idx_id}"] = water_thr

    # ── Método 2: K-Means multivariado ──────────────────────────────────
    water_km, cluster_map = detect_water_kmeans(arrays, leaf_mask, N_CLUSTERS)
    threshold_detections["kmeans"] = water_km

    # ── Combinación por votación ─────────────────────────────────────────
    # Votación: al menos 3 métodos de los 7 deben coincidir
    water_final = combine_detections(threshold_detections, leaf_mask, min_votes=3)

    # ── Guardar máscara de agua ──────────────────────────────────────────
    scene_mask_dir = MASK_DIR / scene_id
    scene_mask_dir.mkdir(parents=True, exist_ok=True)
    save_index_tif(water_final.astype(np.float32), scene_mask_dir / "mascara_agua.tif")

    # ── Validación ───────────────────────────────────────────────────────
    metrics = compute_validation_metrics(water_final, leaf_mask, arrays)
    metrics["escena"] = scene_id
    metrics["metodo"] = "votacion_3/7"

    return arrays, water_final, cluster_map, metrics


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    MASK_DIR.mkdir(parents=True, exist_ok=True)
    REP_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print(" Detección de agua en hojas de banano")
    print("=" * 60)

    scenes = discover_scenes(DATA_DIR)
    scene_ids = list(scenes.keys())
    if MAX_SCENES:
        scene_ids = scene_ids[:MAX_SCENES]

    print(f"\nEscenas a procesar: {len(scene_ids)}\n")

    all_metrics = []

    for sid in tqdm(scene_ids, desc="Detectando agua"):
        result = process_scene(sid, scenes[sid])
        if isinstance(result, dict):  # error
            all_metrics.append(result)
            continue

        arrays, water_mask, cluster_map, metrics = result
        all_metrics.append(metrics)

        # Figura diagnóstica para primera y última escena
        if sid in [scene_ids[0], scene_ids[-1]]:
            leaf_mask = load_leaf_mask(sid)
            plot_water_detection(
                sid, arrays, leaf_mask, water_mask, cluster_map, metrics, FIG_DIR
            )

    # Guardar métricas
    df = pd.DataFrame(all_metrics)
    out_csv = REP_DIR / "04_deteccion_agua.csv"
    df.to_csv(out_csv, index=False)
    print(f"\nMétricas guardadas: {out_csv}")

    # Mostrar resumen de separabilidad JM
    jm_cols = [c for c in df.columns if c.startswith("JM_")]
    if jm_cols:
        print("\nSeparabilidad JM promedio por variable (agua vs. seco dentro de hoja):")
        jm_summary = df[jm_cols].mean().sort_values(ascending=False).round(4)
        print(jm_summary.to_string())
        print("\nJM > 1.0: buena separabilidad | JM > 1.8: excelente separabilidad")

    print("\n[OK] Detección de agua completada.")


if __name__ == "__main__":
    main()
