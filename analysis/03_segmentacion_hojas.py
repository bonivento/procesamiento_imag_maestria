"""
Script 03 – Segmentación de Hojas de Banano (v2)
=================================================
Objetivo:
    Separar píxeles de hojas de banano del fondo, donde el fondo puede
    contener vegetación (pasto, malezas) y pueden existir múltiples hojas
    de banano distintas en una misma imagen.

Estrategia mejorada (pipeline en cascada):
    1. Umbral NDVI+NDRE inclusivo  → captura toda la vegetación presente
    2. Limpieza morfológica inicial → elimina píxeles aislados de ruido
    3. K-Means (k=4) con features banana-específicas
       → EXCLUYE solo el cluster más distante del perfil espectral de banano
       → mantiene hojas secas, húmedas y sombreadas
    4. Etiquetado de instancias con filtros de forma
       → área, excentricidad, solidez: discrimina banano de pasto/maleza
    5. Limpieza morfológica final por máscara

Mejoras frente a v1:
    - K-Means EXCLUYE el peor cluster en vez de INCLUIR solo el mejor:
      recupera zonas sombreadas/húmedas que antes se descartaban (1→50% hoja)
    - Features banana-específicas: NDRE + NIR_G + CIre >> NDVI genérico
    - Área mínima 3000 px (banano) vs. 500 px (v1): elimina pasto/maleza
    - Filtros morfométricos por instancia: excentricidad + solidez
    - Salida adicional: mapa de instancias individuales de hoja

Salidas:
    outputs/mascaras/<scene_id>/mascara_hojas.tif              (uint8 0/1)
    outputs/mascaras/<scene_id>/mascara_hojas_instancias.tif   (int16, N=hoja)
    outputs/figures/03_segmentacion_<scene_id>.png
    outputs/reportes/03_estadisticas_segmentacion.csv
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import warnings
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from scipy import ndimage
from skimage import morphology, measure
from sklearn.cluster import KMeans
from tqdm import tqdm
import rasterio
from rasterio.errors import NotGeoreferencedWarning

warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)

from analysis.config import (
    DATA_DIR, FIG_DIR, MASK_DIR, REP_DIR,
    NDVI_THRESHOLD_LEAF,
    LEAF_MIN_AREA_PX, LEAF_MIN_ECCENTRICITY, LEAF_MIN_SOLIDITY,
    KMEANS_N_CLUSTERS_LEAF,
    DPI_FIG, MAX_SCENES,
)
from analysis.utils import discover_scenes, load_scene, compute_index


# ── Etapa 1: Umbral de vegetación ────────────────────────────────────────────

def compute_vegetation_mask(arrays: dict) -> np.ndarray:
    """
    Máscara inclusiva de toda la vegetación presente en la imagen.

    Criterio deliberadamente amplio para no perder hojas húmedas o sombreadas:
        NDVI > floor_adaptativo  Y  NDRE > 0

    El umbral NDVI se adapta a la imagen: máximo entre el percentil 40
    de la imagen y el mínimo configurado (NDVI_THRESHOLD_LEAF).
    Percentil 40 asegura que al menos el 60% superior de NDVI se incluye.

    Returns
    -------
    np.ndarray bool (H, W)
    """
    ndvi = compute_index("NDVI", arrays)
    ndre = compute_index("NDRE", arrays)

    # Umbral adaptativo: sube con la imagen pero nunca baja del mínimo config
    adaptive_thresh = float(np.percentile(ndvi, 40))
    ndvi_thresh = max(adaptive_thresh, NDVI_THRESHOLD_LEAF)

    return (ndvi > ndvi_thresh) & (ndre > 0)


# ── Etapa 2: Limpieza morfológica ────────────────────────────────────────────

def clean_mask_morphology(mask: np.ndarray, disk_size: int = 3) -> np.ndarray:
    """Apertura binaria + relleno de huecos para eliminar ruido puntual."""
    opened = morphology.opening(mask, morphology.disk(disk_size))
    return ndimage.binary_fill_holes(opened)


# ── Etapa 3: K-Means – exclusión del fondo ───────────────────────────────────

def kmeans_exclude_background(
    arrays: dict,
    vegetation_mask: np.ndarray,
    n_clusters: int = KMEANS_N_CLUSTERS_LEAF,
    random_state: int = 42,
) -> np.ndarray:
    """
    Usa K-Means con features banana-específicas para identificar y EXCLUIR
    el cluster más distante del perfil espectral de hoja de banano.

    Perfil espectral de hoja de banano (P4 Multispectral):
        NDRE   alto  – broadleaf >> pasto/maleza (discriminador #1)
        NIR_G  alto  – hoja gruesa/cerosa >> vegetación fina (discriminador #2)
        CIre   alto  – alta clorofila en hoja ancha (discriminador #3)
        NDVI   alto  – vegetación activa
        NIR    alto  – mesófilo grueso refleja mucho NIR

    Estrategia: excluir solo n_exclude=1 cluster (el más alejado del perfil
    banano). Esto preserva zonas húmedas, sombreadas o parcialmente cubiertas
    que antes se perdían con la selección del único cluster máximo.

    Returns
    -------
    np.ndarray bool (H, W) – máscara de banano probable
    """
    ndvi  = compute_index("NDVI",  arrays)
    ndre  = compute_index("NDRE",  arrays)
    nir_g = compute_index("NIR_G", arrays)
    cire  = compute_index("CIre",  arrays)
    nir   = arrays["NIR"]

    ys, xs = np.where(vegetation_mask)
    if len(ys) < n_clusters * 20:
        return vegetation_mask  # sin suficientes píxeles, devolver sin cambios

    # Feature matrix: orden de importancia como discriminador de banano
    features = np.column_stack([
        ndre[ys, xs],    # discriminador principal 1: broadleaf vs. pasto
        nir_g[ys, xs],   # discriminador principal 2: hoja gruesa/cerosa
        cire[ys, xs],    # clorofila broadleaf
        ndvi[ys, xs],    # vegetación activa
        nir[ys, xs],     # NIR absoluto
    ])

    # Normalización por feature
    feat_std = features.std(axis=0) + 1e-8
    features_norm = (features - features.mean(axis=0)) / feat_std

    km = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    labels = km.fit_predict(features_norm)

    # Calcular score "banana" por cluster: NDRE y NIR_G tienen mayor peso
    cluster_scores = np.zeros(n_clusters)
    for c in range(n_clusters):
        pix = labels == c
        if pix.sum() < 5:
            continue
        s_ndre  = float(np.median(ndre[ys[pix],  xs[pix]]))
        s_nir_g = float(np.median(nir_g[ys[pix], xs[pix]]))
        s_ndvi  = float(np.median(ndvi[ys[pix],  xs[pix]]))
        # Pesos: NDRE y NIR_G son los más específicos de hoja de banano
        cluster_scores[c] = 0.40 * s_ndre + 0.40 * s_nir_g + 0.20 * s_ndvi

    # Excluir solo el cluster con el score más bajo (el más "no-banano")
    # Mantener todos los demás (banano bien iluminado, húmedo, sombreado)
    worst_cluster = int(np.argmin(cluster_scores))

    banana_mask = np.zeros_like(vegetation_mask, dtype=bool)
    for c in range(n_clusters):
        if c != worst_cluster:
            banana_mask[ys[labels == c], xs[labels == c]] = True

    # Cierre morfológico: rellenar huecos internos dejados por agua/sombra
    banana_mask = ndimage.binary_fill_holes(banana_mask)
    banana_mask = morphology.closing(banana_mask, morphology.disk(7))

    return banana_mask


# ── Etapa 4: Instancias individuales con filtros de forma ────────────────────

def label_leaf_instances(
    mask: np.ndarray,
    min_area: int = LEAF_MIN_AREA_PX,
    min_eccentricity: float = LEAF_MIN_ECCENTRICITY,
    min_solidity: float = LEAF_MIN_SOLIDITY,
) -> tuple:
    """
    Etiqueta componentes conectados como instancias individuales de hoja
    y aplica filtros morfométricos para separar banano de vegetación de fondo.

    Criterios para hoja de banano (derivados de su forma desde dron):
        área          >= min_area         Las hojas de banano son grandes;
                                          pasto/maleza forma parches pequeños.
        excentricidad >= min_eccentricity Hojas elongadas ≠ manchas circulares
                                          de maleza o suelo con reflejo.
        solidez       >= min_solidity     Hojas son relativamente compactas;
                                          pasto fragmentado tiene solidez baja.

    Returns
    -------
    (leaf_mask, instance_map, props_list)
        leaf_mask    : bool array   – máscara binaria final (True=hoja)
        instance_map : int16 array  – 0=fondo, 1..N=instancia de hoja
        props_list   : list[dict]   – propiedades por hoja detectada
    """
    labeled = measure.label(mask)
    regions = measure.regionprops(labeled)

    leaf_mask    = np.zeros_like(mask, dtype=bool)
    instance_map = np.zeros_like(mask, dtype=np.int16)
    props_list   = []
    leaf_idx     = 1

    for p in regions:
        if p.area < min_area:
            continue
        if p.eccentricity < min_eccentricity:
            continue
        if p.solidity < min_solidity:
            continue

        leaf_mask[labeled == p.label]    = True
        instance_map[labeled == p.label] = leaf_idx
        props_list.append({
            "instancia":     leaf_idx,
            "area_px":       int(p.area),
            "excentricidad": float(p.eccentricity),
            "solidez":       float(p.solidity),
            "centroide_y":   float(p.centroid[0]),
            "centroide_x":   float(p.centroid[1]),
        })
        leaf_idx += 1

    return leaf_mask, instance_map, props_list


# ── Guardado de máscaras ─────────────────────────────────────────────────────

def save_mask_tif(mask: np.ndarray, output_path: Path, dtype: str = "uint8") -> None:
    """Guarda máscara como GeoTIFF de banda única (uint8 binaria o int16 instancias)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    nodata = 255 if dtype == "uint8" else -1
    profile = {
        "driver": "GTiff",
        "dtype":  dtype,
        "width":  mask.shape[1],
        "height": mask.shape[0],
        "count":  1,
        "nodata": nodata,
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with rasterio.open(output_path, "w", **profile) as dst:
            dst.write(mask.astype(dtype), 1)


# ── Visualización ────────────────────────────────────────────────────────────

def plot_segmentation(
    scene_id: str,
    arrays: dict,
    masks: dict,
    instance_map: np.ndarray,
    out_dir: Path,
) -> None:
    """
    Panel 2×3 del pipeline de segmentación:

    Fila 1:  NIR-R-G falso color  |  NDVI        |  NDRE
    Fila 2:  Umbral vegetación     |  K-Means     |  Instancias individuales
    """
    ndvi     = compute_index("NDVI", arrays)
    ndre     = compute_index("NDRE", arrays)
    n_leaves = int(instance_map.max())

    fig, axes = plt.subplots(2, 3, figsize=(21, 13))
    fig.suptitle(
        f"Escena {scene_id} – Segmentación de hojas de banano "
        f"({n_leaves} hoja(s) detectada(s))",
        fontsize=13, fontweight="bold",
    )

    # Composición NIR-R-G (falso color) para referencia visual
    rgb = np.stack([arrays["NIR"], arrays["Red"], arrays["Green"]], axis=-1)
    lo  = np.percentile(rgb, 2,  axis=(0, 1))
    hi  = np.percentile(rgb, 98, axis=(0, 1))
    rgb_s = np.clip((rgb - lo) / (hi - lo + 1e-8), 0, 1)

    # F1C1 – Falso color NIR-R-G
    axes[0, 0].imshow(rgb_s)
    axes[0, 0].set_title("NIR–Red–Green (falso color)")
    axes[0, 0].axis("off")

    # F1C2 – NDVI
    im_ndvi = axes[0, 1].imshow(ndvi, cmap="RdYlGn", vmin=-0.2, vmax=0.8)
    axes[0, 1].set_title("NDVI")
    axes[0, 1].axis("off")
    plt.colorbar(im_ndvi, ax=axes[0, 1], fraction=0.046, pad=0.04)

    # F1C3 – NDRE (discriminador principal banano vs. fondo)
    im_ndre = axes[0, 2].imshow(ndre, cmap="YlOrRd", vmin=-0.3, vmax=0.6)
    axes[0, 2].set_title("NDRE  (discriminador banano vs. fondo)")
    axes[0, 2].axis("off")
    plt.colorbar(im_ndre, ax=axes[0, 2], fraction=0.046, pad=0.04)

    # F2C1 – Umbral adaptativo vegetación
    axes[1, 0].imshow(masks["vegetation"].astype(float), cmap="Greens", vmin=0, vmax=1)
    pct_v = 100.0 * masks["vegetation"].mean()
    axes[1, 0].set_title(f"Umbral vegetación (NDVI p40 + NDRE>0)\n({pct_v:.1f}% vegetación total)")
    axes[1, 0].axis("off")

    # F2C2 – K-Means: banano después de excluir cluster de fondo
    axes[1, 1].imshow(masks["kmeans"].astype(float), cmap="Greens", vmin=0, vmax=1)
    pct_km = 100.0 * masks["kmeans"].mean()
    axes[1, 1].set_title(
        f"K-Means banano (k={KMEANS_N_CLUSTERS_LEAF}, excl. peor cluster)\n"
        f"({pct_km:.1f}% banano probable)"
    )
    axes[1, 1].axis("off")

    # F2C3 – Instancias individuales sobre imagen de referencia
    axes[1, 2].imshow(rgb_s, alpha=0.45)
    if n_leaves > 0:
        cmap_inst = matplotlib.colormaps["tab20"]
        inst_float = np.where(instance_map > 0, instance_map.astype(float), np.nan)
        axes[1, 2].imshow(inst_float, cmap=cmap_inst, alpha=0.75,
                          vmin=0.5, vmax=n_leaves + 0.5)
    pct_fin = 100.0 * masks["final"].mean()
    axes[1, 2].set_title(
        f"Instancias de hoja detectadas\n"
        f"({n_leaves} hoja(s) · {pct_fin:.1f}% del frame)"
    )
    axes[1, 2].axis("off")

    plt.tight_layout()
    out_path = out_dir / f"03_segmentacion_{scene_id}.png"
    fig.savefig(out_path, dpi=DPI_FIG, bbox_inches="tight")
    plt.close(fig)
    print(f"  Guardado: {out_path.name}")


# ── Pipeline por escena ──────────────────────────────────────────────────────

def segment_scene(scene_id: str, scene_bands: dict) -> tuple:
    """
    Pipeline completo de segmentación para una escena.

    Returns
    -------
    (arrays, masks, instance_map, stats_dict)
    """
    arrays = load_scene(scene_bands, normalize=True)

    # Etapa 1: Umbral inclusivo de vegetación (NDVI adaptativo + NDRE > 0)
    mask_veg = compute_vegetation_mask(arrays)

    # Etapa 2: Limpieza morfológica inicial (disk=3)
    mask_clean = clean_mask_morphology(mask_veg, disk_size=3)

    # Etapa 3: K-Means – excluir el cluster más alejado del perfil banano
    mask_kmeans = kmeans_exclude_background(arrays, mask_clean)

    # Etapa 4: Instancias individuales con filtros morfométricos
    mask_final, instance_map, inst_props = label_leaf_instances(mask_kmeans)

    # Etapa 5: Limpieza morfológica final de la máscara resultante
    if mask_final.any():
        mask_final = morphology.closing(mask_final, morphology.disk(3))
        mask_final = ndimage.binary_fill_holes(mask_final)

    masks = {
        "vegetation": mask_veg,
        "clean":      mask_clean,
        "kmeans":     mask_kmeans,
        "final":      mask_final,
    }

    stats = {
        "escena":       scene_id,
        "px_total":     int(mask_veg.size),
        "px_vegetacion": int(mask_veg.sum()),
        "px_kmeans":    int(mask_kmeans.sum()),
        "px_final":     int(mask_final.sum()),
        "pct_vegetacion": float(100 * mask_veg.mean()),
        "pct_kmeans":   float(100 * mask_kmeans.mean()),
        "pct_final":    float(100 * mask_final.mean()),
        "n_hojas":      int(instance_map.max()),
    }

    return arrays, masks, instance_map, stats


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    MASK_DIR.mkdir(parents=True, exist_ok=True)
    REP_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print(" Segmentación de hojas de banano v2 – múltiples hojas / fondo vegetal")
    print("=" * 65)

    scenes = discover_scenes(DATA_DIR)
    scene_ids = list(scenes.keys())
    if MAX_SCENES:
        scene_ids = scene_ids[:MAX_SCENES]

    print(f"\nEscenas a segmentar: {len(scene_ids)}\n")

    all_stats = []

    for sid in tqdm(scene_ids, desc="Segmentando"):
        arrays, masks, instance_map, stats = segment_scene(sid, scenes[sid])
        all_stats.append(stats)

        # Guardar máscara binaria (backward-compatible con módulo 04)
        scene_mask_dir = MASK_DIR / sid
        scene_mask_dir.mkdir(parents=True, exist_ok=True)
        save_mask_tif(masks["final"],
                      scene_mask_dir / "mascara_hojas.tif",
                      dtype="uint8")

        # Guardar mapa de instancias individuales (nuevo en v2)
        save_mask_tif(instance_map,
                      scene_mask_dir / "mascara_hojas_instancias.tif",
                      dtype="int16")

        # Visualización detallada para primera y última escena
        if sid in [scene_ids[0], scene_ids[-1]]:
            plot_segmentation(sid, arrays, masks, instance_map, FIG_DIR)

    df = pd.DataFrame(all_stats)
    out_csv = REP_DIR / "03_estadisticas_segmentacion.csv"
    df.to_csv(out_csv, index=False)
    print(f"\nEstadísticas guardadas: {out_csv}")

    print("\nResumen de segmentación:")
    print(df[["escena", "pct_vegetacion", "pct_kmeans",
              "pct_final", "n_hojas"]].to_string(index=False))

    print("\n[OK] Segmentación completada.")


if __name__ == "__main__":
    main()
