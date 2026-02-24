"""
Script 02 – Cálculo y Visualización de Índices Espectrales
===========================================================
Objetivo:
    - Calcular los 14 índices espectrales definidos en 00_config.py
    - Generar mapas visuales de cada índice para cada escena
    - Guardar los arrays de índices como GeoTIFF
    - Producir un panel comparativo de todos los índices

Salidas:
    outputs/indices/<scene_id>/<INDICE>.tif
    outputs/figures/02_indices_<scene_id>.png
    outputs/reportes/02_estadisticas_indices.csv
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from tqdm import tqdm

from analysis.config import (
    DATA_DIR, FIG_DIR, IDX_DIR, REP_DIR,
    SPECTRAL_INDICES, DPI_FIG, MAX_SCENES
)
from analysis.utils import discover_scenes, load_scene, compute_index, save_index_tif, array_stats


CMAP_MAP = {
    # Índices que crecen con vegetación: verde = alto
    "NDVI": "RdYlGn",
    "NDRE": "RdYlGn",
    "GNDVI": "RdYlGn",
    "CIre": "RdYlGn",
    "SLAVI": "RdYlGn",
    "NRVI": "RdYlGn",
    "NIR_G": "RdYlGn",
    # Índices de agua: azul = alto
    "NDWI": "RdBu",
    "NDWI_RE": "RdBu",
    "WI_approx": "RdBu",
    "LSWI_approx": "RdBu",
    "MNDWI_RE": "RdBu",
    # Contraste especular
    "BI": "inferno",
    "SPEC_CONTRAST": "coolwarm",
}


def percentile_vrange(arr: np.ndarray, p: float = 2) -> tuple:
    """Rango de visualización sin outliers."""
    valid = arr[np.isfinite(arr)]
    if valid.size == 0:
        return -1, 1
    return float(np.percentile(valid, p)), float(np.percentile(valid, 100 - p))


def plot_indices_panel(scene_id: str, index_arrays: dict, out_dir: Path) -> None:
    """Genera panel 4×4 con todos los índices."""
    n = len(SPECTRAL_INDICES)
    ncols = 4
    nrows = (n + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 5, nrows * 4.5))
    axes_flat = axes.ravel() if hasattr(axes, "ravel") else [axes]
    fig.suptitle(
        f"Escena {scene_id} – Índices espectrales (P4 Multispectral)",
        fontsize=14, fontweight="bold"
    )

    for i, idx_def in enumerate(SPECTRAL_INDICES):
        ax = axes_flat[i]
        idx_id = idx_def["id"]
        arr = index_arrays.get(idx_id)

        if arr is None:
            ax.set_visible(False)
            continue

        cmap = CMAP_MAP.get(idx_id, "viridis")
        vmin, vmax = percentile_vrange(arr)
        im = ax.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
        ax.set_title(f"{idx_id}\n{idx_def['name']}", fontsize=8, fontweight="bold")
        ax.axis("off")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # Ocultar ejes vacíos
    for j in range(i + 1, len(axes_flat)):
        axes_flat[j].set_visible(False)

    plt.tight_layout()
    out_path = out_dir / f"02_indices_{scene_id}.png"
    fig.savefig(out_path, dpi=DPI_FIG, bbox_inches="tight")
    plt.close(fig)
    print(f"  Guardado: {out_path.name}")


def process_scene(scene_id: str, scene_bands: dict) -> dict:
    """
    Procesa una escena completa:
        1. Carga bandas normalizadas
        2. Calcula todos los índices
        3. Guarda TIFs de índices
        4. Retorna estadísticas

    Returns
    -------
    dict { index_id: stats_dict }
    """
    arrays = load_scene(scene_bands, normalize=True)
    scene_idx_dir = IDX_DIR / scene_id
    scene_idx_dir.mkdir(parents=True, exist_ok=True)

    index_arrays = {}
    stats_records = []

    for idx_def in SPECTRAL_INDICES:
        idx_id = idx_def["id"]
        arr = compute_index(idx_id, arrays)
        index_arrays[idx_id] = arr

        # Guardar TIF
        tif_path = scene_idx_dir / f"{idx_id}.tif"
        save_index_tif(arr, tif_path)

        # Estadísticas
        st = array_stats(arr)
        st["escena"] = scene_id
        st["indice"] = idx_id
        st["nombre"] = idx_def["name"]
        stats_records.append(st)

    return index_arrays, stats_records


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    IDX_DIR.mkdir(parents=True, exist_ok=True)
    REP_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print(" Cálculo de índices espectrales")
    print("=" * 60)

    scenes = discover_scenes(DATA_DIR)
    scene_ids = list(scenes.keys())
    if MAX_SCENES:
        scene_ids = scene_ids[:MAX_SCENES]

    print(f"\nEscenas a procesar: {len(scene_ids)}")
    print(f"Índices a calcular: {len(SPECTRAL_INDICES)}\n")

    all_stats = []

    for sid in tqdm(scene_ids, desc="Procesando escenas"):
        index_arrays, stats_records = process_scene(sid, scenes[sid])
        all_stats.extend(stats_records)

        # Figura comparativa para la primera escena (representativa)
        if sid == scene_ids[0]:
            plot_indices_panel(sid, index_arrays, FIG_DIR)

    # Guardar estadísticas
    df = pd.DataFrame(all_stats)
    # Reordenar columnas
    cols = ["escena", "indice", "nombre", "mean", "std", "min", "max",
            "p5", "p25", "p50", "p75", "p95", "n_pixels"]
    df = df[[c for c in cols if c in df.columns]]
    out_csv = REP_DIR / "02_estadisticas_indices.csv"
    df.to_csv(out_csv, index=False)
    print(f"\nEstadísticas guardadas: {out_csv}")

    # Resumen promedio por índice
    summary = df.groupby("indice")[["mean", "std", "p50"]].mean().round(4)
    print("\nEstadísticas promedio por índice (todas las escenas):")
    print(summary.to_string())

    print("\n[OK] Cálculo de índices completado.")


if __name__ == "__main__":
    main()
