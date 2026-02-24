"""
Script 01 - Exploración y Análisis Exploratorio de Datos (EDA)
==============================================================
Objetivo:
    - Listar todas las escenas disponibles
    - Visualizar las 5 bandas de una escena representativa
    - Analizar histogramas de reflectancia por banda
    - Documentar las estadísticas básicas del dataset

Salidas:
    outputs/figures/01_bandas_escena_<id>.png
    outputs/figures/01_histogramas_escena_<id>.png
    outputs/reportes/01_estadisticas_dataset.csv
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from tqdm import tqdm

from analysis.config import (
    DATA_DIR, FIG_DIR, REP_DIR, BAND_NAMES, BAND_COLORS,
    DPI_FIG, MAX_SCENES
)
from analysis.utils import discover_scenes, load_scene


def plot_false_color_composites(scene_id: str, arrays: dict, out_dir: Path) -> None:
    """
    Genera composiciones de falso color para visualización exploratoria:
        - RGB natural (Red, Green, Blue)
        - Color infrarrojo (NIR, Red, Green)
        - Falso color RE (NIR, RedEdge, Red)
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle(f"Escena {scene_id} – Composiciones de falso color", fontsize=14, fontweight="bold")

    composites = [
        ("RGB Natural",          ["Red",    "Green",   "Blue"]),
        ("Infrarrojo color",     ["NIR",    "Red",     "Green"]),
        ("Falso color RE",       ["NIR",    "RedEdge", "Red"]),
    ]

    for ax, (title, bands) in zip(axes, composites):
        rgb = np.stack([arrays[b] for b in bands], axis=-1)
        # Stretch lineal al 2-98 percentil
        lo = np.percentile(rgb, 2, axis=(0, 1))
        hi = np.percentile(rgb, 98, axis=(0, 1))
        rgb = np.clip((rgb - lo) / (hi - lo + 1e-8), 0, 1)
        ax.imshow(rgb)
        ax.set_title(title)
        ax.axis("off")
        ax.text(0.01, 0.99, f"B1={bands[0]}\nB2={bands[1]}\nB3={bands[2]}",
                transform=ax.transAxes, va="top", fontsize=7,
                bbox=dict(boxstyle="round", fc="white", alpha=0.7))

    plt.tight_layout()
    out_path = out_dir / f"01_composites_escena_{scene_id}.png"
    fig.savefig(out_path, dpi=DPI_FIG, bbox_inches="tight")
    plt.close(fig)
    print(f"  Guardado: {out_path.name}")


def plot_band_panels(scene_id: str, arrays: dict, out_dir: Path) -> None:
    """Paneles individuales de las 5 bandas con escala de grises y colorbar."""
    fig, axes = plt.subplots(1, 5, figsize=(22, 5))
    fig.suptitle(f"Escena {scene_id} – Bandas espectrales individuales", fontsize=13, fontweight="bold")

    wavelengths = [450, 560, 650, 730, 840]

    for ax, band, wl in zip(axes, BAND_NAMES, wavelengths):
        im = ax.imshow(arrays[band], cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"{band}\n{wl} nm", fontsize=11)
        ax.axis("off")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Reflectancia rel.")

    plt.tight_layout()
    out_path = out_dir / f"01_bandas_escena_{scene_id}.png"
    fig.savefig(out_path, dpi=DPI_FIG, bbox_inches="tight")
    plt.close(fig)
    print(f"  Guardado: {out_path.name}")


def plot_histograms(scene_id: str, arrays: dict, out_dir: Path) -> None:
    """Histogramas de cada banda superpuestos y separados."""
    fig = plt.figure(figsize=(16, 9))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.35)

    # Panel izquierdo: todas juntas
    ax_all = fig.add_subplot(gs[:, 0])
    for band in BAND_NAMES:
        vals = arrays[band].ravel()
        vals = vals[vals > 0]
        ax_all.hist(vals, bins=100, density=True, alpha=0.5,
                    color=BAND_COLORS[band], label=band, histtype="stepfilled")
    ax_all.set_title("Todas las bandas\n(superpuestas)", fontsize=11)
    ax_all.set_xlabel("Reflectancia relativa")
    ax_all.set_ylabel("Densidad")
    ax_all.legend(fontsize=8)

    # Paneles individuales
    positions = [(0, 1), (0, 2), (1, 1), (1, 2)]
    for i, (band, pos) in enumerate(zip(BAND_NAMES[1:], positions)):
        ax = fig.add_subplot(gs[pos])
        vals = arrays[band].ravel()
        vals = vals[vals > 0]
        ax.hist(vals, bins=100, density=True, color=BAND_COLORS[band],
                histtype="stepfilled", alpha=0.8, edgecolor="k", linewidth=0.3)
        ax.axvline(np.median(vals), color="red", ls="--", lw=1.5, label=f"Mediana={np.median(vals):.3f}")
        ax.set_title(band, fontsize=10)
        ax.set_xlabel("Reflectancia rel.")
        ax.legend(fontsize=8)

    # Blue en primera posición del panel 1
    ax0 = fig.add_subplot(gs[0, 1])
    ax0.clear()
    for ax, band in zip([fig.axes[-4], fig.axes[-3], fig.axes[-2], fig.axes[-1]], BAND_NAMES[1:]):
        pass  # ya están en fig

    fig.suptitle(f"Escena {scene_id} – Histogramas de reflectancia por banda", fontsize=13, fontweight="bold")

    out_path = out_dir / f"01_histogramas_escena_{scene_id}.png"
    fig.savefig(out_path, dpi=DPI_FIG, bbox_inches="tight")
    plt.close(fig)
    print(f"  Guardado: {out_path.name}")


def collect_statistics(scenes: dict, max_scenes: int | None) -> pd.DataFrame:
    """Recopila estadísticas básicas de todas las escenas."""
    records = []
    scene_ids = list(scenes.keys())
    if max_scenes:
        scene_ids = scene_ids[:max_scenes]

    for sid in tqdm(scene_ids, desc="Estadísticas EDA"):
        arrays = load_scene(scenes[sid], normalize=True)
        for band in BAND_NAMES:
            arr = arrays[band].ravel()
            arr = arr[arr > 0]
            records.append({
                "escena": sid,
                "banda": band,
                "mean": float(np.mean(arr)),
                "std": float(np.std(arr)),
                "median": float(np.median(arr)),
                "p5": float(np.percentile(arr, 5)),
                "p95": float(np.percentile(arr, 95)),
                "n_pixeles": int(arr.size),
            })
    return pd.DataFrame(records)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    REP_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print(" EDA – Exploración de imágenes multiespectrales P4")
    print("=" * 60)

    scenes = discover_scenes(DATA_DIR)
    print(f"\nEscenas completas encontradas: {len(scenes)}")
    print(f"IDs: {list(scenes.keys())}\n")

    # --- Visualizar primera escena como ejemplo ---
    first_id = list(scenes.keys())[0]
    print(f"Procesando escena representativa: {first_id}")
    arrays = load_scene(scenes[first_id], normalize=True)
    plot_band_panels(first_id, arrays, FIG_DIR)
    plot_false_color_composites(first_id, arrays, FIG_DIR)

    # Histogramas solo para la primera escena
    fig, axes = plt.subplots(1, 5, figsize=(22, 4))
    fig.suptitle(f"Escena {first_id} – Histogramas por banda", fontsize=13, fontweight="bold")
    wavelengths = [450, 560, 650, 730, 840]
    for ax, band, wl in zip(axes, BAND_NAMES, wavelengths):
        vals = arrays[band].ravel()
        vals = vals[np.isfinite(vals) & (vals > 0)]
        ax.hist(vals, bins=100, density=True, color=BAND_COLORS[band],
                histtype="stepfilled", alpha=0.8, edgecolor="k", linewidth=0.3)
        ax.axvline(np.median(vals), color="darkred", ls="--", lw=1.5,
                   label=f"Med={np.median(vals):.3f}")
        ax.set_title(f"{band}\n{wl} nm")
        ax.set_xlabel("Reflectancia rel.")
        ax.legend(fontsize=8)
        ax.set_ylabel("Densidad" if band == "Blue" else "")
    plt.tight_layout()
    hist_path = FIG_DIR / f"01_histogramas_escena_{first_id}.png"
    fig.savefig(hist_path, dpi=DPI_FIG, bbox_inches="tight")
    plt.close(fig)
    print(f"  Guardado: {hist_path.name}")

    # --- Estadísticas globales del dataset ---
    print("\nRecopilando estadísticas del dataset completo...")
    df_stats = collect_statistics(scenes, MAX_SCENES)
    out_csv = REP_DIR / "01_estadisticas_dataset.csv"
    df_stats.to_csv(out_csv, index=False)
    print(f"\nEstadísticas guardadas: {out_csv}")

    # Resumen por banda (media de todas las escenas)
    summary = df_stats.groupby("banda")[["mean", "std", "median"]].mean().round(4)
    print("\nResumen promedio por banda (todas las escenas):")
    print(summary.to_string())

    print("\n[OK] Exploración completada.")


if __name__ == "__main__":
    main()
