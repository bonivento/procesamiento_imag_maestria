"""
08_figuras_tesis.py
===================
Genera las figuras científicas para la tesis de maestría.

Figuras producidas (guardadas en "Tesis maestria/"):
    fig_tesis_01_compuesto_segmentacion.png  -- Escena 034: composición + máscara
    fig_tesis_02_indices_agua.png             -- Top-5 índices espectrales (mapas)
    fig_tesis_03_separabilidad_jm.png         -- Ranking JM de los 14 índices
    fig_tesis_04_calibracion_loocv.png        -- LOO-CV real vs predicho
    fig_tesis_05_predicciones.png             -- Estimaciones escenas no controladas

Escena de referencia visual: 034  (50 cc agua aplicada, escena controlada)
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.colorbar import ColorbarBase
import rasterio
from scipy.ndimage import label as nd_label

warnings.filterwarnings("ignore")

# ── Rutas ──────────────────────────────────────────────────────────────────
ROOT      = Path(r"C:\maestria\ImaDrones")
DATA_DIR  = ROOT / "DCIM" / "100MEDIA"
IDX_DIR   = ROOT / "outputs" / "indices"
MASK_DIR  = ROOT / "outputs" / "mascaras"
REP_DIR   = ROOT / "outputs" / "reportes"
TESIS_DIR = ROOT / "Tesis maestria"

ESCENA    = "034"   # escena de referencia visual

# Configuración matplotlib estilo publicación
plt.rcParams.update({
    "figure.dpi":        150,
    "font.size":         9,
    "axes.titlesize":    10,
    "axes.labelsize":    9,
    "xtick.labelsize":   8,
    "ytick.labelsize":   8,
    "legend.fontsize":   8,
    "font.family":       "DejaVu Sans",
    "axes.spines.top":   False,
    "axes.spines.right": False,
})

BLUE_PALETTE = ["#1a4e7a", "#2878b5", "#5ba3d0", "#97c8e8", "#cce5f5"]


# ══════════════════════════════════════════════════════════════════════════════
# Utilidades de carga
# ══════════════════════════════════════════════════════════════════════════════

def load_band(escena: str, banda: int) -> np.ndarray:
    """Carga una banda TIF y la normaliza al rango [0,1] por percentiles [1,99]."""
    path = DATA_DIR / f"DJI_{escena}{banda}.TIF"
    with rasterio.open(path) as src:
        arr = src.read(1).astype(np.float32)
    p1, p99 = np.percentile(arr, [1, 99])
    arr = np.clip((arr - p1) / (p99 - p1 + 1e-9), 0.0, 1.0)
    return arr


def load_all_bands(escena: str) -> dict:
    """Carga las 5 bandas del P4M para una escena.
    Retorna dict: {Blue, Green, Red, RedEdge, NIR}."""
    names = ["Blue", "Green", "Red", "RedEdge", "NIR"]
    return {name: load_band(escena, i + 1) for i, name in enumerate(names)}


def load_index(escena: str, idx_name: str) -> np.ndarray:
    """Carga un TIF de índice ya calculado."""
    path = IDX_DIR / escena / f"{idx_name}.tif"
    with rasterio.open(path) as src:
        arr = src.read(1).astype(np.float32)
    return arr


def load_mask(escena: str) -> tuple:
    """Carga máscara binaria e instancias. Retorna (mask_bool, instances_int)."""
    with rasterio.open(MASK_DIR / escena / "mascara_hojas.tif") as src:
        mask = src.read(1).astype(bool)
    with rasterio.open(MASK_DIR / escena / "mascara_hojas_instancias.tif") as src:
        inst = src.read(1).astype(np.int16)
    return mask, inst


def normalize_index(arr: np.ndarray, pct_low=1, pct_high=99) -> np.ndarray:
    """Normaliza un array al rango [0,1] por percentiles sobre píxeles finitos."""
    valid = arr[np.isfinite(arr)]
    if len(valid) == 0:
        return np.zeros_like(arr)
    p_low, p_high = np.percentile(valid, [pct_low, pct_high])
    return np.clip((arr - p_low) / (p_high - p_low + 1e-9), 0.0, 1.0)


def apply_mask_alpha(ax, mask: np.ndarray, color: str = "#222222", alpha: float = 0.55):
    """Superpone una capa semitransparente fuera de la máscara para resaltar ROI."""
    overlay = np.zeros((*mask.shape, 4), dtype=np.float32)
    overlay[~mask, :] = (*matplotlib.colors.to_rgb(color), alpha)
    ax.imshow(overlay)


# ══════════════════════════════════════════════════════════════════════════════
# Figura 1 – Composición y segmentación de la escena 034
# ══════════════════════════════════════════════════════════════════════════════

def fig1_composicion_segmentacion():
    print("[Fig 1] Cargando bandas e índices de escena", ESCENA)
    bands = load_all_bands(ESCENA)
    mask, inst = load_mask(ESCENA)

    ndwi  = load_index(ESCENA, "NDWI")
    nirg  = load_index(ESCENA, "NIR_G")
    ndvi  = load_index(ESCENA, "NDVI")

    # Composite NIR-R-G (falso color para vegetación)
    nir_r_g = np.stack([
        bands["NIR"],
        bands["Red"],
        bands["Green"],
    ], axis=2)

    # Composite RGB visible
    rgb = np.stack([bands["Red"], bands["Green"], bands["Blue"]], axis=2)

    # Máscara de instancias coloreada
    n_inst = int(inst.max())
    cmap_inst = ListedColormap(
        ["#ffffff"] + [plt.cm.tab20(i % 20) for i in range(n_inst + 1)]
    )

    fig, axes = plt.subplots(2, 3, figsize=(13, 8.5))
    fig.suptitle(
        f"Escena {ESCENA} (50 cm³ agua aplicada) — Composición y segmentación de hojas",
        fontsize=11, fontweight="bold", y=1.01
    )

    # (0,0) Falso color NIR-R-G
    axes[0, 0].imshow(nir_r_g)
    axes[0, 0].set_title("Composición falso color\n(NIR-R-G)", fontweight="bold")
    axes[0, 0].axis("off")

    # (0,1) NDVI
    ndvi_disp = normalize_index(ndvi)
    im01 = axes[0, 1].imshow(ndvi_disp, cmap="RdYlGn")
    plt.colorbar(im01, ax=axes[0, 1], fraction=0.046, pad=0.04, label="NDVI (norm.)")
    axes[0, 1].set_title("NDVI", fontweight="bold")
    axes[0, 1].axis("off")

    # (0,2) NDWI
    ndwi_disp = normalize_index(ndwi)
    im02 = axes[0, 2].imshow(ndwi_disp, cmap="RdBu")
    plt.colorbar(im02, ax=axes[0, 2], fraction=0.046, pad=0.04, label="NDWI (norm.)")
    axes[0, 2].set_title("NDWI", fontweight="bold")
    axes[0, 2].axis("off")

    # (1,0) NIR-R-G + contorno de máscara
    axes[1, 0].imshow(nir_r_g)
    apply_mask_alpha(axes[1, 0], mask, color="#000000", alpha=0.50)
    axes[1, 0].set_title("Máscara foliar\nsobre falso color", fontweight="bold")
    axes[1, 0].axis("off")

    # (1,1) NIR_G sobre la escena
    nirg_disp = normalize_index(nirg)
    im11 = axes[1, 1].imshow(nirg_disp, cmap="YlOrRd_r")
    apply_mask_alpha(axes[1, 1], mask, color="#000000", alpha=0.55)
    plt.colorbar(im11, ax=axes[1, 1], fraction=0.046, pad=0.04, label="NIR/G (norm.)")
    axes[1, 1].set_title("Índice NIR/G\n(mejor JM=1.24)", fontweight="bold")
    axes[1, 1].axis("off")

    # (1,2) Instancias de hoja
    inst_disp = inst.copy().astype(float)
    inst_disp[inst == 0] = np.nan
    im12 = axes[1, 2].imshow(nir_r_g)
    im12b = axes[1, 2].imshow(
        inst_disp, cmap="tab20", alpha=0.75,
        vmin=0.5, vmax=max(n_inst, 1) + 0.5
    )
    axes[1, 2].set_title(f"Instancias de hoja\ndetectadas (N={n_inst})", fontweight="bold")
    axes[1, 2].axis("off")

    plt.tight_layout()
    out = TESIS_DIR / "fig_tesis_01_compuesto_segmentacion.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Guardado: {out.name}")


# ══════════════════════════════════════════════════════════════════════════════
# Figura 2 – Mapas de los top-5 índices de agua (escena 034)
# ══════════════════════════════════════════════════════════════════════════════

def fig2_indices_agua():
    print("[Fig 2] Mapas de índices espectrales de agua para escena", ESCENA)
    mask, _ = load_mask(ESCENA)
    bands = load_all_bands(ESCENA)

    indices_info = [
        ("NIR_G",    "NIR/G",     "YlOrRd_r",  "JM = 1.236"),
        ("NDWI",     "NDWI",      "RdBu",      "JM = 1.227"),
        ("GNDVI",    "GNDVI",     "RdYlGn",    "JM = 1.227"),
        ("MNDWI_RE", "MNDWI_RE",  "BrBG",      "JM = 1.146"),
        ("BI",       "BI",        "hot_r",     "JM = 1.063"),
    ]

    fig, axes = plt.subplots(1, 5, figsize=(16, 4.5))
    fig.suptitle(
        "Top-5 índices espectrales por separabilidad JM — Escena 034 (50 cm³ agua)\n"
        "Región fuera de máscara foliar oscurecida",
        fontsize=10, fontweight="bold", y=1.03
    )

    for ax, (idx_id, label, cmap, jm_txt) in zip(axes, indices_info):
        arr = load_index(ESCENA, idx_id)
        # Solo píxeles dentro de la máscara para normalización
        in_mask = arr[mask]
        p1, p99 = np.percentile(in_mask[np.isfinite(in_mask)], [2, 98])
        arr_disp = np.clip((arr - p1) / (p99 - p1 + 1e-9), 0.0, 1.0)
        arr_disp[~mask] = np.nan

        im = ax.imshow(arr_disp, cmap=cmap, vmin=0, vmax=1,
                       interpolation="bilinear")
        plt.colorbar(im, ax=ax, fraction=0.047, pad=0.03,
                     label="Valor norm.")
        ax.set_title(f"$\\bf{{{label}}}$\n{jm_txt}", fontsize=9)
        ax.axis("off")

        # Contorno de máscara
        from skimage import measure
        contours = measure.find_contours(mask.astype(float), 0.5)
        for c in contours:
            ax.plot(c[:, 1], c[:, 0], "w-", lw=0.6, alpha=0.7)

    plt.tight_layout()
    out = TESIS_DIR / "fig_tesis_02_indices_agua.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Guardado: {out.name}")


# ══════════════════════════════════════════════════════════════════════════════
# Figura 3 – Ranking JM de todos los índices
# ══════════════════════════════════════════════════════════════════════════════

def fig3_ranking_jm():
    print("[Fig 3] Gráfico de separabilidad JM")
    df = pd.read_csv(REP_DIR / "05_ranking_indices.csv")
    df = df.sort_values("JM_promedio", ascending=True)

    colors = []
    for jm in df["JM_promedio"]:
        if jm >= 1.0:
            colors.append("#1a6ea8")   # azul oscuro — alta separabilidad
        elif jm >= 0.7:
            colors.append("#7fb5d5")   # azul claro — moderada
        else:
            colors.append("#cccccc")   # gris — baja

    # Etiquetas más descriptivas
    label_map = {
        "NIR_G":        "NIR/G (razón)",
        "NDWI":         "NDWI",
        "GNDVI":        "GNDVI",
        "MNDWI_RE":     "MNDWI_RE",
        "BI":           "BI (brillo)",
        "NDWI_RE":      "NDWI_RE",
        "WI_approx":    "WI (aprox.)",
        "CIre":         "CI_re",
        "SPEC_CONTRAST":"Contraste esp.",
        "NDRE":         "NDRE",
        "LSWI_approx":  "LSWI (aprox.)",
        "SLAVI":        "SLAVI",
        "NDVI":         "NDVI",
        "NRVI":         "NRVI",
    }
    labels = [label_map.get(i, i) for i in df["indice"]]

    fig, ax = plt.subplots(figsize=(8, 5.5))
    bars = ax.barh(labels, df["JM_promedio"].values, color=colors,
                   edgecolor="white", linewidth=0.4, height=0.7)

    # Línea umbral
    ax.axvline(1.0, color="#d62728", linestyle="--", linewidth=1.2,
               label="Umbral alta separabilidad ($d_{JM}=1.0$)")
    ax.axvline(np.sqrt(2), color="#888888", linestyle=":", linewidth=1.0,
               label=r"Máximo teórico ($\sqrt{2} \approx 1.414$)")

    # Valores al final de cada barra
    for bar, val in zip(bars, df["JM_promedio"].values):
        ax.text(val + 0.008, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", ha="left", fontsize=7.5)

    # Leyenda de colores
    patch_alta = mpatches.Patch(color="#1a6ea8", label="Alta ($d_{JM} \geq 1.0$)")
    patch_mod  = mpatches.Patch(color="#7fb5d5", label="Moderada ($0.7 \leq d_{JM} < 1.0$)")
    patch_baja = mpatches.Patch(color="#cccccc", label="Baja ($d_{JM} < 0.7$)")
    ax.legend(handles=[patch_alta, patch_mod, patch_baja,
                        ax.get_lines()[0], ax.get_lines()[1]],
              loc="lower right", fontsize=8)

    ax.set_xlabel("Distancia de Jeffries-Matusita ($d_{JM}$)", fontsize=9)
    ax.set_title(
        "Separabilidad espectral entre zonas húmedas y secas\n"
        "en hojas de banano — 14 índices evaluados",
        fontweight="bold", fontsize=10
    )
    ax.set_xlim(0, 1.6)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    out = TESIS_DIR / "fig_tesis_03_separabilidad_jm.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Guardado: {out.name}")


# ══════════════════════════════════════════════════════════════════════════════
# Figura 4 – Calibración: real vs predicho (LOO-CV, modelo lineal)
# ══════════════════════════════════════════════════════════════════════════════

def fig4_calibracion_loocv():
    print("[Fig 4] Gráfico LOO-CV calibración")
    df    = pd.read_csv(REP_DIR / "07_loocv_Lineal.csv")
    metr  = pd.read_csv(REP_DIR / "07_calibracion_metricas.csv")
    lin   = metr[metr["modelo"] == "Lineal"].iloc[0]
    rmse, mae, r2 = float(lin["RMSE_cc"]), float(lin["MAE_cc"]), float(lin["R2"])

    y_real  = df["y_real"].values
    y_pred  = np.clip(df["y_pred"].values, 0, None)

    # Colores por nivel de agua (0-60 en pasos de 5)
    levels = sorted(df["y_real"].unique())
    cmap_lvl = plt.cm.viridis
    norm_lvl = Normalize(vmin=0, vmax=60)

    fig, ax = plt.subplots(figsize=(6.5, 6))

    for lvl in levels:
        idx = df["y_real"] == lvl
        sc = ax.scatter(y_real[idx], y_pred[idx],
                        color=cmap_lvl(norm_lvl(lvl)),
                        s=55, edgecolors="white", linewidths=0.4,
                        zorder=3, label=f"{int(lvl)} cc")

    # Línea 1:1
    lim = (-5, 70)
    ax.plot(lim, lim, "k--", linewidth=1.2, label="Línea 1:1 (pred. perfecta)", zorder=2)

    # Banda de ±RMSE
    ax.fill_between(lim,
                    [lim[0] - rmse, lim[1] - rmse],
                    [lim[0] + rmse, lim[1] + rmse],
                    color="gray", alpha=0.12, label=f"±RMSE ({rmse:.1f} cc)")

    # Anotación de métricas
    metrics_txt = (
        f"Regresión lineal múltiple (LOO-CV)\n"
        f"$R^2 = {r2:.3f}$\n"
        f"RMSE $= {rmse:.2f}$ cm³\n"
        f"MAE $= {mae:.2f}$ cm³"
    )
    ax.text(0.03, 0.97, metrics_txt, transform=ax.transAxes,
            va="top", ha="left", fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                      edgecolor="#aaaaaa", alpha=0.9))

    # Colorbar
    sm = plt.cm.ScalarMappable(cmap=cmap_lvl, norm=norm_lvl)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, pad=0.01)
    cbar.set_label("Volumen de agua real (cm³)", fontsize=8)
    cbar.ax.tick_params(labelsize=7.5)

    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("Volumen real de agua (cm³)", fontsize=9)
    ax.set_ylabel("Volumen predicho de agua (cm³)", fontsize=9)
    ax.set_title(
        "Validación cruzada LOO-CV — Regresión lineal múltiple\n"
        "Predicción de volumen de agua libre en hojas de banano",
        fontweight="bold", fontsize=10
    )
    ax.legend(loc="upper left", fontsize=7, ncol=2,
              bbox_to_anchor=(0.02, 0.88), framealpha=0.85)
    ax.grid(linestyle="--", alpha=0.4)
    ax.set_aspect("equal")

    plt.tight_layout()
    out = TESIS_DIR / "fig_tesis_04_calibracion_loocv.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Guardado: {out.name}")


# ══════════════════════════════════════════════════════════════════════════════
# Figura 5 – Estimaciones escenas no controladas
# ══════════════════════════════════════════════════════════════════════════════

def fig5_predicciones():
    print("[Fig 5] Gráfico predicciones escenas no controladas")
    df = pd.read_csv(REP_DIR / "07_predicciones_no_controladas.csv")

    escenas   = [f"Escena {int(e):03d}" for e in df["escena"]]
    agua_cc   = df["agua_cc_pred"].values
    agua_mm   = df["agua_mm_pred"].values * 1000  # convertir a µm para mayor legibilidad

    fig, ax1 = plt.subplots(figsize=(7, 5))

    x = np.arange(len(escenas))
    bars = ax1.bar(x, agua_cc, color=["#1a6ea8", "#cccccc", "#2878b5", "#5ba3d0"],
                   edgecolor="white", linewidth=0.5, width=0.55, zorder=3)

    # Valores sobre cada barra
    for bar, val in zip(bars, agua_cc):
        ax1.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 0.8,
                 f"{val:.1f} cm³", ha="center", va="bottom", fontsize=8.5,
                 fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(escenas, fontsize=9)
    ax1.set_ylabel("Volumen de agua estimado (cm³)", fontsize=9)
    ax1.set_ylim(0, max(agua_cc) * 1.25 + 5)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Eje secundario: lámina en µm
    ax2 = ax1.twinx()
    ax2.set_ylim(ax1.get_ylim()[0] * 1000 / df["area_hoja_cm2"].mean() * 10,
                 ax1.get_ylim()[1] * 1000 / df["area_hoja_cm2"].mean() * 10)
    # Calcular lámina correctamente: L_mm = cc / (n_px * GSD_cm^2) * 10 * 1000 µm/mm
    lamina_um = [
        (cc / (n_px * 4.0)) * 10 * 1000  # 4.0 = 2.0² cm²/px
        for cc, n_px in zip(df["agua_cc_pred"], df["n_px_hoja"])
    ]
    ax2.set_ylabel("Lámina equivalente (µm)", fontsize=9, color="#888888")
    ax2.tick_params(axis="y", labelcolor="#888888", labelsize=8)
    # Líneas punteadas para lámina
    for xi, lam in zip(x, lamina_um):
        ax2_yval = lam
    # Sólo mostrar valores
    for xi, lam, cc in zip(x, lamina_um, agua_cc):
        if cc > 0:
            ax2.text(xi + 0.28, lam + 0.3,
                     f"{lam:.1f} µm", ha="left", va="bottom",
                     fontsize=7.5, color="#888888", style="italic")

    # Líneas de referencia rango calibración
    ax1.axhline(0, color="black", linewidth=0.8)
    ax1.axhline(60, color="#d62728", linestyle=":", linewidth=1.1, alpha=0.7,
                label="Límite superior calibración (60 cm³)")
    ax1.legend(loc="upper right", fontsize=8)

    ax1.set_title(
        "Estimación de agua libre en escenas no controladas\n"
        "mediante regresión lineal múltiple calibrada",
        fontweight="bold", fontsize=10
    )

    plt.tight_layout()
    out = TESIS_DIR / "fig_tesis_05_predicciones.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Guardado: {out.name}")


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 60)
    print("Generación de figuras para tesis de maestría")
    print("=" * 60)
    TESIS_DIR.mkdir(exist_ok=True)

    try:
        fig1_composicion_segmentacion()
    except Exception as e:
        print(f"  [ERROR Fig 1]: {e}")

    try:
        fig2_indices_agua()
    except Exception as e:
        print(f"  [ERROR Fig 2]: {e}")

    try:
        fig3_ranking_jm()
    except Exception as e:
        print(f"  [ERROR Fig 3]: {e}")

    try:
        fig4_calibracion_loocv()
    except Exception as e:
        print(f"  [ERROR Fig 4]: {e}")

    try:
        fig5_predicciones()
    except Exception as e:
        print(f"  [ERROR Fig 5]: {e}")

    print("=" * 60)
    print("Figuras generadas en:", TESIS_DIR)
    print("=" * 60)
