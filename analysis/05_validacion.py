"""
Script 05 – Validación del Modelo de Detección de Agua
=======================================================
Objetivo:
    Generar métricas cuantitativas robustas para validar el desempeño
    del pipeline de detección de agua, sin requerir ground truth etiquetado.

Métricas de validación (sin ground truth):

    A. Separabilidad espectral
       - Jeffries-Matusita (JM) por índice y banda [0, 2]
       - Distancia de Bhattacharyya
       - Prueba Kolmogorov-Smirnov (KS) – significancia estadística

    B. Consistencia interna
       - Coeficiente de variación (CV) intra-clúster: menor = más homogéneo
       - Davies-Bouldin Score: menor = mejor separación de clústeres
       - Silhouette Score: mayor = mejor coherencia de clústeres [-1, 1]

    C. Validación estructural
       - Índice de bimodalidad (Freeman-Dale BC) > 0.555 → distribución bimodal
       - Histogramas de distribución dentro y fuera de detección
       - Curvas ROC-like usando percentiles de umbral (sensibilidad/especificidad
         estimada sin ground truth usando el percentil como proxy)

    D. Análisis comparativo de índices
       - Ranking de índices por JM y KS
       - Recomendación del mejor índice para este dataset

Salidas:
    outputs/figures/05_validacion_separabilidad.png
    outputs/figures/05_ranking_indices.png
    outputs/figures/05_curvas_sensibilidad.png
    outputs/reportes/05_reporte_validacion.csv
    outputs/reportes/05_ranking_indices.csv
    outputs/reportes/05_resumen_ejecutivo.txt
"""

import sys
import warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.stats import ks_2samp
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.cluster import KMeans
from tqdm import tqdm

from analysis.config import (
    DATA_DIR, FIG_DIR, MASK_DIR, REP_DIR,
    SPECTRAL_INDICES, BAND_NAMES, BAND_COLORS, DPI_FIG, MAX_SCENES
)
from analysis.utils import (
    discover_scenes, load_scene, compute_index, array_stats, separation_index
)

import rasterio
from rasterio.errors import NotGeoreferencedWarning
warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)


WATER_INDICES_IDS = [idx["id"] for idx in SPECTRAL_INDICES]


def load_masks(scene_id: str) -> tuple:
    """Carga máscaras de hoja y agua para una escena."""
    def _load(p):
        if not p.exists():
            return None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with rasterio.open(p) as src:
                return src.read(1).astype(bool)

    leaf = _load(MASK_DIR / scene_id / "mascara_hojas.tif")
    water = _load(MASK_DIR / scene_id / "mascara_agua.tif")
    return leaf, water


def compute_full_metrics(scene_id: str, arrays: dict, leaf_mask: np.ndarray,
                         water_mask: np.ndarray) -> dict:
    """
    Calcula el conjunto completo de métricas de validación para una escena.
    """
    dry_mask = leaf_mask & ~water_mask
    wet_mask = leaf_mask & water_mask

    if wet_mask.sum() < 10 or dry_mask.sum() < 10:
        return {"escena": scene_id, "error": "pocos_pixeles"}

    record = {"escena": scene_id}

    # ── A. Separabilidad JM y KS ─────────────────────────────────────────
    for idx_id in WATER_INDICES_IDS:
        arr = compute_index(idx_id, arrays)
        vals_wet = arr[wet_mask]
        vals_dry = arr[dry_mask]

        jm = separation_index(vals_wet, vals_dry)
        ks_stat, ks_pval = ks_2samp(vals_wet.ravel(), vals_dry.ravel())

        record[f"JM_{idx_id}"]       = jm
        record[f"KS_stat_{idx_id}"]  = float(ks_stat)
        record[f"KS_pval_{idx_id}"]  = float(ks_pval)
        record[f"mean_wet_{idx_id}"] = float(np.mean(vals_wet))
        record[f"mean_dry_{idx_id}"] = float(np.mean(vals_dry))
        record[f"diff_{idx_id}"]     = float(np.mean(vals_wet) - np.mean(vals_dry))

    # ── B. Silhouette y Davies-Bouldin ───────────────────────────────────
    # Usar un subconjunto si la escena es muy grande
    ys, xs = np.where(leaf_mask)
    max_sample = 5000
    if len(ys) > max_sample:
        idx_sample = np.random.choice(len(ys), max_sample, replace=False)
        ys_s, xs_s = ys[idx_sample], xs[idx_sample]
    else:
        ys_s, xs_s = ys, xs

    features_list = []
    for idx_id in ["NDWI", "BI", "NDVI", "SPEC_CONTRAST"]:
        arr = compute_index(idx_id, arrays)
        features_list.append(arr[ys_s, xs_s])

    features = np.column_stack(features_list)
    valid    = np.all(np.isfinite(features), axis=1)

    if valid.sum() >= 20:
        labels_sample = water_mask[ys_s, xs_s].astype(int)
        feat_norm = (features[valid] - features[valid].mean(0)) / (features[valid].std(0) + 1e-8)
        lbl_valid = labels_sample[valid]

        if len(np.unique(lbl_valid)) == 2:
            try:
                sil = silhouette_score(feat_norm, lbl_valid, sample_size=2000)
                record["silhouette_score"] = float(sil)
            except Exception:
                record["silhouette_score"] = np.nan

            try:
                db = davies_bouldin_score(feat_norm, lbl_valid)
                record["davies_bouldin_score"] = float(db)
            except Exception:
                record["davies_bouldin_score"] = np.nan
        else:
            record["silhouette_score"] = np.nan
            record["davies_bouldin_score"] = np.nan

    # ── C. Bimodalidad ───────────────────────────────────────────────────
    from scipy.stats import skew, kurtosis
    for idx_id in WATER_INDICES_IDS:
        arr = compute_index(idx_id, arrays)
        vals = arr[leaf_mask]
        n = len(vals)
        if n < 10:
            record[f"BC_{idx_id}"] = np.nan
            continue
        s = skew(vals)
        k = kurtosis(vals, fisher=False)
        correction = 3 * (n - 1)**2 / ((n - 2) * (n - 3)) if n > 3 else 3
        bc = (s**2 + 1) / (k + correction)
        record[f"BC_{idx_id}"] = float(np.clip(bc, 0, 1))

    # Estadísticas generales
    record["n_px_hoja"]  = int(leaf_mask.sum())
    record["n_px_agua"]  = int(wet_mask.sum())
    record["n_px_seco"]  = int(dry_mask.sum())
    record["pct_agua"]   = float(100 * wet_mask.sum() / (leaf_mask.sum() + 1e-8))

    return record


def compute_threshold_sensitivity(
    scene_id: str,
    arrays: dict,
    leaf_mask: np.ndarray,
    index_id: str = "NDWI",
    n_thresholds: int = 20,
) -> pd.DataFrame:
    """
    Curva de sensibilidad/especificidad estimada sin ground truth.
    Usa el percentil del umbral como proxy del recall (fracción de píxeles
    clasificados como agua).
    """
    arr = compute_index(index_id, arrays)
    vals = arr[leaf_mask]
    records = []
    for p in np.linspace(50, 99, n_thresholds):
        thr = np.percentile(vals, p)
        water_p = (arr > thr) & leaf_mask
        n_water = int(water_p.sum())
        n_leaf  = int(leaf_mask.sum())
        frac    = n_water / (n_leaf + 1e-8)

        # Separación entre agua y seco usando este umbral
        dry_p = leaf_mask & ~water_p
        jm = separation_index(arr[water_p], arr[dry_p]) if water_p.sum() > 5 and dry_p.sum() > 5 else np.nan

        records.append({
            "escena": scene_id,
            "indice": index_id,
            "percentil": p,
            "umbral": float(thr),
            "n_agua": n_water,
            "frac_agua": float(frac),
            "JM_separabilidad": jm,
        })
    return pd.DataFrame(records)


def plot_separability_heatmap(df: pd.DataFrame, out_dir: Path) -> None:
    """Mapa de calor de separabilidad JM por índice y escena."""
    jm_cols = sorted([c for c in df.columns if c.startswith("JM_")])
    idx_names = [c.replace("JM_", "") for c in jm_cols]

    jm_data = df[["escena"] + jm_cols].set_index("escena")
    jm_data.columns = idx_names

    fig, ax = plt.subplots(figsize=(max(12, len(idx_names) * 0.9), max(6, len(df) * 0.4 + 2)))
    im = ax.imshow(jm_data.values, aspect="auto", cmap="RdYlGn", vmin=0, vmax=2)
    ax.set_xticks(range(len(idx_names)))
    ax.set_xticklabels(idx_names, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(jm_data)))
    ax.set_yticklabels(jm_data.index, fontsize=8)
    plt.colorbar(im, ax=ax, label="JM [0=nula, 2=perfecta]")
    ax.set_title("Separabilidad Jeffries-Matusita: Agua vs. Hoja Seca\npor índice espectral y escena",
                 fontsize=12, fontweight="bold")

    # Anotar valores
    for i in range(len(jm_data)):
        for j in range(len(idx_names)):
            val = jm_data.values[i, j]
            if np.isfinite(val):
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=6,
                        color="black" if val < 1 else "white")

    plt.tight_layout()
    out_path = out_dir / "05_validacion_separabilidad.png"
    fig.savefig(out_path, dpi=DPI_FIG, bbox_inches="tight")
    plt.close(fig)
    print(f"  Guardado: {out_path.name}")


def plot_index_ranking(df: pd.DataFrame, out_dir: Path) -> None:
    """Ranking de índices por separabilidad JM promedio."""
    jm_cols = [c for c in df.columns if c.startswith("JM_")]
    jm_mean = df[jm_cols].mean().rename(lambda x: x.replace("JM_", "")).sort_values(ascending=False)
    bc_cols  = [c for c in df.columns if c.startswith("BC_")]
    bc_mean  = df[bc_cols].mean().rename(lambda x: x.replace("BC_", ""))

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle("Ranking de índices espectrales para detección de agua\n(P4 Multispectral, promedio sobre todas las escenas)",
                 fontsize=12, fontweight="bold")

    # JM ranking
    colors = ["#2166ac" if v >= 1.0 else "#92c5de" if v >= 0.5 else "#f4a582"
              for v in jm_mean.values]
    ax = axes[0]
    bars = ax.barh(jm_mean.index, jm_mean.values, color=colors)
    ax.axvline(0.555, ls="--", color="orange", lw=1.5, label="JM=0.555 (mínimo aceptable)")
    ax.axvline(1.0,   ls="--", color="green",  lw=1.5, label="JM=1.0 (bueno)")
    ax.axvline(1.8,   ls="--", color="darkblue", lw=1.5, label="JM=1.8 (excelente)")
    ax.set_xlabel("Separabilidad JM promedio [0, 2]")
    ax.set_title("A. Jeffries-Matusita\n(agua vs. seco en hoja)")
    ax.legend(fontsize=8)
    for bar, val in zip(bars, jm_mean.values):
        ax.text(max(0, val) + 0.01, bar.get_y() + bar.get_height()/2,
                f"{val:.3f}", va="center", fontsize=8)

    # BC bimodalidad
    ax2 = axes[1]
    bc_ordered = bc_mean.reindex(jm_mean.index).dropna()
    colors2 = ["#2166ac" if v >= 0.555 else "#f4a582" for v in bc_ordered.values]
    bars2 = ax2.barh(bc_ordered.index, bc_ordered.values, color=colors2)
    ax2.axvline(0.555, ls="--", color="orange", lw=1.5, label="BC=0.555 (umbral bimodal)")
    ax2.set_xlabel("Coeficiente de bimodalidad (Freeman-Dale BC)")
    ax2.set_title("B. Bimodalidad del histograma\n(dentro de máscara de hoja)")
    ax2.legend(fontsize=8)
    for bar, val in zip(bars2, bc_ordered.values):
        ax2.text(max(0, val) + 0.005, bar.get_y() + bar.get_height()/2,
                 f"{val:.3f}", va="center", fontsize=8)

    plt.tight_layout()
    out_path = out_dir / "05_ranking_indices.png"
    fig.savefig(out_path, dpi=DPI_FIG, bbox_inches="tight")
    plt.close(fig)
    print(f"  Guardado: {out_path.name}")


def generate_executive_report(df: pd.DataFrame, out_dir: Path) -> None:
    """Genera resumen ejecutivo en texto."""
    jm_cols = [c for c in df.columns if c.startswith("JM_")]
    jm_mean = df[jm_cols].mean().rename(lambda x: x.replace("JM_", "")).sort_values(ascending=False)

    lines = [
        "=" * 70,
        "REPORTE EJECUTIVO DE VALIDACIÓN",
        "Detección de agua en hojas de banano – P4 Multispectral",
        "=" * 70,
        "",
        f"Escenas analizadas: {len(df)}",
        f"Cobertura de hojas media: {df.get('pct_agua', pd.Series([0])).mean():.1f}% agua detec.",
        "",
        "RANKING DE ÍNDICES POR SEPARABILIDAD JM",
        "-" * 40,
    ]
    for idx_name, jm_val in jm_mean.items():
        if not np.isfinite(jm_val):
            continue
        if jm_val >= 1.8:
            calidad = "EXCELENTE"
        elif jm_val >= 1.0:
            calidad = "BUENO"
        elif jm_val >= 0.555:
            calidad = "ACEPTABLE"
        else:
            calidad = "INSUFICIENTE"
        lines.append(f"  {idx_name:20s}: JM={jm_val:.4f} [{calidad}]")

    lines += [
        "",
        "MEJOR ÍNDICE RECOMENDADO:",
        f"  {jm_mean.index[0]} (JM={jm_mean.iloc[0]:.4f})",
        "",
        "LIMITACIONES DEL P4 MULTISPECTRAL PARA DETECCIÓN DE AGUA:",
        "  - Sin bandas SWIR (1300-2500nm): sensibilidad directa al agua muy reducida",
        "  - Sin NIR >900nm: se pierden las bandas de absorción de agua 970nm y 1200nm",
        "  - Sin térmico: no se puede detectar efecto de enfriamiento evaporativo",
        "  - La detección se basa en efectos secundarios (especular, cambio NDVI, NDWI)",
        "",
        "METODOLOGÍA DE VALIDACIÓN (sin ground truth):",
        "  - JM: distancia Jeffries-Matusita entre distribuciones agua/seco",
        "  - KS: prueba Kolmogorov-Smirnov de diferencia estadística",
        "  - BC: coeficiente de bimodalidad Freeman-Dale (>0.555 = bimodal)",
        "  - Silhouette: coherencia de clústeres (-1 a 1)",
        "  - Davies-Bouldin: compactación vs. separación de clústeres (menor = mejor)",
        "=" * 70,
    ]

    out_path = out_dir / "05_resumen_ejecutivo.txt"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"  Guardado: {out_path.name}")
    print("\n" + "\n".join(lines[5:]))


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    REP_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print(" Validación del modelo de detección de agua")
    print("=" * 60)

    scenes = discover_scenes(DATA_DIR)
    scene_ids = list(scenes.keys())
    if MAX_SCENES:
        scene_ids = scene_ids[:MAX_SCENES]

    all_records = []
    threshold_curves = []

    for sid in tqdm(scene_ids, desc="Validando escenas"):
        leaf_mask, water_mask = load_masks(sid)
        if leaf_mask is None or water_mask is None:
            print(f"  [!] Escena {sid}: máscaras no encontradas. Ejecute scripts 03 y 04.")
            continue

        arrays = load_scene(scenes[sid], normalize=True)
        record = compute_full_metrics(sid, arrays, leaf_mask, water_mask)
        all_records.append(record)

        # Curva de sensibilidad para NDWI y BI
        for idx_id in ["NDWI", "BI", "NDWI_RE"]:
            curve = compute_threshold_sensitivity(sid, arrays, leaf_mask, idx_id)
            threshold_curves.append(curve)

    if not all_records:
        print("[!] No hay datos de validación. Ejecute scripts 03 y 04 primero.")
        return

    df = pd.DataFrame(all_records)
    out_csv = REP_DIR / "05_reporte_validacion.csv"
    df.to_csv(out_csv, index=False)
    print(f"\nReporte guardado: {out_csv}")

    # Ranking de índices
    jm_cols = [c for c in df.columns if c.startswith("JM_")]
    jm_mean = df[jm_cols].mean().rename(lambda x: x.replace("JM_", "")).sort_values(ascending=False)
    df_rank = pd.DataFrame({"indice": jm_mean.index, "JM_promedio": jm_mean.values})
    df_rank.to_csv(REP_DIR / "05_ranking_indices.csv", index=False)

    # Figuras
    plot_separability_heatmap(df, FIG_DIR)
    plot_index_ranking(df, FIG_DIR)
    generate_executive_report(df, REP_DIR)

    # Curvas de sensibilidad
    if threshold_curves:
        df_curves = pd.concat(threshold_curves, ignore_index=True)
        df_curves.to_csv(REP_DIR / "05_curvas_sensibilidad.csv", index=False)

        fig, ax = plt.subplots(figsize=(10, 6))
        for idx_id in df_curves["indice"].unique():
            sub = df_curves[df_curves["indice"] == idx_id].groupby("percentil")["JM_separabilidad"].mean()
            ax.plot(sub.index, sub.values, marker="o", label=idx_id, lw=2)
        ax.axhline(0.555, ls="--", color="orange", lw=1.5, label="Mínimo aceptable JM=0.555")
        ax.axhline(1.0, ls="--", color="green", lw=1.5, label="Bueno JM=1.0")
        ax.set_xlabel("Percentil del umbral (%)")
        ax.set_ylabel("Separabilidad JM promedio")
        ax.set_title("Sensibilidad del umbral: JM vs. percentil de corte\n(promedio sobre todas las escenas)")
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)
        fig.savefig(FIG_DIR / "05_curvas_sensibilidad.png", dpi=DPI_FIG, bbox_inches="tight")
        plt.close(fig)
        print(f"  Guardado: 05_curvas_sensibilidad.png")

    print("\n[OK] Validación completada.")


if __name__ == "__main__":
    main()
