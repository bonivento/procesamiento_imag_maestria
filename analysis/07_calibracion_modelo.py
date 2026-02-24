"""
Script 07 – Calibración y Modelo de Estimación de Agua
=======================================================
Objetivo (OBJ 3):
    Desarrollar un modelo que estime cuantitativamente la película de agua
    libre en hojas de banano a partir de índices espectrales, usando las
    escenas del experimento controlado como datos de calibración.

Estructura del experimento:
    - Escenas tipo 'fondo'         : sin hojas de banano → excluidas
    - Escenas tipo 'controlado'    : agua_cc conocida → ENTRENAMIENTO
    - Escenas tipo 'no_controlado' : agua regada no cuantificada → PREDICCIÓN

Pipeline de calibración:
    1. Cargar metadatos (metadatos_experimento.csv)
    2. Para cada escena controlada:
       a. Cargar bandas + máscara de hoja (de módulo 03)
       b. Calcular top-5 índices (NIR_G, NDWI, GNDVI, MNDWI_RE, BI)
       c. Extraer estadísticas de píxeles de hoja
       d. Data augmentation: bootstrap + mixup + ruido
    3. Entrenar modelos de regresión: Lineal, Polinomial (deg=2), RandomForest
    4. Validar con Leave-One-Out Cross-Validation (LOO-CV)
       LOO-CV es la estrategia óptima con datasets pequeños
    5. Seleccionar mejor modelo por RMSE
    6. Aplicar a escenas no controladas → estimar agua_cc y agua_mm
    7. Generar visualizaciones y reportes

Conversión cc → mm de lámina:
    Para convertir cm³ a espesor de película (mm):
        agua_mm = agua_cc / (area_hoja_px × GSD_cm²) × 10
    donde GSD_cm = tamaño de píxel en cm (configurable en config.py)

Salidas:
    outputs/reportes/07_calibracion_metricas.csv
    outputs/reportes/07_predicciones_no_controladas.csv
    outputs/figures/07_calibracion_loocv.png
    outputs/figures/07_predicciones.png
    outputs/figures/07_importancia_features.png
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from tqdm import tqdm
import rasterio
from rasterio.errors import NotGeoreferencedWarning

warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)

from analysis.config import (
    DATA_DIR, FIG_DIR, MASK_DIR, REP_DIR,
    DPI_FIG, MAX_SCENES, GSD_CM_PX,
    CALIBRATION_INDICES, N_BOOTSTRAP, MIXUP_PAIRS,
)
from analysis.utils import discover_scenes, load_scene, compute_index
from analysis.augmentacion import (
    augment_scene_features, mixup_scenes,
)

METADATA_FILE = Path(__file__).parent / "metadatos_experimento.csv"

# ── Utilidades de carga ───────────────────────────────────────────────────────

def load_metadata() -> pd.DataFrame:
    """
    Carga y valida el archivo de metadatos del experimento.
    Solo retorna escenas con datos suficientes para modelado.
    """
    df = pd.read_csv(METADATA_FILE, dtype={"escena": str})
    df["escena"] = df["escena"].str.zfill(3)

    # Filtrar escenas sin clasificación
    df = df[df["tipo"].notna()]

    # Convertir agua_cc a numérico
    df["agua_cc"] = pd.to_numeric(df["agua_cc"], errors="coerce")

    print(f"Metadatos cargados: {len(df)} escenas totales")
    print(f"  Fondo:         {(df.tipo == 'fondo').sum()}")
    print(f"  Controladas:   {(df.tipo == 'controlado').sum()}")
    print(f"  No controladas:{(df.tipo == 'no_controlado').sum()}")
    incomplete = df[(df.tipo == "controlado") & df["agua_cc"].isna()]
    if len(incomplete) > 0:
        print(f"\n  ADVERTENCIA: {len(incomplete)} escenas controladas sin agua_cc.")
        print(f"  Completar {METADATA_FILE.name} antes de entrenar el modelo.")
        print(f"  Escenas incompletas: {incomplete['escena'].tolist()}")
    return df


def load_leaf_mask(scene_id: str) -> np.ndarray:
    """Carga la máscara binaria de hoja del módulo 03."""
    mask_path = MASK_DIR / scene_id / "mascara_hojas.tif"
    if not mask_path.exists():
        raise FileNotFoundError(
            f"Máscara de hoja no encontrada: {mask_path}\n"
            f"Ejecutar primero: python analysis/03_segmentacion_hojas.py"
        )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with rasterio.open(mask_path) as src:
            return src.read(1).astype(bool)


# ── Extracción de features espectrales ───────────────────────────────────────

def extract_pixel_values(
    arrays: dict,
    leaf_mask: np.ndarray,
    indices: list = CALIBRATION_INDICES,
) -> dict:
    """
    Extrae los valores de píxel de cada índice dentro de la máscara de hoja.

    Returns
    -------
    dict { index_name: np.ndarray 1D de valores de píxeles de hoja }
    """
    pixel_vals = {}
    for idx_name in indices:
        idx_arr = compute_index(idx_name, arrays)
        vals = idx_arr[leaf_mask]
        vals = vals[np.isfinite(vals)]
        pixel_vals[idx_name] = vals
    return pixel_vals


def pixel_values_to_stats(pixel_vals: dict) -> dict:
    """
    Convierte dict de valores de píxel a estadísticas agregadas
    (una fila de features para el modelo de regresión).
    """
    stats = {}
    for name, vals in pixel_vals.items():
        if vals.size == 0:
            continue
        stats[f"{name}_mean"] = float(np.mean(vals))
        stats[f"{name}_std"]  = float(np.std(vals))
        stats[f"{name}_p25"]  = float(np.percentile(vals, 25))
        stats[f"{name}_p50"]  = float(np.percentile(vals, 50))
        stats[f"{name}_p75"]  = float(np.percentile(vals, 75))
    return stats


# ── Ensamble de dataset de entrenamiento ─────────────────────────────────────

def build_training_dataset(
    scenes_meta: pd.DataFrame,
    all_scenes: dict,
    n_bootstrap: int = N_BOOTSTRAP,
    do_mixup: bool = MIXUP_PAIRS,
) -> tuple:
    """
    Construye el dataset de entrenamiento con augmentación.

    Para cada escena controlada con agua_cc conocida:
        1. Extrae píxeles de hoja y calcula features
        2. Aplica bootstrap (n_bootstrap muestras)
        3. Aplica ruido espectral (×3 copias)

    Después de procesar todas las escenas:
        4. Mixup entre pares de escenas con diferente nivel de agua

    Returns
    -------
    (X_train, y_train, scene_ids_orig)
        X_train       : np.ndarray (N, F)  features de entrenamiento
        y_train       : np.ndarray (N,)    etiquetas agua_cc
        scene_ids_orig: lista de scene_id para cada escena base
    """
    ctrl = scenes_meta[
        (scenes_meta["tipo"] == "controlado") &
        scenes_meta["agua_cc"].notna()
    ].copy()

    if len(ctrl) == 0:
        raise ValueError(
            "No hay escenas controladas con agua_cc conocida.\n"
            f"Completar {METADATA_FILE.name} con los valores de agua_cc."
        )

    print(f"\nEscenas para entrenamiento: {len(ctrl)}")
    print(f"  Niveles de agua (cc): {sorted(ctrl['agua_cc'].unique())}")

    all_feats = []
    all_labels = []
    scene_feat_cache = {}   # {escena: (df_bootstrap, agua_cc)} para mixup

    for _, row in tqdm(ctrl.iterrows(), total=len(ctrl), desc="Preparando features"):
        sid      = row["escena"]
        agua_cc  = float(row["agua_cc"])

        if sid not in all_scenes:
            print(f"  AVISO: escena {sid} no encontrada en datos crudos, omitiendo.")
            continue

        try:
            leaf_mask = load_leaf_mask(sid)
        except FileNotFoundError as e:
            print(f"  AVISO: {e}")
            continue

        if not leaf_mask.any():
            print(f"  AVISO: escena {sid} tiene máscara de hoja vacía (tipo='fondo'?), omitiendo.")
            continue

        arrays    = load_scene(all_scenes[sid], normalize=True)
        pix_vals  = extract_pixel_values(arrays, leaf_mask)

        # Augmentación: bootstrap + ruido espectral
        df_aug, labels_aug = augment_scene_features(
            pix_vals, agua_cc, n_bootstrap=n_bootstrap,
            n_noise_copies=2, noise_frac=0.01, random_seed=int(sid),
        )
        if not df_aug.empty:
            all_feats.append(df_aug)
            all_labels.append(labels_aug)
            scene_feat_cache[sid] = (df_aug, agua_cc)

    if not all_feats:
        raise ValueError("No se pudieron extraer features de ninguna escena.")

    # Mixup entre pares de escenas de diferente nivel de agua
    if do_mixup and len(scene_feat_cache) >= 2:
        scene_list = list(scene_feat_cache.items())
        n_pairs = min(len(scene_list) * 3, 50)  # máximo 50 pares
        rng = np.random.default_rng(99)
        pair_indices = rng.choice(len(scene_list), size=(n_pairs, 2), replace=True)

        for i, j in pair_indices:
            sid_a, (df_a, lbl_a) = scene_list[i]
            sid_b, (df_b, lbl_b) = scene_list[j]
            if abs(lbl_a - lbl_b) < 1e-6:
                continue  # no mezclar escenas con mismo nivel
            df_mix, lbls_mix = mixup_scenes(
                df_a, df_b, lbl_a, lbl_b, n_mixups=50, alpha=2.0,
            )
            all_feats.append(df_mix)
            all_labels.append(lbls_mix)

    X_all = pd.concat(all_feats, ignore_index=True).values.astype(np.float32)
    y_all = np.concatenate(all_labels).astype(np.float32)

    # Eliminar NaN residuales
    valid = np.isfinite(X_all).all(axis=1) & np.isfinite(y_all)
    X_all, y_all = X_all[valid], y_all[valid]

    print(f"\nDataset aumentado: {X_all.shape[0]:,} muestras × {X_all.shape[1]} features")
    return X_all, y_all, list(scene_feat_cache.keys())


# ── Definición de modelos ─────────────────────────────────────────────────────

def build_models() -> dict:
    """
    Retorna los modelos de regresión a evaluar.
    Todos normalizan features internamente con StandardScaler.
    """
    return {
        "Lineal": Pipeline([
            ("scaler", StandardScaler()),
            ("reg", LinearRegression()),
        ]),
        "Polinomial_d2": Pipeline([
            ("scaler", StandardScaler()),
            ("poly", PolynomialFeatures(degree=2, include_bias=False)),
            ("reg", LinearRegression()),
        ]),
        "RandomForest": Pipeline([
            ("scaler", StandardScaler()),
            ("reg", RandomForestRegressor(
                n_estimators=200, max_depth=6,
                min_samples_leaf=10, random_state=42, n_jobs=-1,
            )),
        ]),
    }


# ── Validación Leave-One-Out (nivel de agua) ──────────────────────────────────

def loocv_by_water_level(
    ctrl_meta: pd.DataFrame,
    all_scenes: dict,
    n_bootstrap: int = N_BOOTSTRAP,
) -> dict:
    """
    Leave-One-Out Cross-Validation a nivel de ESCENA ORIGINAL.

    Optimizado: pre-computa pixel_values y augmentacion UNA sola vez para
    todas las escenas, luego en cada fold solo excluye la escena de test.
    Esto reduce la complejidad de O(N^2) a O(N) en carga de datos.

    Returns
    -------
    dict { model_name: (df_folds, rmse, mae, r2) }
    """
    ctrl = ctrl_meta[
        (ctrl_meta["tipo"] == "controlado") &
        ctrl_meta["agua_cc"].notna()
    ].copy()

    # PASO 1: pre-computar pixel_values, stats y augmentacion de cada escena
    print("Pre-computando features (carga unica de imagenes)...")
    scene_pix_vals = {}   # {sid: dict{index: array_1d}}
    scene_stats    = {}   # {sid: dict de estadisticas escalares}
    scene_labels   = {}   # {sid: agua_cc float}
    scene_aug      = {}   # {sid: (df_aug, labels_aug ndarray)}
    feat_cols      = None

    for _, row in tqdm(ctrl.iterrows(), total=len(ctrl), desc="Cargando escenas"):
        sid = row["escena"]
        if sid not in all_scenes:
            continue
        try:
            leaf_mask = load_leaf_mask(sid)
        except FileNotFoundError:
            continue
        if not leaf_mask.any():
            continue

        arrays   = load_scene(all_scenes[sid], normalize=True)
        pix_vals = extract_pixel_values(arrays, leaf_mask)
        stats    = pixel_values_to_stats(pix_vals)
        if not stats:
            continue

        agua_cc = float(row["agua_cc"])
        if feat_cols is None:
            feat_cols = list(stats.keys())

        scene_pix_vals[sid] = pix_vals
        scene_stats[sid]    = stats
        scene_labels[sid]   = agua_cc

        # Augmentacion pre-computada: bootstrap + ruido espectral
        df_aug, lbls_aug = augment_scene_features(
            pix_vals, agua_cc,
            n_bootstrap=n_bootstrap,
            n_noise_copies=2, noise_frac=0.01,
            random_seed=int(sid),
        )
        if not df_aug.empty:
            scene_aug[sid] = (df_aug[feat_cols], lbls_aug)

    scene_ids = list(scene_aug.keys())
    if len(scene_ids) < 3:
        print("Insuficientes escenas para LOO-CV.")
        return {}

    print(f"\nLOO-CV sobre {len(scene_ids)} escenas (una escena = un fold)")
    models = build_models()
    all_results = {m: [] for m in models}

    # PASO 2: LOO-CV usando datos pre-computados (sin re-cargar nada)
    for test_sid in tqdm(scene_ids, desc="LOO-CV"):
        # Dataset de train: concatenar augmentaciones de todas las escenas MENOS la de test
        train_dfs   = [df for sid, (df, _)   in scene_aug.items() if sid != test_sid]
        train_lbls  = [lb for sid, (_, lb)   in scene_aug.items() if sid != test_sid]

        if not train_dfs:
            continue

        X_train = pd.concat(train_dfs, ignore_index=True).values.astype(np.float32)
        y_train = np.concatenate(train_lbls).astype(np.float32)
        valid   = np.isfinite(X_train).all(axis=1) & np.isfinite(y_train)
        X_train, y_train = X_train[valid], y_train[valid]

        # Test: stats originales (sin augmentacion) de la escena dejada fuera
        test_stats  = scene_stats[test_sid]
        test_label  = scene_labels[test_sid]
        X_test = np.array([[test_stats.get(c, np.nan) for c in feat_cols]],
                          dtype=np.float32)

        for model_name, model in models.items():
            try:
                model.fit(X_train, y_train)
                y_pred = float(model.predict(X_test)[0])
                all_results[model_name].append({
                    "escena":  test_sid,
                    "y_real":  test_label,
                    "y_pred":  y_pred,
                    "error":   y_pred - test_label,
                    "abs_err": abs(y_pred - test_label),
                })
            except Exception as e:
                print(f"  Error modelo {model_name} fold {test_sid}: {e}")

    # Consolidar y reportar resultados
    results_dfs = {}
    for model_name, rows in all_results.items():
        if rows:
            df   = pd.DataFrame(rows)
            rmse = float(np.sqrt(np.mean(df["error"] ** 2)))
            mae  = float(df["abs_err"].mean())
            r2   = float(r2_score(df["y_real"], df["y_pred"]))
            print(f"\n  {model_name:20s}: RMSE={rmse:.2f} cc  MAE={mae:.2f} cc  R2={r2:.3f}")
            results_dfs[model_name] = (df, rmse, mae, r2)

    return results_dfs


# ── Predicción en escenas no controladas ────────────────────────────────────

def predict_uncontrolled(
    best_model,
    best_feat_cols: list,
    uncontrolled_meta: pd.DataFrame,
    all_scenes: dict,
    gsd_cm: float = GSD_CM_PX,
) -> pd.DataFrame:
    """
    Aplica el mejor modelo a las escenas no controladas para estimar agua_cc
    y calcular el espesor de lámina en mm.

    Conversión cc → mm:
        area_cm2 = n_px_hoja × gsd_cm²
        agua_mm  = agua_cc / area_cm2 × 10   (1 cc/cm² = 10 mm)
    """
    rows = []
    for _, row in uncontrolled_meta.iterrows():
        sid = row["escena"]
        if sid not in all_scenes:
            continue
        try:
            leaf_mask = load_leaf_mask(sid)
        except FileNotFoundError:
            continue
        if not leaf_mask.any():
            continue

        arrays   = load_scene(all_scenes[sid], normalize=True)
        pix_vals = extract_pixel_values(arrays, leaf_mask)
        stats    = pixel_values_to_stats(pix_vals)

        # Alinear features con las del modelo
        x_row = [stats.get(col, np.nan) for col in best_feat_cols]
        if any(np.isnan(x_row)):
            continue

        X_pred    = np.array([x_row], dtype=np.float32)
        agua_cc   = float(best_model.predict(X_pred)[0])
        agua_cc   = max(0.0, agua_cc)  # no puede ser negativo

        n_px_hoja = leaf_mask.sum()
        area_cm2  = n_px_hoja * (gsd_cm ** 2)
        agua_mm   = (agua_cc / area_cm2 * 10) if area_cm2 > 0 else np.nan

        rows.append({
            "escena":        sid,
            "n_px_hoja":     int(n_px_hoja),
            "area_hoja_cm2": float(area_cm2),
            "agua_cc_pred":  float(agua_cc),
            "agua_mm_pred":  float(agua_mm) if not np.isnan(agua_mm) else None,
            "gsd_cm":        gsd_cm,
        })

    return pd.DataFrame(rows)


# ── Visualizaciones ──────────────────────────────────────────────────────────

def plot_loocv_results(results_dfs: dict, out_dir: Path) -> None:
    """Gráfico de comparación y = real vs y = predicho para cada modelo."""
    n_models = len(results_dfs)
    fig, axes = plt.subplots(1, n_models, figsize=(6 * n_models, 5))
    if n_models == 1:
        axes = [axes]

    fig.suptitle("Validación LOO-CV por escena – agua_cc real vs. predicha",
                 fontsize=12, fontweight="bold")

    for ax, (model_name, (df, rmse, mae, r2)) in zip(axes, results_dfs.items()):
        lims = [min(df["y_real"].min(), df["y_pred"].min()) - 2,
                max(df["y_real"].max(), df["y_pred"].max()) + 2]
        ax.plot(lims, lims, "k--", lw=1, alpha=0.5, label="ideal")
        ax.scatter(df["y_real"], df["y_pred"],
                   c=df["abs_err"], cmap="Reds", vmin=0, vmax=df["abs_err"].max(),
                   s=60, edgecolors="k", lw=0.5, zorder=3)
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_xlabel("Agua real (cc)")
        ax.set_ylabel("Agua predicha (cc)")
        ax.set_title(f"{model_name}\nRMSE={rmse:.2f}  MAE={mae:.2f}  R²={r2:.3f}")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out_path = out_dir / "07_calibracion_loocv.png"
    fig.savefig(out_path, dpi=DPI_FIG, bbox_inches="tight")
    plt.close(fig)
    print(f"  Guardado: {out_path.name}")


def plot_predictions(pred_df: pd.DataFrame, out_dir: Path) -> None:
    """Barplot de predicciones para escenas no controladas."""
    if pred_df.empty:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Estimación de agua – Escenas no controladas",
                 fontsize=12, fontweight="bold")

    ax1.bar(pred_df["escena"], pred_df["agua_cc_pred"],
            color="steelblue", edgecolor="k", lw=0.5)
    ax1.set_xlabel("Escena")
    ax1.set_ylabel("Agua estimada (cc)")
    ax1.set_title("Volumen estimado de agua por escena")
    ax1.grid(axis="y", alpha=0.3)

    if pred_df["agua_mm_pred"].notna().any():
        ax2.bar(pred_df["escena"], pred_df["agua_mm_pred"],
                color="royalblue", edgecolor="k", lw=0.5)
        ax2.set_xlabel("Escena")
        ax2.set_ylabel("Espesor de lámina (mm)")
        ax2.set_title("Espesor de película de agua estimado")
        ax2.grid(axis="y", alpha=0.3)
    else:
        ax2.text(0.5, 0.5, "Sin GSD configurado\n(ajustar GSD_CM_PX en config.py)",
                 ha="center", va="center", transform=ax2.transAxes)

    plt.tight_layout()
    out_path = out_dir / "07_predicciones.png"
    fig.savefig(out_path, dpi=DPI_FIG, bbox_inches="tight")
    plt.close(fig)
    print(f"  Guardado: {out_path.name}")


def plot_feature_importance(best_model, feat_cols: list, out_dir: Path) -> None:
    """Importancia de features del RandomForest (si es ese el mejor modelo)."""
    try:
        rf = best_model.named_steps.get("reg")
        if not hasattr(rf, "feature_importances_"):
            return
        # Las features se expanden con PolynomialFeatures, no aplica aquí
        importances = rf.feature_importances_
        if len(importances) != len(feat_cols):
            return

        idx_sorted = np.argsort(importances)[::-1][:20]
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.barh([feat_cols[i] for i in idx_sorted[::-1]],
                importances[idx_sorted[::-1]],
                color="seagreen", edgecolor="k", lw=0.5)
        ax.set_xlabel("Importancia relativa")
        ax.set_title("Top features – RandomForest")
        ax.grid(axis="x", alpha=0.3)
        plt.tight_layout()
        out_path = out_dir / "07_importancia_features.png"
        fig.savefig(out_path, dpi=DPI_FIG, bbox_inches="tight")
        plt.close(fig)
        print(f"  Guardado: {out_path.name}")
    except Exception:
        pass


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    REP_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print(" Calibración y modelo de estimación de agua (OBJ 3)")
    print("=" * 65)

    # 1. Metadatos
    meta = load_metadata()
    all_scenes = discover_scenes(DATA_DIR)

    ctrl_meta  = meta[meta["tipo"] == "controlado"]
    noctrl_meta = meta[meta["tipo"] == "no_controlado"]

    ctrl_ok = ctrl_meta[ctrl_meta["agua_cc"].notna()]
    if len(ctrl_ok) < 3:
        print(
            f"\n[INCOMPLETO] Solo {len(ctrl_ok)} escenas controladas tienen agua_cc.\n"
            "Completar analysis/metadatos_experimento.csv y volver a ejecutar."
        )
        return

    # 2. LOO-CV para evaluación de modelos
    print("\n--- Validacion cruzada Leave-One-Out ---")
    results_dfs = loocv_by_water_level(ctrl_ok, all_scenes, n_bootstrap=N_BOOTSTRAP)

    if not results_dfs:
        print("[ERROR] No se pudo completar LOO-CV.")
        return

    # 3. Seleccionar mejor modelo
    best_name  = min(results_dfs, key=lambda m: results_dfs[m][1])  # menor RMSE
    best_loocv = results_dfs[best_name]
    print(f"\n[OK] Mejor modelo: {best_name}  (RMSE={best_loocv[1]:.2f} cc)")

    # 4. Guardar métricas LOO-CV
    metrics_rows = []
    for mname, (df_fold, rmse, mae, r2) in results_dfs.items():
        metrics_rows.append({
            "modelo": mname, "RMSE_cc": rmse, "MAE_cc": mae, "R2": r2,
            "n_folds": len(df_fold),
        })
        out_folds = REP_DIR / f"07_loocv_{mname}.csv"
        df_fold.to_csv(out_folds, index=False)
    pd.DataFrame(metrics_rows).to_csv(REP_DIR / "07_calibracion_metricas.csv", index=False)
    print(f"  Metricas guardadas en {REP_DIR / '07_calibracion_metricas.csv'}")

    # 5. Entrenar modelo final en TODOS los datos controlados
    print("\n--- Entrenando modelo final (todos los datos controlados) ---")
    X_full, y_full, _ = build_training_dataset(
        ctrl_ok, all_scenes, n_bootstrap=N_BOOTSTRAP, do_mixup=MIXUP_PAIRS
    )
    final_models = build_models()
    best_model = final_models[best_name]
    best_model.fit(X_full, y_full)

    # Obtener nombres de features usando la primera escena controlada disponible
    feat_cols = []
    for _, row in ctrl_ok.iterrows():
        sid = row["escena"]
        if sid not in all_scenes:
            continue
        try:
            leaf_mask_tmp = load_leaf_mask(sid)
            if not leaf_mask_tmp.any():
                continue
            arrays_tmp = load_scene(all_scenes[sid], normalize=True)
            pix_tmp    = extract_pixel_values(arrays_tmp, leaf_mask_tmp)
            feat_cols  = list(pixel_values_to_stats(pix_tmp).keys())
            break
        except FileNotFoundError:
            continue

    # 6. Predicción en escenas no controladas
    if len(noctrl_meta) > 0:
        print("\n--- Prediccion en escenas no controladas ---")
        pred_df = predict_uncontrolled(
            best_model, feat_cols, noctrl_meta, all_scenes
        )
        if not pred_df.empty:
            pred_df.to_csv(REP_DIR / "07_predicciones_no_controladas.csv", index=False)
            print(pred_df[["escena", "agua_cc_pred", "agua_mm_pred"]].to_string(index=False))
    else:
        pred_df = pd.DataFrame()

    # 7. Visualizaciones
    print("\n--- Generando figuras ---")
    plot_loocv_results(results_dfs, FIG_DIR)
    if not pred_df.empty:
        plot_predictions(pred_df, FIG_DIR)
    plot_feature_importance(best_model, feat_cols, FIG_DIR)

    print("\n[OK] Calibración completada.")


if __name__ == "__main__":
    main()
