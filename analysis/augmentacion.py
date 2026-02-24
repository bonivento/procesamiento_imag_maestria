"""
Módulo de Data Augmentation para calibración con datos escasos
=============================================================
Técnicas implementadas para aumentar el conjunto de entrenamiento
cuando se dispone de pocas escenas con etiquetas de agua conocidas.

Contexto del problema:
    - N escenas controladas (N pequeño, e.g. ~30-40)
    - Cada escena = un vector de características espectrales + etiqueta agua_cc
    - Objetivo: generar más pares (features, label) estadísticamente válidos

Técnicas:

1. Bootstrap resampling de píxeles de hoja
   Justificación: las estadísticas agregadas (media, std, percentiles) de una
   muestra de píxeles son estimaciones de la distribución real de la hoja.
   Remuestrear con reemplazo crea múltiples estimaciones igualmente válidas.
   Referencia: Efron & Tibshirani (1993), "An Introduction to the Bootstrap".

2. Mixup espectral entre escenas de distinto nivel de agua
   Justificación: interpolación lineal convexa de features y etiquetas crea
   samples en niveles de agua no medidos directamente.
   Referencia: Zhang et al. (2018), "mixup: Beyond Empirical Risk Minimization".

3. Ruido espectral gaussiano
   Justificación: simula la variabilidad del sensor (ruido radiométrico) y
   variaciones de iluminación menores entre tomas.
   Sigma = 1% del rango de cada feature (conservador).

4. Augmentación geométrica de parches
   Justificación: un parche de imagen con sus 8 variantes (4 rotaciones ×
   2 volteos) es espectralmente idéntico → 8× datos para modelos basados
   en imagen o CNN. No altera los valores espectrales.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import List, Tuple, Dict, Optional


# ── 1. Bootstrap resampling ───────────────────────────────────────────────────

def bootstrap_features(
    pixel_values: Dict[str, np.ndarray],
    n_bootstrap: int = 300,
    sample_frac: float = 0.70,
    random_seed: int = 42,
) -> pd.DataFrame:
    """
    Genera n_bootstrap vectores de características por remuestreo con reemplazo
    de los píxeles de hoja de una escena.

    Parameters
    ----------
    pixel_values : dict  {index_name: 1D array de valores dentro de la máscara}
    n_bootstrap  : número de muestras a generar por escena
    sample_frac  : fracción de píxeles a incluir en cada muestra (0.7 = 70%)
    random_seed  : semilla para reproducibilidad

    Returns
    -------
    DataFrame con columnas: <índice>_mean, <índice>_std, <índice>_p25,
                            <índice>_p50, <índice>_p75
    Una fila por muestra bootstrap.
    """
    rng = np.random.default_rng(random_seed)
    n_pixels = next(iter(pixel_values.values())).size

    if n_pixels < 10:
        return pd.DataFrame()

    n_sample = max(10, int(n_pixels * sample_frac))
    rows = []

    for _ in range(n_bootstrap):
        idx = rng.integers(0, n_pixels, size=n_sample)  # con reemplazo
        row = {}
        for name, vals in pixel_values.items():
            s = vals[idx]
            row[f"{name}_mean"] = float(np.mean(s))
            row[f"{name}_std"]  = float(np.std(s))
            row[f"{name}_p25"]  = float(np.percentile(s, 25))
            row[f"{name}_p50"]  = float(np.percentile(s, 50))
            row[f"{name}_p75"]  = float(np.percentile(s, 75))
        rows.append(row)

    return pd.DataFrame(rows)


# ── 2. Mixup espectral ────────────────────────────────────────────────────────

def mixup_scenes(
    feats_a: pd.DataFrame,
    feats_b: pd.DataFrame,
    label_a: float,
    label_b: float,
    n_mixups: int = 100,
    alpha: float = 2.0,
    random_seed: int = 42,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """
    Interpolación lineal convexa (Mixup) entre dos escenas de diferente
    nivel de agua para crear muestras en niveles intermedios.

        features_mix = λ·feats_a + (1-λ)·feats_b
        label_mix    = λ·label_a + (1-λ)·label_b
        λ ~ Beta(alpha, alpha)  →  concentrado en 0.5 con alpha=2

    Parameters
    ----------
    feats_a, feats_b : DataFrames de features (una fila = una muestra)
    label_a, label_b : etiquetas de agua (cc) para cada escena
    n_mixups         : número de muestras mixup a generar
    alpha            : parámetro Beta (2.0 = λ concentrado cerca de 0.5)

    Returns
    -------
    (DataFrame de features mixup, array de etiquetas mixup)
    """
    rng = np.random.default_rng(random_seed)

    # Muestrear filas aleatorias de cada DataFrame
    rows_a = feats_a.sample(n=n_mixups, replace=True, random_state=random_seed).values
    rows_b = feats_b.sample(n=n_mixups, replace=True, random_state=random_seed + 1).values

    lambdas = rng.beta(alpha, alpha, size=n_mixups)[:, np.newaxis]

    mixed_feats  = lambdas * rows_a + (1 - lambdas) * rows_b
    mixed_labels = lambdas.ravel() * label_a + (1 - lambdas.ravel()) * label_b

    df_mixed = pd.DataFrame(mixed_feats, columns=feats_a.columns)
    return df_mixed, mixed_labels


# ── 3. Ruido espectral gaussiano ──────────────────────────────────────────────

def add_spectral_noise(
    features_df: pd.DataFrame,
    noise_frac: float = 0.01,
    n_copies: int = 3,
    random_seed: int = 42,
) -> pd.DataFrame:
    """
    Genera copias perturbadas de un DataFrame de features añadiendo ruido
    gaussiano con σ = noise_frac × std_de_cada_feature.

    Simula variabilidad del sensor, ligeros cambios de iluminación y
    diferencias de ángulo solar entre tomas.

    Parameters
    ----------
    features_df : DataFrame original de features
    noise_frac  : fracción del std de cada columna usada como σ del ruido
    n_copies    : cuántas versiones ruidosas generar por fila original

    Returns
    -------
    DataFrame concatenado: original + n_copies versiones perturbadas
    """
    rng = np.random.default_rng(random_seed)
    sigma = features_df.std(axis=0) * noise_frac

    noisy_copies = [features_df]
    for i in range(n_copies):
        noise = rng.normal(0, sigma.values, size=features_df.shape)
        noisy_copies.append(
            pd.DataFrame(features_df.values + noise,
                         columns=features_df.columns)
        )

    return pd.concat(noisy_copies, ignore_index=True)


# ── 4. Augmentación geométrica de parches ─────────────────────────────────────

def geometric_augment_patch(patch: np.ndarray) -> List[np.ndarray]:
    """
    Genera las 8 variantes geométricas de un parche multiespectral:
    4 rotaciones (0°, 90°, 180°, 270°) × 2 volteos (original, horizontal).

    El orden de ejes del parche debe ser (H, W, Bandas).
    Los valores espectrales se preservan exactamente.

    Parameters
    ----------
    patch : np.ndarray (H, W, B) – parche de imagen multiespectral

    Returns
    -------
    list de 8 arrays (H, W, B), incluyendo el original
    """
    variants = []
    for k in range(4):  # rotaciones 0°, 90°, 180°, 270°
        rotated = np.rot90(patch, k=k, axes=(0, 1))
        variants.append(rotated)
        variants.append(np.flip(rotated, axis=1))  # volteo horizontal
    return variants


def extract_patches(
    band_stack: np.ndarray,
    leaf_mask: np.ndarray,
    patch_size: int = 32,
    min_leaf_frac: float = 0.50,
    n_patches: Optional[int] = None,
    random_seed: int = 42,
) -> List[np.ndarray]:
    """
    Extrae parches de tamaño patch_size×patch_size de las zonas de hoja.

    Solo retiene parches donde al menos min_leaf_frac de los píxeles son hoja.
    Aplica augmentación geométrica (8 variantes) a cada parche.

    Parameters
    ----------
    band_stack    : (B, H, W) array de bandas espectrales normalizadas
    leaf_mask     : (H, W) bool mask de hoja
    patch_size    : lado del parche en píxeles
    min_leaf_frac : fracción mínima de píxeles de hoja en el parche
    n_patches     : número máximo de parches (None = todos los válidos)

    Returns
    -------
    lista de arrays (patch_size, patch_size, B) ya augmentados
    """
    rng = np.random.default_rng(random_seed)
    B, H, W = band_stack.shape
    half = patch_size // 2

    # Posiciones centrales válidas (suficientemente lejos del borde)
    ys, xs = np.where(leaf_mask)
    valid = (ys >= half) & (ys < H - half) & (xs >= half) & (xs < W - half)
    ys, xs = ys[valid], xs[valid]

    if len(ys) == 0:
        return []

    # Mezclar aleatoriamente
    order = rng.permutation(len(ys))
    ys, xs = ys[order], xs[order]

    patches = []
    seen_centers = set()

    for y, x in zip(ys, xs):
        # Submuestra de centros para evitar parches casi idénticos
        cy, cx = y // (patch_size // 2), x // (patch_size // 2)
        if (cy, cx) in seen_centers:
            continue
        seen_centers.add((cy, cx))

        patch_bands = band_stack[:, y - half:y + half, x - half:x + half]
        patch_mask  = leaf_mask[y - half:y + half, x - half:x + half]

        if patch_mask.mean() < min_leaf_frac:
            continue

        # (H, W, B) para augmentación geométrica
        patch_hwb = np.moveaxis(patch_bands, 0, -1)
        patches.extend(geometric_augment_patch(patch_hwb))

        if n_patches and len(patches) >= n_patches:
            break

    return patches[:n_patches] if n_patches else patches


# ── Pipeline completo de augmentación ────────────────────────────────────────

def augment_scene_features(
    pixel_values: Dict[str, np.ndarray],
    water_cc: float,
    n_bootstrap: int = 300,
    n_noise_copies: int = 2,
    noise_frac: float = 0.01,
    random_seed: int = 42,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """
    Pipeline completo de augmentación para UNA escena:
        1. Bootstrap resampling (n_bootstrap muestras)
        2. Ruido espectral gaussiano (n_noise_copies copias del bootstrap)

    Returns
    -------
    (DataFrame de features augmentadas, array de etiquetas)
    """
    # Paso 1: Bootstrap
    df_boot = bootstrap_features(
        pixel_values, n_bootstrap=n_bootstrap, random_seed=random_seed
    )
    if df_boot.empty:
        return df_boot, np.array([])

    # Paso 2: Ruido espectral
    df_aug = add_spectral_noise(
        df_boot, noise_frac=noise_frac, n_copies=n_noise_copies,
        random_seed=random_seed + 1
    )

    labels = np.full(len(df_aug), water_cc, dtype=np.float32)
    return df_aug, labels
