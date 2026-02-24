# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Proyecto

Análisis multispectral de hojas de banano para detección de agua superficial usando imágenes del sensor DJI P4 Multispectral (5 bandas: Blue 450nm, Green 560nm, Red 650nm, RedEdge 730nm, NIR 840nm). Las imágenes NO tienen calibración radiométrica absoluta.

## Comandos principales

```bash
# Ejecutar el pipeline completo (pasos 01–05 en secuencia)
python analysis/06_pipeline_completo.py

# Ejecutar un paso individual
python analysis/01_exploracion.py
python analysis/02_indices_espectrales.py
python analysis/03_segmentacion_hojas.py
python analysis/04_deteccion_agua.py
python analysis/05_validacion.py

# Instalar dependencias
pip install -r requirements.txt
```

Todos los scripts deben ejecutarse desde `C:\maestria\ImaDrones\` como directorio de trabajo.

## Arquitectura del pipeline

```
config.py ──► utils.py ──► 01 → 02 → 03 → 04 → 05
                                              ↑
                                      06_pipeline_completo.py
                                      (orquestador con importlib)
```

- [analysis/config.py](analysis/config.py) – Rutas absolutas, especificación del sensor, 14 índices espectrales, parámetros de segmentación y detección.
- [analysis/utils.py](analysis/utils.py) – `discover_scenes()`, `load_scene()`, `compute_index()`, `compute_all_indices()`, `separation_index()` (JM), `save_index_tif()`.
- [analysis/06_pipeline_completo.py](analysis/06_pipeline_completo.py) – Importa módulos numerados vía `importlib.util` (obligatorio por el prefijo numérico en los nombres de archivo).

## Nomenclatura de datos

- Imágenes raw: `DCIM/100MEDIA/DJI_XXYY.TIF` donde `XX` = escena (001–044), `YY` = banda (1–5).
- Índices calculados: `outputs/indices/<scene_id>/<NOMBRE_INDICE>.tif`
- Máscaras: `outputs/mascaras/<scene_id>/mascara_hojas.tif` y `mascara_agua.tif`

## Índices espectrales implementados (14)

Definidos en `config.py → INDICES`. Los cinco con mayor separabilidad Jeffries-Matusita (JM) son:

| Índice | Fórmula | JM |
|--------|---------|-----|
| NIR_G | NIR/Green | 1.236 |
| NDWI | (G−NIR)/(G+NIR) | 1.227 |
| GNDVI | (NIR−G)/(NIR+G) | 1.227 |
| MNDWI_RE | (G−NIR)/(G+NIR+RE) | 1.146 |
| BI | √((R²+G²+NIR²)/3) | 1.063 |

## Segmentación de hojas (módulo 03)

Pipeline de 4 etapas: umbral NDVI+NDRE → apertura morfológica (disco=3) → K-Means k=3 sobre {NDVI, NDRE, NIR, Green} → cierre morfológico (disco=5). Mínimo 500 px por componente.

## Detección de agua (módulo 04)

Tres métodos combinados por votación (≥3 de 7 acuerdos):
1. Umbral por percentil 85 sobre 6 índices hídricos.
2. K-Means k=3 sobre {NDWI, BI, NDVI, SPEC_CONTRAST, NDWI_RE}.
3. Votación ensemble final.

**Limitación fundamental**: Sin bandas SWIR (>1300 nm), la detección es indirecta (reflexión especular, débil absorción NIR a 840 nm, cambio en ratio NIR/Green).

## Métricas de validación (sin ground truth)

- **JM** ∈ [0, 2]: ≥1.8 excelente, ≥1.0 bueno, ≥0.555 aceptable.
- **KS test**: separabilidad estadística (p-value).
- **Bimodalidad Freeman-Dale (BC)**: BC > 0.555 → distribución bimodal.
- **Silhouette / Davies-Bouldin**: coherencia de clusters.

## Convenciones de código

- Divisiones seguras: se usa `epsilon = 1e-8` para evitar división por cero en todos los índices.
- Normalización por percentiles `[p1, p99]` en `load_scene()` y para visualización `[p2, p98]`.
- Los arrays de índices se recortan (clip) antes de guardar TIF para evitar valores divergentes en índices de razón.
- Salidas: PNG en `outputs/figures/`, GeoTIFF en `outputs/indices/` y `outputs/mascaras/`, CSV/TXT en `outputs/reportes/`.
