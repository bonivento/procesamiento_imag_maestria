# Metodología Científica: Detección de Agua en Hojas de Banano
## Sensor DJI P4 Multispectral – Análisis Multiespectral

---

## 1. Descripción del Sensor

| Parámetro | Valor |
|-----------|-------|
| Modelo | DJI Phantom 4 Multispectral (FC6360) |
| Resolución | 1600 × 1300 píxeles |
| Profundidad de bit | 16 bits (uint16, rango 0–65535) |
| Formato | GeoTIFF monocanal por banda |

### Bandas espectrales

| N° | Nombre | Longitud de onda central | Ancho de banda FWHM |
|----|--------|--------------------------|---------------------|
| 1  | Blue   | 450 nm | ±16 nm |
| 2  | Green  | 560 nm | ±16 nm |
| 3  | Red    | 650 nm | ±16 nm |
| 4  | Red Edge | 730 nm | ±16 nm |
| 5  | NIR    | 840 nm | ±26 nm |

---

## 2. Limitaciones Fundamentales del P4 para Detección de Agua

El agua líquida posee fuertes bandas de absorción específicas que quedan **fuera del rango espectral del P4 Multispectral**:

| Banda de absorción H₂O | Nm | Disponible en P4 |
|------------------------|-----|-----------------|
| Banda 970 nm (NIR) | 970 | ❌ (el P4 llega hasta ~866 nm) |
| Banda 1200 nm (SWIR) | 1200 | ❌ |
| Banda 1450 nm (SWIR) | 1450 | ❌ |
| Banda 1940 nm (SWIR) | 1940 | ❌ |

**Consecuencia crítica:** No es posible realizar una detección directa de agua líquida basada en sus firmas de absorción características. La detección debe basarse en efectos **secundarios e indirectos** del agua sobre la respuesta espectral de la hoja.

### 2.1 Efectos indirectos aprovechables

#### A. Absorción débil en NIR (~840 nm)
El agua tiene una absorción modesta pero real alrededor de 840 nm (borde de la banda de absorción de 970 nm). Una hoja mojada presentará una **reflectancia NIR ligeramente reducida** respecto a una hoja seca, lo que:
- Reduce el NDVI = (NIR - Red) / (NIR + Red)
- Aumenta el NDWI = (Green - NIR) / (Green + NIR)
- Reduce el NDRE = (NIR - RedEdge) / (NIR + RedEdge)

#### B. Reflexión especular (gotas como lentes convexas)
Las gotas de agua actúan como **lentes convexas** que reflejan especularmente la luz solar. Este efecto produce:
- Alta reflectancia en todas las bandas visibles (Blue, Green, Red)
- **Brightness Index (BI)** elevado en zonas con gotas
- El efecto es fuertemente dependiente de la geometría de iluminación/observación

#### C. Modificación de la firma espectral foliar
El agua sobre la hoja modifica el camino óptico de la luz:
- Reduce la dispersión interna (scattering) de la estructura celular
- Puede incrementar la absorción de clorofila al cambiar el índice de refracción superficial
- Altera el balance entre reflexión especular y difusa

#### D. Índice de Refracción
El agua (n ≈ 1.33) tiene un índice de refracción diferente al aire (n = 1.0) y a la cutícula foliar (n ≈ 1.4). Esto cambia la proporción de luz reflectada en la interfaz hoja-agua-aire.

---

## 3. Índices Espectrales Evaluados

Se evaluaron 14 índices espectrales, categorizados según su base teórica:

### 3.1 Índices primarios de agua

| Índice | Fórmula | Referencia | Justificación |
|--------|---------|-----------|--------------|
| NDWI | (G - NIR) / (G + NIR) | McFeeters (1996) | Cuerpos de agua, pero aplicable a gotas con absorción NIR |
| NDWI_RE | (G - RE) / (G + RE) | Este estudio | Variante con Red Edge para mayor sensibilidad |
| MNDWI_RE | (G - NIR) / (G + NIR + RE) | Xu (2006) mod. | Mejora discriminación agua/vegetación |
| WI_approx | (NIR - R) / (NIR + R + G) | Palmer (2015) mod. | Aproximación sin SWIR |
| LSWI_approx | (NIR - RE) / (NIR + RE) | Xiao et al. (2004) mod. | LSWI real usa SWIR; aquí se aproxima con RE |

### 3.2 Índices de reflexión especular

| Índice | Fórmula | Justificación |
|--------|---------|--------------|
| BI | √((B² + G² + R²) / 3) | Altos valores en reflexión especular de gotas |
| SPEC_CONTRAST | B - NIR | Agua especular: alta en azul, absorbe NIR |

### 3.3 Índices de vegetación (afectados por agua)

| Índice | Fórmula | Referencia | Efecto del agua |
|--------|---------|-----------|----------------|
| NDVI | (NIR - R) / (NIR + R) | Rouse et al. (1974) | Agua reduce NIR → NDVI menor |
| NDRE | (NIR - RE) / (NIR + RE) | Gitelson & Merzlyak (1994) | Más sensible que NDVI |
| GNDVI | (NIR - G) / (NIR + G) | Gitelson et al. (1996) | Sensible a clorofila y agua |
| CIre | (NIR / RE) - 1 | Gitelson et al. (2003) | Modificado por contenido hídrico |
| NIR_G | NIR / G | Ratio simple | Agua reduce NIR/G ratio |
| SLAVI | NIR / (R + NIR) | Lymburner (2000) | Relacionado con agua foliar |
| NRVI | (NIR - R) / R | Baret & Guyot (1991) | Variante NDVI sin normalizar |

---

## 4. Pipeline de Procesamiento

```
Imágenes TIF (5 bandas) → Normalización → Cálculo de índices
                                    ↓
                          Segmentación de hojas
                          (NDVI + NDRE + K-Means + morfología)
                                    ↓
                       Detección de agua (dentro de máscara)
                       ├── Método 1: Umbral percentil por índice
                       ├── Método 2: K-Means multivariado (k=3)
                       └── Combinación por votación (≥3 de 7 métodos)
                                    ↓
                              Validación
                       ├── Jeffries-Matusita (separabilidad)
                       ├── Kolmogorov-Smirnov (significancia)
                       ├── Silhouette Score (coherencia)
                       ├── Davies-Bouldin (compactación)
                       └── Bimodalidad Freeman-Dale
```

### 4.1 Normalización de bandas

Las imágenes del P4 se guardan como DN crudos (uint16). Sin calibración radiométrica absoluta (paneles reflectantes), se usa normalización relativa por percentiles [p1, p99] para cada banda:

```
R_norm = clip((DN - p1) / (p99 - p1), 0, 1)
```

Esta normalización reduce el efecto de píxeles saturados y ruido extremo, preservando la variabilidad relativa intra-imagen.

### 4.2 Segmentación de hojas

Pipeline de tres etapas:

1. **Umbral NDVI + NDRE**: NDVI > 0.05 AND NDRE > 0 → vegetación activa
2. **Morfología**: apertura (disk=3), relleno de huecos, eliminación de componentes < 500 px
3. **K-Means (k=3)** sobre {NDVI, NDRE, NIR, Green}: identifica clúster de mayor NDVI como "hoja"

### 4.3 Detección de agua

Dentro de la máscara de hojas:

1. **Umbral adaptativo** (percentil 85) aplicado a cada índice candidato:
   - Indices de agua (NDWI, BI, etc.): umbral superior
   - NDVI: umbral inferior (agua reduce NDVI)

2. **K-Means multivariado** (k=3) sobre {NDWI, BI, NDVI, SPEC_CONTRAST, NDWI_RE}

3. **Votación (≥3/7)**: un píxel se clasifica como "agua" si ≥3 métodos lo detectan

### 4.4 Validación sin Ground Truth

#### Métricas de separabilidad

**Jeffries-Matusita (JM)** [0, 2]:
```
JM = 2 · (1 - exp(-B))
```
donde B es la distancia de Bhattacharyya:
```
B = 0.25 · ln(0.5 · (σ₁²/σ₂² + σ₂²/σ₁² + 2)) + 0.25 · (μ₁-μ₂)² / (σ₁²+σ₂²)
```
- JM ≥ 1.8: excelente separabilidad
- JM ≥ 1.0: buena separabilidad
- JM ≥ 0.555: separabilidad mínima aceptable
- JM < 0.555: clases inseparables

**Kolmogorov-Smirnov (KS)**:
Prueba no paramétrica de diferencia entre distribuciones (agua vs. seco).
p-valor < 0.05 indica diferencia estadísticamente significativa.

#### Métricas de coherencia de clústeres

- **Silhouette Score** [-1, 1]: mide cuán bien cada píxel está asignado a su clúster
- **Davies-Bouldin Score** [0, ∞]: menor = mejor separación intra/inter-clúster

#### Bimodalidad

**Coeficiente de bimodalidad Freeman-Dale (BC)**:
```
BC = (γ² + 1) / (κ + 3·(n-1)² / ((n-2)·(n-3)))
```
donde γ = skewness, κ = kurtosis (sin estandarizar)
- BC > 0.555: distribución bimodal (indica dos poblaciones: agua/seco)

---

## 5. Hipótesis de Trabajo

**H₁**: Las gotas de agua sobre hojas de banano generan patrones de reflectancia detectables con el P4 Multispectral, principalmente mediante:
- Incremento del NDWI (absorción NIR en 840 nm)
- Incremento del Brightness Index (reflexión especular)
- Reducción local del NDVI

**H₀**: Las diferencias espectrales entre zonas húmedas y secas son estadísticamente indistinguibles con las bandas disponibles del P4.

---

## 6. Limitaciones del Estudio

1. **Ausencia de calibración radiométrica absoluta**: Sin paneles de referencia, los valores son reflectancias relativas, no absolutas.

2. **Sin ground truth espacial**: La validación es estadística (separabilidad), no de exactitud posicional.

3. **Efecto de la geometría solar**: La reflexión especular de las gotas varía enormemente según el ángulo solar y el ángulo de visión del sensor.

4. **Resolución espacial**: A alturas típicas de vuelo (30-50 m), la resolución es ~2-4 cm/px. Gotas individuales (<1 cm) quedan sub-resolución; solo efectos de área mojada son detectables.

5. **Mezcla espectral**: Cada píxel puede mezclar reflectancia de hoja seca, agua y sombra.

6. **Variabilidad inter-escena**: Diferencias de iluminación entre escenas afectan la comparabilidad de los índices.

---

## 7. Referencias

- Gitelson, A.A. & Merzlyak, M.N. (1994). *Spectral reflectance changes associated with autumn senescence of Aesculus hippocastanum L. and Acer platanoides L. leaves*. J. Plant Physiol., 143, 286–292.
- Gitelson, A.A. et al. (2003). *Relationships between leaf chlorophyll content and spectral reflectance*. Remote Sens. Environ., 85, 271–280.
- McFeeters, S.K. (1996). *The use of normalized difference water index (NDWI) in the delineation of open water features*. Int. J. Remote Sens., 17(7), 1425–1432.
- Palmer, S.C.J. et al. (2015). *Optical detection of harmful algal blooms in surface waters using MERIS products*. Sci. Total Environ., 524–525, 389–400.
- Rouse, J.W. et al. (1974). *Monitoring vegetation systems in the Great Plains with ERTS*. NASA SP-351.
- Xiao, X. et al. (2004). *Mapping paddy rice agriculture in southern China using multi-temporal MODIS images*. Remote Sens. Environ., 95(4), 480–492.
- Xu, H. (2006). *Modification of normalised difference water index (NDWI) to enhance open water features in remotely sensed imagery*. Int. J. Remote Sens., 27(14), 3025–3033.
- Freeman, J.B. & Dale, R. (2013). *Assessing bimodality to detect the presence of a dual cognitive process*. Behav. Res. Methods, 45, 83–97.
- Lymburner, L. et al. (2000). *Estimation of canopy-average surface-specific leaf area using Landsat TM data*. Photogramm. Eng. Remote Sens., 66(2), 183–191.

---

*Documento generado como parte del análisis de tesis de maestría.*
*Dataset: DJI P4 Multispectral, FC6360, v01.17.2029*
*Fecha de captura: 2026-02-17*
