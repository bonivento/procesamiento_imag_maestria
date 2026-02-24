"""
Configuración global del proyecto de detección de agua en hojas de banano.

Sensor: DJI P4 Multispectral (FC6360)
Bandas espectrales:
  1 - Blue:     450 ± 16 nm
  2 - Green:    560 ± 16 nm
  3 - Red:      650 ± 16 nm
  4 - RedEdge:  730 ± 16 nm
  5 - NIR:      840 ± 26 nm
"""

from pathlib import Path

# ── Rutas base ──────────────────────────────────────────────────────────────
ROOT_DIR    = Path(r"C:\maestria\ImaDrones")
DATA_DIR    = ROOT_DIR / "DCIM" / "100MEDIA"
OUTPUT_DIR  = ROOT_DIR / "outputs"
FIG_DIR     = OUTPUT_DIR / "figures"
IDX_DIR     = OUTPUT_DIR / "indices"
MASK_DIR    = OUTPUT_DIR / "mascaras"
REP_DIR     = OUTPUT_DIR / "reportes"
DOCS_DIR    = ROOT_DIR / "docs"
ANALYSIS_DIR = ROOT_DIR / "analysis"

# ── Definición de bandas del P4 Multispectral ───────────────────────────────
BANDS = {
    1: {"name": "Blue",     "wavelength_nm": 450, "bandwidth_nm": 16,  "suffix": "1"},
    2: {"name": "Green",    "wavelength_nm": 560, "bandwidth_nm": 16,  "suffix": "2"},
    3: {"name": "Red",      "wavelength_nm": 650, "bandwidth_nm": 16,  "suffix": "3"},
    4: {"name": "RedEdge",  "wavelength_nm": 730, "bandwidth_nm": 16,  "suffix": "4"},
    5: {"name": "NIR",      "wavelength_nm": 840, "bandwidth_nm": 26,  "suffix": "5"},
}

BAND_NAMES = ["Blue", "Green", "Red", "RedEdge", "NIR"]
BAND_COLORS = {
    "Blue":    "#4575b4",
    "Green":   "#91cf60",
    "Red":     "#d73027",
    "RedEdge": "#fc8d59",
    "NIR":     "#7f0000",
}

# ── Parámetros de sensor ─────────────────────────────────────────────────────
SENSOR_BITS      = 16
SENSOR_MAX_DN    = 65535       # Valor digital máximo (2^16 - 1)
IMAGE_WIDTH      = 1600        # píxeles
IMAGE_HEIGHT     = 1300        # píxeles

# ── Parámetros de preprocesamiento ──────────────────────────────────────────
# Rango de reflectancia esperado para vegetación (valores relativos, sin cal. radiométrica)
# Se normalizará cada imagen al percentil 1-99 para evitar saturación
NORM_PERCENTILE_LOW  = 1
NORM_PERCENTILE_HIGH = 99

# ── Parámetros de segmentación de hojas ─────────────────────────────────────
NDVI_THRESHOLD_LEAF      = 0.05  # Umbral mínimo NDVI (piso para umbral adaptativo)
LEAF_MIN_AREA_PX         = 3000  # Área mínima por componente de hoja en píxeles
                                  # (banano >> pasto; aumentado desde 500)
LEAF_MIN_ECCENTRICITY    = 0.20  # Excentricidad mínima (0=círculo, 1=línea);
                                  # filtra manchas circulares de fondo
LEAF_MIN_SOLIDITY        = 0.30  # Solidez mínima (área/convex_hull);
                                  # filtra formas muy irregulares
KMEANS_N_CLUSTERS_LEAF   = 4     # Clusters para discriminación banano vs. fondo
                                  # (se excluye solo el cluster más distante)

# ── Parámetros de detección de agua ─────────────────────────────────────────
N_CLUSTERS           = 3       # K-Means: seco / húmedo / mixto
WATER_PERCENTILE     = 85      # Percentil superior de NDWI para considerar zona húmeda

# ── Índices espectrales a calcular ──────────────────────────────────────────
# Cada índice: (nombre, descripción, referencia, tipo_formulacion)
SPECTRAL_INDICES = [
    # ── Índices de agua ────────────────────────────────────────────────────
    {
        "id": "NDWI",
        "name": "Normalized Difference Water Index",
        "formula_str": "(Green - NIR) / (Green + NIR)",
        "bands": ["Green", "NIR"],
        "reference": "McFeeters (1996), RSE 57:176-182",
        "purpose": "Detección de agua superficial; valores altos = agua",
        "limitation": "Diseñado para cuerpos de agua, no gotas en hoja",
    },
    {
        "id": "NDWI_RE",
        "name": "NDWI modificado con Red Edge",
        "formula_str": "(Green - RedEdge) / (Green + RedEdge)",
        "bands": ["Green", "RedEdge"],
        "reference": "Adaptación propia",
        "purpose": "Variante sensible a cambios en el borde rojo por agua",
        "limitation": "Índice experimental para este sensor",
    },
    {
        "id": "NDVI",
        "name": "Normalized Difference Vegetation Index",
        "formula_str": "(NIR - Red) / (NIR + Red)",
        "bands": ["NIR", "Red"],
        "reference": "Rouse et al. (1974)",
        "purpose": "Vigor vegetal; agua reduce NIR -> NDVI más bajo en zonas húmedas",
        "limitation": "No específico de agua, afectado por LAI y clorofila",
    },
    {
        "id": "NDRE",
        "name": "Normalized Difference Red Edge",
        "formula_str": "(NIR - RedEdge) / (NIR + RedEdge)",
        "bands": ["NIR", "RedEdge"],
        "reference": "Gitelson & Merzlyak (1994)",
        "purpose": "Más sensible al contenido de clorofila/agua que NDVI",
        "limitation": "Mezcla señal de agua y clorofila",
    },
    {
        "id": "GNDVI",
        "name": "Green Normalized Difference Vegetation Index",
        "formula_str": "(NIR - Green) / (NIR + Green)",
        "bands": ["NIR", "Green"],
        "reference": "Gitelson et al. (1996)",
        "purpose": "Más sensible al contenido de clorofila que NDVI",
        "limitation": "Agua afecta NIR, puede detectar indirectamente",
    },
    {
        "id": "CIre",
        "name": "Chlorophyll Index Red Edge",
        "formula_str": "(NIR / RedEdge) - 1",
        "bands": ["NIR", "RedEdge"],
        "reference": "Gitelson et al. (2003)",
        "purpose": "Estimación de clorofila; agua reduce NIR relativo",
        "limitation": "Escala no acotada, sensible a ruido",
    },
    {
        "id": "NIR_G",
        "name": "Ratio NIR/Green",
        "formula_str": "NIR / Green",
        "bands": ["NIR", "Green"],
        "reference": "Índice de ratio simple",
        "purpose": "Agua absorbe NIR; zonas húmedas tienen menor NIR/Green",
        "limitation": "Sin normalización, sensible a iluminación",
    },
    {
        "id": "WI_approx",
        "name": "Water Index aproximado (NIR-Red)",
        "formula_str": "(NIR - Red) / (NIR + Red + Green)",
        "bands": ["NIR", "Red", "Green"],
        "reference": "Adaptado de Palmer et al. (2015)",
        "purpose": "Aprovecha la absorción diferencial de NIR ante agua",
        "limitation": "WBI real requiere 900/970nm, aquí se aproxima con 840nm",
    },
    {
        "id": "SLAVI",
        "name": "Specific Leaf Area Vegetation Index",
        "formula_str": "NIR / (Red + NIR)",
        "bands": ["NIR", "Red"],
        "reference": "Lymburner et al. (2000)",
        "purpose": "Relacionado con contenido de agua en hoja",
        "limitation": "Correlación indirecta con agua foliar",
    },
    {
        "id": "BI",
        "name": "Brightness Index",
        "formula_str": "sqrt((Blue^2 + Green^2 + Red^2) / 3)",
        "bands": ["Blue", "Green", "Red"],
        "reference": "Escobedo et al.",
        "purpose": "Gotas de agua crean reflexión especular -> alta luminosidad",
        "limitation": "No específico de agua, confunde con suelo brillante",
    },
    {
        "id": "NRVI",
        "name": "NIR Reflectance Vegetation Index",
        "formula_str": "(NIR - Red) / Red",
        "bands": ["NIR", "Red"],
        "reference": "Baret & Guyot (1991)",
        "purpose": "Variante de NDVI más sensible en vegetación densa",
        "limitation": "Sin normalización, escala variable",
    },
    {
        "id": "LSWI_approx",
        "name": "Land Surface Water Index (aproximado)",
        "formula_str": "(NIR - RedEdge) / (NIR + RedEdge)",
        "bands": ["NIR", "RedEdge"],
        "reference": "Xiao et al. (2004) - adaptado; original usa SWIR",
        "purpose": "LSWI real usa SWIR (1640nm). Esta aproximación explora "
                   "sensibilidad del RE en lugar de SWIR",
        "limitation": "Sin SWIR, la sensibilidad al agua es muy reducida",
    },
    {
        "id": "MNDWI_RE",
        "name": "Modified NDWI con Red Edge",
        "formula_str": "(Green - NIR) / (Green + NIR + RedEdge)",
        "bands": ["Green", "NIR", "RedEdge"],
        "reference": "Xu (2006) modificado",
        "purpose": "Incorpora RE para mejorar discriminación agua/vegetación",
        "limitation": "Experimental para este dataset",
    },
    {
        "id": "SPEC_CONTRAST",
        "name": "Contraste Especular Blue-NIR",
        "formula_str": "Blue - NIR",
        "bands": ["Blue", "NIR"],
        "reference": "Índice propuesto",
        "purpose": "Agua en especular: alta Blue, baja NIR. Gotas brillantes "
                   "tienen alto Blue y NIR similar; agua absorbe NIR",
        "limitation": "Altamente dependiente de geometría solar/sensor",
    },
]

# ── Parámetros de calibración del modelo de agua (módulo 07) ────────────────
# Índices usados como features de entrada al modelo de regresión.
# Basados en el ranking JM del módulo 05 (top-5 por separabilidad).
CALIBRATION_INDICES = ["NIR_G", "NDWI", "GNDVI", "MNDWI_RE", "BI"]

# GSD (Ground Sample Distance) en cm/píxel.
# Ajustar según la altura de vuelo del dron para la sesión experimental.
# Ejemplo: P4 Multispectral a 15 m → GSD ≈ 1.9 cm/px
#          P4 Multispectral a 25 m → GSD ≈ 3.2 cm/px
GSD_CM_PX = 2.0   # cm por píxel (AJUSTAR según altura de vuelo real)

# Augmentación: número de muestras bootstrap por escena
N_BOOTSTRAP = 300

# Augmentación: aplicar Mixup entre pares de escenas
MIXUP_PAIRS = True

# ── Configuración de visualización ──────────────────────────────────────────
DPI_FIG    = 150
CMAP_INDEX = "RdYlGn"    # colormap para índices de vegetación
CMAP_WATER = "Blues"     # colormap para índices de agua
CMAP_MASK  = "Greens"    # colormap para máscaras

# ── Número máximo de escenas a procesar (None = todas) ──────────────────────
MAX_SCENES = None   # Cambiar a un entero (p.ej. 5) para pruebas rápidas
