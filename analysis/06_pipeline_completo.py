"""
Script 06 – Pipeline Completo de Análisis
==========================================
Ejecuta los scripts 01 al 05 en secuencia, generando todos los resultados.

Uso (desde C:\\maestria\\ImaDrones):
    python analysis/06_pipeline_completo.py

Opciones (editar en analysis/config.py):
    MAX_SCENES = None    → procesar todas las escenas
    MAX_SCENES = 5       → procesar solo las primeras 5 (para pruebas)
"""

import sys
import time
import importlib.util
from pathlib import Path

# Asegurar que el directorio raíz esté en el path
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))


def import_numbered_script(script_path: Path):
    """Importa un módulo Python desde un archivo con nombre numérico."""
    spec = importlib.util.spec_from_file_location("_module", script_path)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_step(name: str, script_path: Path) -> float:
    """Ejecuta un paso del pipeline con temporización."""
    print(f"\n{'='*60}")
    print(f" PASO: {name}")
    print(f"{'='*60}")
    t0 = time.time()
    mod = import_numbered_script(script_path)
    mod.main()
    elapsed = time.time() - t0
    print(f"\n[OK] {name} completado en {elapsed:.1f}s")
    return elapsed


def main():
    analysis_dir = Path(__file__).parent

    steps = [
        ("01 – Exploración y EDA",                analysis_dir / "01_exploracion.py"),
        ("02 – Cálculo de índices espectrales",    analysis_dir / "02_indices_espectrales.py"),
        ("03 – Segmentación de hojas de banano",   analysis_dir / "03_segmentacion_hojas.py"),
        ("04 – Detección de agua",                 analysis_dir / "04_deteccion_agua.py"),
        ("05 – Validación y métricas",             analysis_dir / "05_validacion.py"),
    ]

    print("=" * 60)
    print(" PIPELINE COMPLETO – Detección de agua en hojas de banano")
    print(" Sensor: DJI P4 Multispectral (FC6360)")
    print(f" Directorio raíz: {ROOT}")
    print("=" * 60)

    t_total = time.time()
    timings = {}

    for name, script_path in steps:
        if not script_path.exists():
            print(f"\n[!] Script no encontrado: {script_path}")
            continue
        timings[name] = run_step(name, script_path)

    elapsed_total = time.time() - t_total

    print("\n" + "=" * 60)
    print(" RESUMEN DE TIEMPOS")
    print("=" * 60)
    for step, t in timings.items():
        print(f"  {step:42s}: {t:6.1f}s")
    print(f"  {'TOTAL':42s}: {elapsed_total:6.1f}s")
    print("=" * 60)

    print("\n[OK] Pipeline completado exitosamente.")
    print("\nResultados en:")
    print(f"  {ROOT / 'outputs' / 'figures'}\\  - visualizaciones (.png)")
    print(f"  {ROOT / 'outputs' / 'indices'}\\  - indices espectrales (.tif)")
    print(f"  {ROOT / 'outputs' / 'mascaras'}\\ - mascaras de hoja y agua (.tif)")
    print(f"  {ROOT / 'outputs' / 'reportes'}\\ - estadisticas y reportes (.csv, .txt)")


if __name__ == "__main__":
    main()
