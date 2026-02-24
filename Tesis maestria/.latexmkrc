# .latexmkrc — Configuración de latexmk para este proyecto
# Usa XeLaTeX (requerido por el paquete fontspec)

$pdf_mode = 5;                          # 5 = xelatex → PDF
$xelatex  = 'xelatex -synctex=1 -interaction=nonstopmode -file-line-error %O %S';
$biber    = 'biber %O %S';              # backend de biblatex
$bibtex_use = 2;                        # ejecutar biber si hace falta
