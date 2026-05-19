# setup_git.ps1
# Inicializa el repositorio git y sube todo a GitHub
# Ejecutar desde PowerShell en la carpeta Learn_PY:
#   cd "C:\Users\irrit\Documents\Claude\Projects\Learn_PY"
#   .\setup_git.ps1

Set-Location $PSScriptRoot

Write-Host "=== Configurando repositorio git ===" -ForegroundColor Cyan

# 1. Limpiar .git roto si existe
if (Test-Path ".git") {
    Write-Host "Eliminando .git anterior..." -ForegroundColor Yellow
    Remove-Item -Recurse -Force ".git"
}

# 2. Inicializar repo con rama main
git init -b main
git config user.name  "AlejoPed"
git config user.email "irritant0804@gmail.com"

# 3. Agregar todos los archivos y hacer el primer commit
git add .
git status --short

git commit -m "feat: wiki completa Python 5 fases

Fases completadas:
- 01 Python Sólido (5 módulos + notebook)
- 02 Datos & Visualización (numpy, pandas, EDA, matplotlib, plotly, dash + notebook)
- 03 Cómputo Científico (scipy, sympy, simulaciones + notebook)
- 04 Machine Learning (preprocesamiento, supervisado, no supervisado, evaluación, tuning + notebook)
- 05 Deep Learning & IA (pytorch, redes neuronales, CNNs, transformers, HuggingFace + notebook)"

# 4. Configurar remote y subir
git remote add origin https://github.com/AlejoPed/py_vault.git

Write-Host ""
Write-Host "=== Subiendo a GitHub ===" -ForegroundColor Cyan
Write-Host "Se te pedira tu usuario y token de GitHub (no tu contraseña)." -ForegroundColor Yellow
Write-Host "Si no tienes token: https://github.com/settings/tokens/new (scope: repo)" -ForegroundColor Yellow
Write-Host ""

git push -u origin main

Write-Host ""
Write-Host "=== Listo! ===" -ForegroundColor Green
Write-Host "Repo disponible en: https://github.com/AlejoPed/py_vault" -ForegroundColor Green
