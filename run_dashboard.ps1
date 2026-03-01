# PowerShell script to run Streamlit dashboard
# Usage: .\run_dashboard.ps1

Write-Host "Starting Urban Environmental Intelligence Dashboard..." -ForegroundColor Green
Write-Host "==================================================" -ForegroundColor Green
Write-Host ""

# Change to script directory
Set-Location $PSScriptRoot

# Check if Python is available
try {
    $pythonVersion = python --version 2>&1
    Write-Host "Python found: $pythonVersion" -ForegroundColor Cyan
} catch {
    Write-Host "Error: Python is not installed or not in PATH" -ForegroundColor Red
    exit 1
}

# Check if dashboard.py exists
if (-not (Test-Path "dashboard.py")) {
    Write-Host "Error: dashboard.py not found in current directory" -ForegroundColor Red
    exit 1
}

# Run Streamlit
Write-Host ""
Write-Host "Launching Streamlit dashboard..." -ForegroundColor Yellow
Write-Host "The dashboard will open in your browser at http://localhost:8501" -ForegroundColor Cyan
Write-Host ""
Write-Host "Press Ctrl+C to stop the server" -ForegroundColor Yellow
Write-Host ""

python -m streamlit run dashboard.py

