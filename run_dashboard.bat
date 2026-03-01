@echo off
REM Batch script to run Streamlit dashboard on Windows
REM Usage: run_dashboard.bat

echo Starting Urban Environmental Intelligence Dashboard...
echo ==================================================

REM Change to script directory
cd /d "%~dp0"

REM Check if Python is available
python --version >nul 2>&1
if errorlevel 1 (
    echo Error: Python is not installed or not in PATH
    pause
    exit /b 1
)

REM Check if dashboard.py exists
if not exist "dashboard.py" (
    echo Error: dashboard.py not found in current directory
    pause
    exit /b 1
)

REM Run Streamlit
echo Launching Streamlit dashboard...
echo The dashboard will open in your browser at http://localhost:8501
echo.
echo Press Ctrl+C to stop the server
echo.

python -m streamlit run dashboard.py

pause

