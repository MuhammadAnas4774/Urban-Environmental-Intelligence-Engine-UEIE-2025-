#!/bin/bash
# Bash script to run Streamlit dashboard
# Usage: ./run_dashboard.sh

echo "Starting Urban Environmental Intelligence Dashboard..."
echo "=================================================="

# Change to script directory
cd "$(dirname "$0")"

# Check if Python is available
if ! command -v python &> /dev/null; then
    echo "Error: Python is not installed or not in PATH"
    exit 1
fi

# Check if dashboard.py exists
if [ ! -f "dashboard.py" ]; then
    echo "Error: dashboard.py not found in current directory"
    exit 1
fi

# Run Streamlit
echo "Launching Streamlit dashboard..."
echo "The dashboard will open in your browser at http://localhost:8501"
echo ""
echo "Press Ctrl+C to stop the server"
echo ""

python -m streamlit run dashboard.py

