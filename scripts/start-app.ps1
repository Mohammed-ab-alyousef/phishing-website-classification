$ErrorActionPreference='Stop'
$repoRoot=Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $repoRoot
& "$repoRoot/.venv/Scripts/python.exe" -m streamlit run app/streamlit_app.py --server.address 127.0.0.1 --server.port 8501
