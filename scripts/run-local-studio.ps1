$ErrorActionPreference = "Stop"

$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$BackendPython = Join-Path $ProjectRoot ".studio\runtime\venv\Scripts\python.exe"
$StudioRoot = Join-Path $ProjectRoot ".studio"
$FrontendDistIndex = Join-Path $ProjectRoot "dist\index.html"
$LauncherPidFile = Join-Path $StudioRoot "state\studio-launcher.pid"

if (-not (Test-Path $BackendPython)) {
  throw "Local backend runtime not found. Run scripts/bootstrap-local-runtime.ps1 first."
}

if (-not (Test-Path $FrontendDistIndex)) {
  throw "Frontend build was not found. Run scripts/bootstrap-local-runtime.ps1 or npm run build first."
}

$env:HF_HOME = Join-Path $StudioRoot "cache\huggingface"
$env:TRANSFORMERS_CACHE = Join-Path $StudioRoot "cache\huggingface"
$env:TORCH_HOME = Join-Path $StudioRoot "cache\torch"
$env:PIP_CACHE_DIR = Join-Path $StudioRoot "cache\pip"
$env:npm_config_cache = Join-Path $StudioRoot "cache\npm"

$PID | Set-Content -Encoding ascii $LauncherPidFile

Write-Host "Starting Illustrious LoRA Training Tool on http://127.0.0.1:7861"
Write-Host "Keep this terminal open while you use the local web UI."
Write-Host "Backend logs: $(Join-Path $StudioRoot 'logs\\backend.log')"
Write-Host "Fatal crash logs: $(Join-Path $StudioRoot 'logs\\backend-fatal.log')"
Write-Host ""

try {
  & $BackendPython -m uvicorn backend.app.main:app --host 127.0.0.1 --port 7861
}
finally {
  Remove-Item -Force $LauncherPidFile -ErrorAction SilentlyContinue
}
