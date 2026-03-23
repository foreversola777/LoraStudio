$ErrorActionPreference = "Stop"

$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$BackendPython = Join-Path $ProjectRoot ".studio\runtime\venv\Scripts\python.exe"
$DownloadScript = Join-Path $ProjectRoot "scripts\download_qwen_edit_fp8_base.py"

if (-not (Test-Path $BackendPython)) {
  throw "Local backend runtime not found. Run scripts/bootstrap-local-runtime.ps1 first."
}

& $BackendPython $DownloadScript
if ($LASTEXITCODE -ne 0) {
  exit $LASTEXITCODE
}
