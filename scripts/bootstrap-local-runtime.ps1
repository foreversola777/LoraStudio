param(
  [string]$PythonVersion = "3.10.11",
  [string]$TorchIndexUrl = "https://download.pytorch.org/whl/cu124",
  [string]$SdScriptsRepo = "https://github.com/kohya-ss/sd-scripts.git",
  [switch]$SkipFrontendInstall,
  [switch]$SkipLlamaCppInstall
)

$ErrorActionPreference = "Stop"

$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$StudioRoot = Join-Path $ProjectRoot ".studio"
$RuntimeRoot = Join-Path $StudioRoot "runtime"
$PythonRoot = Join-Path $RuntimeRoot "python"
$VenvRoot = Join-Path $RuntimeRoot "venv"
$ToolsRoot = Join-Path $StudioRoot "tools"
$LlamaCppRoot = Join-Path $ToolsRoot "llama.cpp"
$DownloadsRoot = Join-Path $StudioRoot "downloads"
$SdScriptsRoot = Join-Path $ToolsRoot "sd-scripts"
$PythonExe = Join-Path $PythonRoot "python.exe"
$VenvPython = Join-Path $VenvRoot "Scripts\python.exe"
$NugetPythonPackage = Join-Path $DownloadsRoot "python-$PythonVersion.nupkg"
$NugetExtractRoot = Join-Path $DownloadsRoot "python-nuget-extract"
$NugetPythonUrl = "https://www.nuget.org/api/v2/package/python/$PythonVersion"
$PipCacheRoot = Join-Path $StudioRoot "cache\pip"
$HfCacheRoot = Join-Path $StudioRoot "cache\huggingface"
$TorchCacheRoot = Join-Path $StudioRoot "cache\torch"
$NpmCacheRoot = Join-Path $StudioRoot "cache\npm"

foreach ($path in @(
  $StudioRoot,
  $RuntimeRoot,
  $ToolsRoot,
  $DownloadsRoot,
  (Join-Path $StudioRoot "projects"),
  (Join-Path $StudioRoot "models"),
  (Join-Path $StudioRoot "cache"),
  (Join-Path $StudioRoot "logs"),
  (Join-Path $StudioRoot "state"),
  $PipCacheRoot,
  $HfCacheRoot,
  $TorchCacheRoot,
  $NpmCacheRoot
)) {
  New-Item -ItemType Directory -Force -Path $path | Out-Null
}

$env:PIP_CACHE_DIR = $PipCacheRoot
$env:HF_HOME = $HfCacheRoot
$env:TRANSFORMERS_CACHE = $HfCacheRoot
$env:TORCH_HOME = $TorchCacheRoot
$env:npm_config_cache = $NpmCacheRoot

Add-Type -AssemblyName System.IO.Compression.FileSystem

if (-not (Test-Path $PythonExe)) {
  Write-Host "Downloading official Python nuget package to $NugetPythonPackage"
  Invoke-WebRequest -Uri $NugetPythonUrl -OutFile $NugetPythonPackage

  if (Test-Path $NugetExtractRoot) {
    Remove-Item -Recurse -Force $NugetExtractRoot
  }
  if (Test-Path $PythonRoot) {
    Remove-Item -Recurse -Force $PythonRoot
  }

  Write-Host "Extracting local Python runtime into $PythonRoot"
  [System.IO.Compression.ZipFile]::ExtractToDirectory($NugetPythonPackage, $NugetExtractRoot)
  New-Item -ItemType Directory -Force -Path $PythonRoot | Out-Null
  Copy-Item (Join-Path $NugetExtractRoot "tools\*") -Destination $PythonRoot -Recurse -Force

  if (-not (Test-Path $PythonExe)) {
    throw "Failed to materialize local Python runtime at $PythonExe"
  }
}

if (-not (Test-Path $VenvPython)) {
  Write-Host "Creating local backend venv at $VenvRoot"
  & $PythonExe -m venv $VenvRoot
}

Write-Host "Upgrading local pip/setuptools/wheel"
& $VenvPython -m pip install --upgrade pip setuptools wheel

Write-Host "Installing local PyTorch into the project venv"
& $VenvPython -m pip install torch torchvision --index-url $TorchIndexUrl

Write-Host "Installing backend requirements into the local venv"
& $VenvPython -m pip install -r (Join-Path $ProjectRoot "backend\requirements.txt")

if (-not $SkipFrontendInstall) {
  Write-Host "Installing frontend dependencies into local node_modules"
  Push-Location $ProjectRoot
  try {
    & npm.cmd install
    Write-Host "Building frontend into dist/"
    & npm.cmd run build
  }
  finally {
    Pop-Location
  }
}

if (-not (Test-Path $SdScriptsRoot)) {
  Write-Host "Cloning sd-scripts into $SdScriptsRoot"
  git clone $SdScriptsRepo $SdScriptsRoot
}

if (Test-Path $SdScriptsRoot) {
  Write-Host "Installing sd-scripts requirements into the local venv"
  & $VenvPython -m pip install -r (Join-Path $SdScriptsRoot "requirements.txt")
}

if (-not $SkipLlamaCppInstall) {
  & powershell -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot "install-llama-cpp.ps1") `
    -InstallRoot $LlamaCppRoot `
    -DownloadsRoot $DownloadsRoot
}

& powershell -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot "sync-launcher-shortcut.ps1")

Write-Host ""
Write-Host "Bootstrap complete."
Write-Host "Local Python: $PythonExe"
Write-Host "Local venv:   $VenvPython"
Write-Host "Frontend UI:  $ProjectRoot\\dist\\index.html"
Write-Host "HF cache:     $HfCacheRoot"
Write-Host "sd-scripts:   $SdScriptsRoot"
Write-Host "llama.cpp:    $LlamaCppRoot"
