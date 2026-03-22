param(
  [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"

$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$StudioRoot = Join-Path $ProjectRoot ".studio"
$BackendPython = Join-Path $ProjectRoot ".studio\runtime\venv\Scripts\python.exe"
$FrontendDistIndex = Join-Path $ProjectRoot "dist\index.html"
$StateRoot = Join-Path $StudioRoot "state"
$LauncherPidFile = Join-Path $StateRoot "studio-launcher.pid"
$StudioUrl = "http://127.0.0.1:7861"
$HealthUrl = "$StudioUrl/api/health"

foreach ($path in @($StudioRoot, $StateRoot, (Join-Path $StudioRoot "cache"), (Join-Path $StudioRoot "logs"))) {
  New-Item -ItemType Directory -Force -Path $path | Out-Null
}

function Test-StudioHealth {
  try {
    $response = Invoke-WebRequest -UseBasicParsing $HealthUrl -TimeoutSec 3
    return $response.StatusCode -eq 200
  }
  catch {
    return $false
  }
}

function Get-StudioPortPids {
  $results = @()
  $lines = netstat -ano -p tcp | Select-String ":7861"
  foreach ($line in $lines) {
    $text = $line.ToString()
    if ($text -match '^\s*TCP\s+\S+:7861\s+\S+\s+LISTENING\s+(\d+)\s*$') {
      $results += [int]$Matches[1]
    }
  }
  return $results | Select-Object -Unique
}

function Ensure-LocalRuntime {
  if ((Test-Path $BackendPython) -and (Test-Path $FrontendDistIndex)) {
    return
  }

  Write-Host "Preparing local runtime for the first launch..."
  & powershell -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot "bootstrap-local-runtime.ps1")

  if (-not (Test-Path $BackendPython)) {
    throw "Local backend runtime was not created."
  }
  if (-not (Test-Path $FrontendDistIndex)) {
    throw "Frontend build was not created."
  }
}

Ensure-LocalRuntime

$env:HF_HOME = Join-Path $StudioRoot "cache\huggingface"
$env:TRANSFORMERS_CACHE = Join-Path $StudioRoot "cache\huggingface"
$env:TORCH_HOME = Join-Path $StudioRoot "cache\torch"
$env:PIP_CACHE_DIR = Join-Path $StudioRoot "cache\pip"
$env:npm_config_cache = Join-Path $StudioRoot "cache\npm"

if (Test-StudioHealth) {
  Write-Host "Illustrious LoRA Training Tool is already running."
  if (-not $NoBrowser) {
    Start-Process $StudioUrl | Out-Null
  }
  exit 0
}

$existingPids = Get-StudioPortPids
foreach ($existingPid in $existingPids) {
  Write-Host "Stopping stale studio backend process $existingPid..."
  Stop-Process -Id $existingPid -Force -ErrorAction SilentlyContinue
  Start-Sleep -Seconds 1
}

Write-Host "Starting Illustrious LoRA Training Tool..."
$launcher = Start-Process -WorkingDirectory $ProjectRoot -FilePath "powershell.exe" -ArgumentList @(
  "-ExecutionPolicy",
  "Bypass",
  "-File",
  (Join-Path $PSScriptRoot "run-local-studio.ps1")
) -WindowStyle Minimized -PassThru

$launcher.Id | Set-Content -Encoding ascii $LauncherPidFile

for ($attempt = 0; $attempt -lt 90; $attempt += 1) {
  Start-Sleep -Milliseconds 500
  if ($launcher.HasExited) {
    throw "Studio launcher exited unexpectedly during startup."
  }
  if (Test-StudioHealth) {
    Write-Host "Illustrious LoRA Training Tool is ready: $StudioUrl"
    if (-not $NoBrowser) {
      Start-Process $StudioUrl | Out-Null
    }
    exit 0
  }
}

throw "Studio did not become ready in time."
