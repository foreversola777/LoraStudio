param(
  [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"

$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$StudioRoot = Join-Path $ProjectRoot ".studio"
$BackendPython = Join-Path $ProjectRoot ".studio\runtime\venv\Scripts\python.exe"
$FrontendDistIndex = Join-Path $ProjectRoot "dist\index.html"
$FrontendNodeModules = Join-Path $ProjectRoot "node_modules"
$StateRoot = Join-Path $StudioRoot "state"
$LauncherPidFile = Join-Path $StateRoot "studio-launcher.pid"
$StudioUrl = "http://127.0.0.1:7861"
$HealthUrl = "$StudioUrl/api/health"
$FrontendWatchPaths = @(
  (Join-Path $ProjectRoot "src"),
  (Join-Path $ProjectRoot "index.html"),
  (Join-Path $ProjectRoot "package.json"),
  (Join-Path $ProjectRoot "package-lock.json"),
  (Join-Path $ProjectRoot "vite.config.ts"),
  (Join-Path $ProjectRoot "tsconfig.json")
)
$BackendWatchPaths = @(
  (Join-Path $ProjectRoot "backend"),
  (Join-Path $ProjectRoot "scripts"),
  (Join-Path $ProjectRoot "backend\requirements.txt")
)
$RuntimeWatchPaths = @($FrontendWatchPaths + $BackendWatchPaths)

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

function Get-LatestWriteTimeUtc {
  param(
    [string[]]$Paths
  )

  $latest = $null
  foreach ($path in $Paths) {
    if (-not (Test-Path $path)) {
      continue
    }

    $item = Get-Item $path
    $candidates = if ($item.PSIsContainer) {
      Get-ChildItem -Path $path -Recurse -File -ErrorAction SilentlyContinue
    } else {
      @($item)
    }

    foreach ($candidate in $candidates) {
      $time = $candidate.LastWriteTimeUtc
      if ($null -eq $latest -or $time -gt $latest) {
        $latest = $time
      }
    }
  }

  return $latest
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

function Ensure-FrontendBuildFresh {
  if (-not (Test-Path $FrontendDistIndex)) {
    return
  }

  $latestSourceTime = Get-LatestWriteTimeUtc -Paths $FrontendWatchPaths
  if ($null -eq $latestSourceTime) {
    return
  }

  $distTime = (Get-Item $FrontendDistIndex).LastWriteTimeUtc
  if ($latestSourceTime -le $distTime) {
    return
  }

  Write-Host "Frontend sources changed since the last build. Rebuilding dist/..."
  Push-Location $ProjectRoot
  try {
    if (-not (Test-Path $FrontendNodeModules)) {
      Write-Host "Installing frontend dependencies into local node_modules"
      & npm.cmd install
      if ($LASTEXITCODE -ne 0) {
        throw "npm install failed."
      }
    }

    & npm.cmd run build
    if ($LASTEXITCODE -ne 0) {
      throw "npm run build failed."
    }
  }
  finally {
    Pop-Location
  }
}

function Test-StudioRuntimeOutdated {
  if (-not (Test-Path $LauncherPidFile)) {
    return $true
  }

  $runtimeStartTime = (Get-Item $LauncherPidFile).LastWriteTimeUtc
  $latestSourceTime = Get-LatestWriteTimeUtc -Paths $RuntimeWatchPaths
  if ($null -eq $latestSourceTime) {
    return $false
  }

  return $latestSourceTime -gt $runtimeStartTime
}

Ensure-LocalRuntime
Ensure-FrontendBuildFresh

$env:HF_HOME = Join-Path $StudioRoot "cache\huggingface"
$env:TRANSFORMERS_CACHE = Join-Path $StudioRoot "cache\huggingface"
$env:TORCH_HOME = Join-Path $StudioRoot "cache\torch"
$env:PIP_CACHE_DIR = Join-Path $StudioRoot "cache\pip"
$env:npm_config_cache = Join-Path $StudioRoot "cache\npm"

if (Test-StudioHealth) {
  if (Test-StudioRuntimeOutdated) {
    Write-Host "Project files changed since the current studio instance started. Restarting..."
  }
  else {
    Write-Host "Illustrious LoRA Training Tool is already running."
    if (-not $NoBrowser) {
      Start-Process $StudioUrl | Out-Null
    }
    exit 0
  }
}

if (Test-StudioHealth) {
  Write-Host "Illustrious LoRA Training Tool is already running."
  Write-Host "Stopping the outdated running instance..."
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
