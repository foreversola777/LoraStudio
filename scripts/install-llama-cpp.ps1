param(
  [Parameter(Mandatory = $true)]
  [string]$InstallRoot,
  [Parameter(Mandatory = $true)]
  [string]$DownloadsRoot,
  [string]$PreferredCudaAssetPattern = '^(cudart-)?llama(?:-b\d+)?-bin-win-cuda-12\.4-x64\.zip$',
  [string]$FallbackCpuAssetPattern = '^(cudart-)?llama(?:-b\d+)?-bin-win-cpu-x64\.zip$'
)

$ErrorActionPreference = "Stop"

function Get-LlamaServerExe {
  param([string]$Root)

  $candidates = @(
    (Join-Path $Root "llama-server.exe"),
    (Join-Path $Root "bin\\llama-server.exe"),
    (Join-Path $Root "build\\bin\\llama-server.exe"),
    (Join-Path $Root "build\\bin\\Release\\llama-server.exe"),
    (Join-Path $Root "build\\Release\\llama-server.exe")
  )

  foreach ($candidate in $candidates) {
    if (Test-Path $candidate) {
      return (Resolve-Path $candidate).Path
    }
  }

  $nested = Get-ChildItem -Path $Root -Recurse -Filter "llama-server.exe" -File -ErrorAction SilentlyContinue | Select-Object -First 1
  if ($nested) {
    return $nested.FullName
  }

  return $null
}

New-Item -ItemType Directory -Force -Path $InstallRoot | Out-Null
New-Item -ItemType Directory -Force -Path $DownloadsRoot | Out-Null

$existingServer = Get-LlamaServerExe -Root $InstallRoot
if ($existingServer) {
  Write-Host "llama.cpp already installed at $existingServer"
  return
}

$release = Invoke-RestMethod -Uri "https://api.github.com/repos/ggml-org/llama.cpp/releases/latest" -Headers @{
  "User-Agent" = "Qwen-LoRA-Studio-Bootstrap"
}

$asset = $release.assets | Where-Object { $_.name -match $PreferredCudaAssetPattern } | Select-Object -First 1
if (-not $asset) {
  Write-Warning "CUDA Windows asset not found in latest llama.cpp release. Falling back to CPU package."
  $asset = $release.assets | Where-Object { $_.name -match $FallbackCpuAssetPattern } | Select-Object -First 1
}
if (-not $asset) {
  throw "No compatible Windows llama.cpp release asset was found in the latest release."
}

$archivePath = Join-Path $DownloadsRoot $asset.name
$extractRoot = Join-Path $DownloadsRoot "llama-cpp-extract"

Write-Host "Downloading llama.cpp release asset $($asset.name)"
Invoke-WebRequest -Uri $asset.browser_download_url -OutFile $archivePath

if (Test-Path $extractRoot) {
  Remove-Item -Recurse -Force $extractRoot
}

Write-Host "Extracting llama.cpp into $InstallRoot"
Expand-Archive -Path $archivePath -DestinationPath $extractRoot -Force
Copy-Item (Join-Path $extractRoot "*") -Destination $InstallRoot -Recurse -Force

$installedServer = Get-LlamaServerExe -Root $InstallRoot
if (-not $installedServer) {
  throw "llama-server.exe was not found after extraction."
}

Write-Host "llama.cpp installed: $installedServer"
