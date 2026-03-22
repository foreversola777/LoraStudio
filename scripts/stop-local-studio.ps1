$ErrorActionPreference = "Stop"

$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$StudioRoot = Join-Path $ProjectRoot ".studio"
$LauncherPidFile = Join-Path $StudioRoot "state\studio-launcher.pid"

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

$stopped = $false

if (Test-Path $LauncherPidFile) {
  $pidText = (Get-Content $LauncherPidFile -ErrorAction SilentlyContinue | Select-Object -First 1).Trim()
  if ($pidText -match '^\d+$') {
    try {
      Stop-Process -Id ([int]$pidText) -Force -ErrorAction Stop
      $stopped = $true
    }
    catch {
    }
  }
  Remove-Item -Force $LauncherPidFile -ErrorAction SilentlyContinue
}

foreach ($pid in Get-StudioPortPids) {
  try {
    Stop-Process -Id $pid -Force -ErrorAction Stop
    $stopped = $true
  }
  catch {
  }
}

if ($stopped) {
  Write-Host "Illustrious LoRA Training Tool has been stopped."
}
else {
  Write-Host "Illustrious LoRA Training Tool is not running."
}
