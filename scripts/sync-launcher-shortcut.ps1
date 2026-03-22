$ErrorActionPreference = "Stop"

$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$ShortcutPath = Join-Path $ProjectRoot "Illustrious LoRA Training Tool.lnk"
$PowerShellExe = Join-Path $env:SystemRoot "System32\WindowsPowerShell\v1.0\powershell.exe"
$OpenScript = Join-Path $ProjectRoot "scripts\open-local-studio.ps1"

Get-ChildItem -Path $ProjectRoot -Filter "Illustrious LoRA*.lnk" -ErrorAction SilentlyContinue |
  Where-Object { $_.FullName -ne $ShortcutPath } |
  Remove-Item -Force -ErrorAction SilentlyContinue

$shell = New-Object -ComObject WScript.Shell
$shortcut = $shell.CreateShortcut($ShortcutPath)
$shortcut.TargetPath = $PowerShellExe
$shortcut.Arguments = "-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$OpenScript`""
$shortcut.WorkingDirectory = $ProjectRoot
$shortcut.Description = "Launch Illustrious LoRA Training Tool"
$shortcut.WindowStyle = 7
$shortcut.IconLocation = "$env:SystemRoot\System32\imageres.dll,102"
$shortcut.Save()
