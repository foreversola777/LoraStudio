@echo off
setlocal
cd /d "%~dp0"
title Illustrious LoRA Training Tool

powershell -ExecutionPolicy Bypass -File "%~dp0scripts\sync-launcher-shortcut.ps1" >nul 2>nul
powershell -ExecutionPolicy Bypass -File "%~dp0scripts\open-local-studio.ps1"
if errorlevel 1 (
  echo.
  echo Illustrious LoRA Training Tool failed to start.
  pause
)
