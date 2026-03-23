$ErrorActionPreference = "Stop"

$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$BackendPython = Join-Path $ProjectRoot ".studio\runtime\venv\Scripts\python.exe"
$DownloadFp8BaseScript = Join-Path $ProjectRoot "scripts\download_qwen_edit_fp8_base.py"
$DownloadLightningScript = Join-Path $ProjectRoot "scripts\download_qwen_edit_lightning.py"
$ConfigureScript = Join-Path $ProjectRoot "scripts\configure_qwen_edit_profile.py"
$ModelPath = Join-Path $ProjectRoot ".studio\models\qwen_edit\qwen_image_edit_2511_fp8_e4m3fn_scaled.safetensors"
$LoraPath = Join-Path $ProjectRoot ".studio\models\qwen_edit_loras\Qwen-Image-Edit-2511-Lightning-8steps-V1.0-fp32.safetensors"

if (-not (Test-Path $BackendPython)) {
  throw "Local backend runtime not found. Run scripts/bootstrap-local-runtime.ps1 first."
}

& $BackendPython $DownloadFp8BaseScript
if ($LASTEXITCODE -ne 0) {
  exit $LASTEXITCODE
}
& $BackendPython $DownloadLightningScript --steps 8 --precision fp32
if ($LASTEXITCODE -ne 0) {
  exit $LASTEXITCODE
}
& $BackendPython $ConfigureScript --model-path $ModelPath --expect-lora-path $LoraPath
if ($LASTEXITCODE -ne 0) {
  exit $LASTEXITCODE
}

Write-Host ""
Write-Host "Verified Qwen Edit FP8 profile is now configured:"
Write-Host "  model            : $ModelPath"
Write-Host "  lightning lora   : $LoraPath"
Write-Host "  num_inference_steps: 8"
Write-Host "  guidance_scale     : 1"
Write-Host "  true_cfg_scale     : 1"
