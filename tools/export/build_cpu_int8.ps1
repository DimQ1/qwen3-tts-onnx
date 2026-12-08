# CPU int8 models with SmoothQuant (near-fp32 quality at int8 speed).
#
# Why: MatMulNBits on CPU is fast only with accuracy_level 4, which also quantizes the activations to int8 per
# block. Qwen3's down_proj inputs carry single-channel "massive activations" (up to ~1e5x the median), which zero
# out the rest of their block. calibrate.py measures per-channel maxima on the fp32 graphs; build_lm_onnx.py
# --smooth folds s = max|x|^a / max|W|^(1-a) into the weights (exact in float: RMSNorm gamma / up_proj / v_proj
# divided, MatMul weight rows multiplied), then the smoothed fp32 graphs are quantized.
#
# Result vs fp32, teacher-forced on the RU+EN references (quant_eval.py), KL at T=0.9:
#   old int8 (b32)                      talker 0.0016 (top-1 0.959)  predictor 0.0061
#   int8-fast (smooth, b32)             talker 0.0011 (top-1 0.966)  predictor 0.0040
#   int8 (smooth, b16, fp32 codec head) talker 0.0007 (top-1 1.000)  predictor 0.0027
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $root
$py = "tools\.venv\Scripts\python.exe"
$env:PYTHONIOENCODING = "utf-8"
$hf = "hf\Qwen3-TTS-12Hz-0.6B-CustomVoice"
$fp32 = "models\qwen3-tts-0.6b-cv\fp32"
$work = "models\exp\smooth"
New-Item -ItemType Directory -Force "$work\fp32" | Out-Null

& $py -X utf8 tools\export\calibrate.py --model $fp32 --out "$work\act_stats.npz" `
    --ref results\reference\ref_en_full.json results\reference\ref_ru_full.json
& $py -X utf8 tools\export\build_lm_onnx.py --model $hf --out "$work\fp32" --dtype fp32 --head-mode input `
    --skip-embeddings --smooth "$work\act_stats.npz" --alpha 0.5
Get-ChildItem $fp32 -File | Where-Object { $_.Name -notmatch '\.onnx' } | ForEach-Object { Copy-Item $_.FullName "$work\fp32" -Force }

$hq = "models\qwen3-tts-0.6b-cv\int8"
& $py -X utf8 tools\export\quantize_lm.py --src "$work\fp32" --dst $hq --bits 8 --block-size 16 --keep-lm-head
$fast = "models\qwen3-tts-0.6b-cv\int8-fast"
& $py -X utf8 tools\export\quantize_lm.py --src "$work\fp32" --dst $fast --bits 8 --block-size 32

& $py -X utf8 tools\export\quant_eval.py --ref-model $fp32 --model $hq $fast `
    --ref results\reference\ref_en_full.json results\reference\ref_ru_full.json
