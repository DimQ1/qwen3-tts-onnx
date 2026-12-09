# Uploads the default model builds to Hugging Face. Needs `hf auth login` with a write token first.
param(
    [string]$Repo = "DimQ1/Qwen3-TTS-0.6B-CV-ONNX",
    [string[]]$Precisions = @("q6", "int8-fp16", "int8")
)
$ErrorActionPreference = "Stop"
$root = Resolve-Path (Join-Path $PSScriptRoot "..\..")
$models = Join-Path $root "models"

hf auth whoami
hf repo create $Repo --repo-type model --exist-ok
hf upload $Repo (Join-Path $PSScriptRoot "README.md") README.md --commit-message "Model card"
foreach ($p in $Precisions) {
    hf upload $Repo (Join-Path $models "qwen3-tts-0.6b-cv\$p") "qwen3-tts-0.6b-cv/$p" --commit-message "Add $p"
}
hf upload $Repo (Join-Path $models "codec-12hz") "codec-12hz" --commit-message "Add codec decoder"
hf upload $Repo (Join-Path $root "voices.json") "qwen3-tts-0.6b-cv/voices.json" --commit-message "Mixed voices"
hf upload $Repo (Join-Path $root "lexicon.json") "qwen3-tts-0.6b-cv/lexicon.json" --commit-message "Pronunciation lexicon"
