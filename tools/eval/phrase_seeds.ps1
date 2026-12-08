# Speaks one phrase with several seeds and recognises it with Parakeet: how often a pronunciation goes wrong.
#   tools\eval\phrase_seeds.ps1 -Text "Съешь же ещё этих мягких французских булок, да выпей чаю." -Name base -Seeds 8 [-Extra "--temperature","0.7"]
param(
    [Parameter(Mandatory)][string]$Text,
    [Parameter(Mandatory)][string]$Name,
    [int]$Seeds = 8,
    [string]$Lang = "russian",
    [string]$RefText = $Text,
    [string[]]$Extra = @()
)
$root = Resolve-Path (Join-Path $PSScriptRoot "..\..")
$exe = Join-Path $root "src\Qwen3Tts.Cli\bin\Release\net11.0\win-x64\qwen3tts.exe"
$we = Join-Path $root "ref\nemotron-speech-csharp\tools\WerEval\bin\Release\net11.0\WerEval.exe"
$parakeet = if ($env:PARAKEET_DIR) { $env:PARAKEET_DIR } else { "E:\Learning\Programs\models\parakeet-ultra-onnx\int4" }
$out = Join-Path $root "results\phrase\$Name"
New-Item -ItemType Directory -Force $out | Out-Null
for ($s = 0; $s -lt $Seeds; $s++) {
    & $exe say $Text --lang $Lang --seed $s --out (Join-Path $out "s$s.wav") @Extra | Out-Null
    Set-Content (Join-Path $out "s$s.txt") $RefText -Encoding utf8
}
# WerEval reads 16 kHz: resampled copies go to asr\ (the 24 kHz originals stay for listening)
$asr = Join-Path $out "asr"
& (Join-Path $root "tools\.venv\Scripts\python.exe") -c @"
import sys, glob, os, shutil, wave, numpy as np
from scipy.signal import resample_poly
src, dst = sys.argv[1], sys.argv[2]
os.makedirs(dst, exist_ok=True)
for p in glob.glob(os.path.join(src, '*.wav')):
    w = wave.open(p); x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32); sr = w.getframerate()
    y = resample_poly(x, 16000 // 8000, sr // 8000) if sr != 16000 else x
    o = wave.open(os.path.join(dst, os.path.basename(p)), 'wb'); o.setnchannels(1); o.setsampwidth(2); o.setframerate(16000)
    o.writeframes(np.clip(y, -32768, 32767).astype(np.int16).tobytes()); o.close()
    shutil.copy(p[:-4] + '.txt', dst)
"@ $out $asr
& $we parakeet $parakeet $asr --hyp-out (Join-Path $out "hyp.tsv") 2>&1 | Out-Null
Get-Content (Join-Path $out "hyp.tsv") -Encoding utf8
