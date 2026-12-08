# int4 quality experiments (teacher-forced top-1 agreement vs the PyTorch greedy reference)
$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $root
$py = "tools\.venv\Scripts\python.exe"
$src = "models\qwen3-tts-0.6b-cv\fp32"
$exp = "models\exp"
New-Item -ItemType Directory -Force $exp | Out-Null

$q = @'
import sys, os, shutil, onnx
from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer, DefaultWeightOnlyQuantConfig
src, dst, graph, bits, block, sym, acc = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), sys.argv[6] == "1", int(sys.argv[7])
os.makedirs(dst, exist_ok=True)
m = onnx.load(os.path.join(src, graph))
cfg = DefaultWeightOnlyQuantConfig(block_size=block, is_symmetric=sym, accuracy_level=acc, bits=bits)
q = MatMulNBitsQuantizer(m, bits=bits, block_size=block, is_symmetric=sym, accuracy_level=acc, nodes_to_exclude=["lm_head/MatMul"] if graph.startswith("code") else [], algo_config=cfg)
q.process()
p = os.path.join(dst, graph)
if os.path.exists(p + ".data"): os.remove(p + ".data")
onnx.save_model(q.model.model, p, save_as_external_data=True, all_tensors_to_one_file=True, location=graph + ".data", size_threshold=1024)
'@
Set-Content "$exp\q.py" $q

function Prep($name) {
  $d = "$exp\$name"; New-Item -ItemType Directory -Force $d | Out-Null
  Get-ChildItem $src -File | Where-Object { $_.Name -notmatch '\.onnx' } | ForEach-Object { Copy-Item $_.FullName $d -Force }
  return $d
}

# A: int4 asymmetric, acc4
$d = Prep "int4-asym"
& $py -I "$exp\q.py" $src $d talker.onnx 4 32 0 4
& $py -I "$exp\q.py" $src $d code_predictor.onnx 4 32 0 4
# B: int4 symmetric, acc1 (fp32 activations)
$d = Prep "int4-acc1"
& $py -I "$exp\q.py" $src $d talker.onnx 4 32 1 1
& $py -I "$exp\q.py" $src $d code_predictor.onnx 4 32 1 1
# C: mixed: talker int4 sym acc4 + predictor int8
$d = Prep "int4-mixed"
Copy-Item "models\qwen3-tts-0.6b-cv\int4\talker.onnx*" $d -Force
Copy-Item "models\qwen3-tts-0.6b-cv\int8\code_predictor.onnx*" $d -Force
# D: mixed asym talker + int8 predictor
$d = Prep "int4a-mixed"
Copy-Item "$exp\int4-asym\talker.onnx*" $d -Force
Copy-Item "models\qwen3-tts-0.6b-cv\int8\code_predictor.onnx*" $d -Force

foreach ($v in 'int4-asym','int4-acc1','int4-mixed','int4a-mixed') {
  foreach ($r in 'en_full','ru_full') {
    $o = & $py -I tools\export\ort_generate.py --model "$exp\$v" --ref "results\reference\ref_$r.json" --teacher-force 2>&1 | Select-String 'teacher'
    "$v $r : $o"
  }
}
