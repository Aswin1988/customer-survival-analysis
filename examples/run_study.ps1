param([string]$Output = "phase3-output")
$ErrorActionPreference = "Stop"
$env:OPENBLAS_NUM_THREADS = "2"
$env:OMP_NUM_THREADS = "2"
uv run --no-project python advanced.py --output $Output --sensitivity
exit $LASTEXITCODE
