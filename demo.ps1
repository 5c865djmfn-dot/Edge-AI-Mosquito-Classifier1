param(
    [string]$DatasetRoot = $PSScriptRoot,
    [string[]]$Wav
)

$python = Join-Path $DatasetRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw "Python environment not found at $python"
}
$script = Join-Path $PSScriptRoot 'src\demo_mosquito.py'
$model = Join-Path $PSScriptRoot 'results\experiment\4000hz'
& $python -B $script --root $DatasetRoot --run $model @Wav
exit $LASTEXITCODE
