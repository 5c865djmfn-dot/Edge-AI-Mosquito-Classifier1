param(
    [string]$DatasetRoot = $PSScriptRoot,
    [switch]$AllTest
)

$python = Join-Path $DatasetRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw "Python environment not found at $python"
}
$entry = Join-Path $PSScriptRoot 'src\simulate_esp32.py'
$options = @()
if ($AllTest) { $options += '--all-test' }
& $python -B $entry --root $DatasetRoot @options
exit $LASTEXITCODE
