[CmdletBinding()]
param(
    [string] $Python,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]] $DevArguments
)

$ProjectRoot = $PSScriptRoot
if ($Python) {
    $PythonExecutable = $Python
} elseif (Test-Path -LiteralPath (Join-Path $ProjectRoot ".venv\Scripts\python.exe")) {
    $PythonExecutable = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
} else {
    $PythonExecutable = "python"
}

& $PythonExecutable (Join-Path $ProjectRoot "scripts\dev.py") @DevArguments
exit $LASTEXITCODE
