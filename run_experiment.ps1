param([switch]$Smoke)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$workspacePython = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../../work/experiment_env/Scripts/python.exe'))
$projectPython = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
if (Test-Path -LiteralPath $workspacePython) {
    $experimentPython = $workspacePython
} else {
    if (-not (Test-Path -LiteralPath $projectPython)) {
        & python -m venv (Join-Path $PSScriptRoot '.venv')
        if ($LASTEXITCODE -ne 0) { throw 'Failed to create Python environment.' }
    }
    $experimentPython = $projectPython
    & $experimentPython -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
    if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
}
& $experimentPython prepare_data.py
if ($LASTEXITCODE -ne 0) { throw 'Data preparation failed.' }
if ($Smoke) {
    & $experimentPython experiment.py --smoke
} else {
    & $experimentPython experiment.py
}
if ($LASTEXITCODE -ne 0) { throw 'Experiment failed.' }
if (-not $Smoke) {
    & $experimentPython analyze_results.py
    if ($LASTEXITCODE -ne 0) { throw 'Analysis failed.' }
}
Write-Host 'Done. See results/ or results_smoke/.'
