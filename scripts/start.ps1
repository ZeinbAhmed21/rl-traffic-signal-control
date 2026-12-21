<#
    One-command start for Windows. Called by start.cmd at the repository root.

        .\start.cmd          set up, check the environment, open the replay page
        .\start.cmd full     the same, then the whole pipeline

    The script stops at the first failure and says which step failed and why.
#>
param([string]$Mode = "")

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $Root

function Stop-With([string]$Step, [string]$Reason) {
    Write-Host ""
    Write-Host "[ERROR] $Step failed." -ForegroundColor Red
    Write-Host "        $Reason"
    Write-Host ""
    exit 1
}

Write-Host "============================================================"
Write-Host " Intelligent Adaptive Traffic Signal Control"
Write-Host " One-command start for Windows"
Write-Host "============================================================"
Write-Host ""

# 1 ------------------------------------------------------------------ Python
Write-Host "[1/4] Looking for Python 3.10-3.13 ..."
$py = $null
foreach ($candidate in @("py -3", "python")) {
    $parts = $candidate.Split(" ")
    $exe = Get-Command $parts[0] -ErrorAction SilentlyContinue
    if (-not $exe) { continue }
    $args = @()
    if ($parts.Length -gt 1) { $args += $parts[1..($parts.Length - 1)] }
    $args += @("-c", "import sys; raise SystemExit(0 if (3,10) <= sys.version_info[:2] <= (3,13) else 1)")
    & $exe.Source @args 2>$null
    if ($LASTEXITCODE -eq 0) { $py = @($exe.Source) + ($args[0..($args.Length - 3)]); break }
}
if (-not $py) {
    $found = (Get-Command python -ErrorAction SilentlyContinue)
    if ($found) { & $found.Source --version }
    Stop-With "Python" "No supported Python was found on PATH. Install 64-bit Python 3.10-3.13 from https://www.python.org/downloads/windows/ , tick 'Add python.exe to PATH' in the installer, then run start.cmd again."
}
Write-Host ("      using " + ($py -join " ") + " (" + (& $py[0] $py[1..($py.Length-1)] --version 2>&1) + ")")

# 2 -------------------------------------------------------------------- venv
$venvPython = Join-Path $Root ".venv\Scripts\python.exe"
if (Test-Path $venvPython) {
    Write-Host "[2/4] Using the existing virtual environment in .venv"
} else {
    Write-Host "[2/4] Creating the virtual environment in .venv ..."
    & $py[0] $py[1..($py.Length-1)] -m venv .venv
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $venvPython)) {
        Stop-With "Creating .venv" "The virtual environment could not be created. Check that you can write in this folder, and that the Python install includes the venv module (the python.org installer does). Delete .venv if it exists and is broken, then run start.cmd again."
    }
}

# 3 ------------------------------------------------------------ dependencies
Write-Host "[3/4] Installing the dependencies in requirements.txt ..."
& $venvPython -m pip install --upgrade pip --quiet --disable-pip-version-check
& $venvPython -m pip install -r requirements.txt --disable-pip-version-check
if ($LASTEXITCODE -ne 0) {
    Stop-With "Installing requirements.txt" "pip could not install the pinned set (SUMO 1.29, TraCI, PyTorch, NumPy, matplotlib). The usual causes are no internet access, a proxy, or a Python version outside 3.10-3.13. The pip message above says which package failed."
}

# 4 ------------------------------------------------------- environment check
Write-Host "[4/4] Checking the environment, the network and the signal programs ..."
& $venvPython scripts\check_environment.py
if ($LASTEXITCODE -ne 0) {
    Stop-With "The environment check" "The line above says which check failed. The usual cause is SUMO: the pinned wheel eclipse-sumo supplies the simulator, so if it is missing, run '.venv\Scripts\python.exe -m pip install eclipse-sumo==1.29.0'. The check also needs the committed files in net\ and rltsc\; if one is missing, the project folder is incomplete."
}

# 5 --------------------------------------------------------- start the project
if ($Mode -eq "full") {
    Write-Host ""
    Write-Host "Running the whole pipeline (this takes a while: training and evaluation) ..."
    & $venvPython scripts\reproduce.py --quick --skip-network
    if ($LASTEXITCODE -ne 0) {
        Stop-With "The pipeline" "The stage named above stopped. Nothing later in the chain ran, so no results are half-written. Fix that stage and run 'start.cmd full' again."
    }
    Write-Host ""
    Write-Host "Done. The report is at docs\final-report.md (and .pdf when Pandoc and wkhtmltopdf are installed)."
    exit 0
}

Write-Host ""
Write-Host "Building the interactive replay page and opening it in your browser ..."
& $venvPython gui\build_page.py
if ($LASTEXITCODE -ne 0) {
    Stop-With "Building gui\index.html" "The page is generated from gui\data.json; if that file is missing, the project folder is incomplete."
}
Start-Process -WindowStyle Minimized -FilePath $venvPython -ArgumentList "-m", "http.server", "8000", "--directory", "gui"
Start-Sleep -Seconds 3
Start-Process "http://localhost:8000/index.html"
Write-Host ""
Write-Host "The replay page is open at http://localhost:8000/index.html"
Write-Host "It runs in the minimised server window; close that window to stop it."
Write-Host ""
Write-Host "For the full pipeline (checks, five-seed comparison, both explanations, the ablation and the rebuilt report), run:  start.cmd full"
exit 0
