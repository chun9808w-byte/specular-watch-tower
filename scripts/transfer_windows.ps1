param([switch]$Clean, [switch]$Offline, [ValidateSet('', 'cpu', 'gpu')][string]$Mode = '')
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
try {
    $projectRoot = Split-Path -Parent $PSScriptRoot
    Set-Location -LiteralPath $projectRoot
    if (-not $Mode) {
        $smi = Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue
        $Mode = 'cpu'
        if ($smi) {
            $gpuNames = & $smi.Source --query-gpu=name --format=csv,noheader 2>$null
            if ($LASTEXITCODE -eq 0 -and $gpuNames) { $Mode = 'gpu' }
        }
    }
    $python = $null
    $modes = if ($Offline) { @($Mode) } else { @($Mode, 'cpu', 'gpu') | Select-Object -Unique }
    foreach ($candidateMode in $modes) {
        foreach ($relative in @("runtime\$candidateMode\python.exe", ".runtime-env\auto-$candidateMode\python.exe", ".runtime-env\$candidateMode\Scripts\python.exe")) {
            $candidate = Join-Path $projectRoot $relative
            if (Test-Path -LiteralPath $candidate) {
                try {
                    & $candidate -c 'import sys; assert sys.version_info[:2] == (3,11)' *> $null
                    if ($LASTEXITCODE -eq 0) { $python = $candidate; break }
                } catch { continue }
            }
        }
        if ($python) { break }
    }
    if (-not $python) {
        if ($Offline) { throw "Run Setup.cmd $Mode first." }
        . (Join-Path $PSScriptRoot 'bootstrap_windows.ps1') -LibraryOnly
        $python = Initialize-DownloadedPython -ProjectRoot $projectRoot -Mode cpu
    }
    if ($Offline) {
        $buildArgs = @((Join-Path $PSScriptRoot 'build_portable.py'), '--mode', $Mode)
    } else { $buildArgs = @((Join-Path $PSScriptRoot 'build_installer.py')) }
    if (-not $Clean) {
        Write-Host 'Creating a private transfer ZIP with your camera settings, people and records.'
        Write-Host 'Stop the app before transferring to keep records consistent.'
        $buildArgs += '--include-data'
    }
    if (-not $Offline) { Write-Host 'Python and GPU libraries are excluded. Run.cmd downloads them on the destination PC.' }
    & $python @buildArgs
    if ($LASTEXITCODE -ne 0) { throw 'Transfer ZIP creation failed. See the error above.' }
    Write-Host 'ZIP ready in dist. Extract All on the other PC, then double-click Run.cmd.' -ForegroundColor Green
    exit 0
} catch {
    Write-Host $_.Exception.Message -ForegroundColor Red
    exit 1
}
