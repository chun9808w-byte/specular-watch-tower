param(
    [ValidateSet('cpu', 'gpu')][string]$Mode = 'cpu',
    [switch]$NoPrompt,
    [switch]$CheckOnly,
    [switch]$UseCompatibleVersions
)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
try {
    $projectRoot = Split-Path -Parent $PSScriptRoot
    Set-Location -LiteralPath $projectRoot
    if ($UseCompatibleVersions) { throw 'Automatic setup uses the supplied lockfiles. Run Setup.cmd without -UseCompatibleVersions.' }
    . (Join-Path $PSScriptRoot 'bootstrap_windows.ps1') -LibraryOnly
    if (-not $CheckOnly -and $Mode -eq 'gpu' -and -not (Test-BootstrapNvidiaHardware)) {
        throw 'CUDA setup requires an NVIDIA GPU with a working NVIDIA driver. Install its driver first, or use Run.cmd for CPU mode.'
    }
    $python = $null
    foreach ($relative in @("runtime\$Mode\python.exe", ".runtime-env\auto-$Mode\python.exe", ".runtime-env\$Mode\Scripts\python.exe")) {
        $candidate = Join-Path $projectRoot $relative
        if (-not (Test-Path -LiteralPath $candidate)) { continue }
        try {
            & $candidate (Join-Path $PSScriptRoot 'portable_runtime.py') verify-runtime --mode $Mode *> $null
            if ($LASTEXITCODE -eq 0) { $python = $candidate; break }
        } catch { continue }
    }
    if (-not $CheckOnly -and (-not $python -or $python -eq (Join-Path $projectRoot ".runtime-env\auto-$Mode\python.exe"))) {
        $python = Initialize-DownloadedRuntime -ProjectRoot $projectRoot -Mode $Mode
    }
    if (-not $python) { throw 'This mode is not set up yet. Run.cmd downloads the CPU runtime automatically.' }
    & $python (Join-Path $PSScriptRoot 'portable_runtime.py') verify-files
    if ($LASTEXITCODE -ne 0) { throw 'Bundled model verification failed.' }
    if (-not $CheckOnly) {
        $device = if ($Mode -eq 'gpu') { 'cuda' } else { 'cpu' }
        & $python -m chokepoint doctor --config (Join-Path $projectRoot 'config.example.yaml') --device $device
        if ($LASTEXITCODE -ne 0) { throw 'Model execution failed. Check the driver and selected hardware mode.' }
    }
    Write-Host "$Mode runtime is ready. Double-click Run.cmd." -ForegroundColor Green
    exit 0
} catch {
    Write-Host $_.Exception.Message -ForegroundColor Red
    exit 1
}
