param(
    [int]$Port = 8765,
    [switch]$NoBrowser,
    [ValidateSet('', 'cpu', 'gpu')][string]$Mode = '',
    [ValidateSet('', 'auto', 'cpu', 'cuda')][string]$Device = ''
)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

function Test-NvidiaHardware {
    return Test-BootstrapNvidiaHardware
}

function Find-ReadyRuntime([string]$Root, [string]$RuntimeMode) {
    foreach ($relative in @("runtime\$RuntimeMode\python.exe", ".runtime-env\auto-$RuntimeMode\python.exe", ".runtime-env\$RuntimeMode\Scripts\python.exe")) {
        $candidate = Join-Path $Root $relative
        if (-not (Test-Path -LiteralPath $candidate)) { continue }
        try {
            & $candidate (Join-Path $Root 'scripts\portable_runtime.py') verify-runtime --mode $RuntimeMode *> $null
            if ($LASTEXITCODE -eq 0) { return $candidate }
        } catch { continue }
    }
    return $null
}

try {
    if ($Port -lt 1 -or $Port -gt 65535) { throw 'Choose a port between 1 and 65535.' }
    $projectRoot = Split-Path -Parent $PSScriptRoot
    Set-Location -LiteralPath $projectRoot
    . (Join-Path $PSScriptRoot 'bootstrap_windows.ps1') -LibraryOnly
    if (-not $Mode) { $Mode = if ($Device -eq 'cuda') { 'gpu' } else { 'cpu' } }
    if ($Mode -eq 'cpu' -and $Device -eq 'cuda') { throw 'CUDA requires GPU mode.' }
    if ($Mode -eq 'gpu' -and -not (Test-NvidiaHardware)) {
        throw 'CUDA requires an NVIDIA GPU with a working driver. Use Run.cmd for CPU mode.'
    }
    $python = Find-ReadyRuntime $projectRoot $Mode
    if (-not $python -or $python -eq (Join-Path $projectRoot ".runtime-env\auto-$Mode\python.exe")) {
        Write-Host "Preparing $Mode runtime. First use downloads dependencies; later launches reuse them."
        $python = Initialize-DownloadedRuntime -ProjectRoot $projectRoot -Mode $Mode
    }
    $runArgs = @((Join-Path $PSScriptRoot 'portable_runtime.py'), 'run', '--port', [string]$Port, '--mode', $Mode)
    if ($Device) { $runArgs += @('--device', $Device) }
    if ($NoBrowser) { $runArgs += '--no-browser' }
    & $python @runArgs
    exit $LASTEXITCODE
} catch {
    Write-Host $_.Exception.Message -ForegroundColor Red
    exit 1
}
