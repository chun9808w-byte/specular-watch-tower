param(
    [switch]$LibraryOnly,
    [ValidateSet('cpu', 'gpu')][string]$BootstrapMode = 'cpu'
)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

function Assert-BootstrapWindows {
    $architecture = $env:PROCESSOR_ARCHITEW6432
    if (-not $architecture) { $architecture = $env:PROCESSOR_ARCHITECTURE }
    if ([Environment]::OSVersion.Platform -ne 'Win32NT' -or
        -not [Environment]::Is64BitOperatingSystem -or $architecture -ne 'AMD64') {
        throw 'This package requires Windows 10/11 on an x64 Intel or AMD computer.'
    }
    if (-not [Environment]::Is64BitProcess) {
        throw 'Start this package with 64-bit Windows PowerShell.'
    }
}

function Test-BootstrapNvidiaHardware {
    $smi = Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue
    if (-not $smi) { return $false }
    try {
        $names = & $smi.Source --query-gpu=name --format=csv,noheader 2>$null
        return ($LASTEXITCODE -eq 0 -and [bool]($names | Where-Object { $_.Trim() }))
    } catch { return $false }
}

function Assert-BootstrapManagedPath([string]$RuntimeRoot, [string]$Target) {
    $root = [IO.Path]::GetFullPath($RuntimeRoot).TrimEnd('\', '/')
    $path = [IO.Path]::GetFullPath($Target)
    $prefix = $root + [IO.Path]::DirectorySeparatorChar
    if ($path -ne $root -and -not $path.StartsWith($prefix, [StringComparison]::OrdinalIgnoreCase)) {
        throw 'Runtime setup target is outside the project runtime directory.'
    }
    $current = $root
    $parts = @('')
    if ($path.Length -gt $root.Length) { $parts += $path.Substring($prefix.Length).Split([char[]]'\/') }
    foreach ($part in $parts) {
        if ($part) { $current = Join-Path $current $part }
        if (Test-Path -LiteralPath $current) {
            $item = Get-Item -LiteralPath $current -Force
            if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) {
                throw 'Runtime setup cannot write through linked files or directories.'
            }
        }
    }
}

function Get-BootstrapCatalog([string]$ProjectRoot) {
    $catalog = Get-Content -LiteralPath (Join-Path $ProjectRoot 'scripts\bootstrap_downloads.json') -Raw | ConvertFrom-Json
    if ($catalog.format -ne 1) { throw 'Unsupported runtime download catalog.' }
    foreach ($entry in @($catalog.python, $catalog.pip)) {
        $uri = [Uri]$entry.url
        if ($uri.Scheme -ne 'https' -or $uri.Host -notin @('www.python.org', 'files.pythonhosted.org') -or
            $entry.sha256 -notmatch '^[a-fA-F0-9]{64}$' -or [long]$entry.bytes -le 0 -or
            [IO.Path]::GetFileName([string]$entry.filename) -ne $entry.filename) {
            throw 'Invalid pinned runtime download catalog.'
        }
    }
    if ($catalog.python.version -ne '3.11.9' -or
        $catalog.vc_redist_url -ne 'https://aka.ms/vs/17/release/vc_redist.x64.exe') {
        throw 'Unexpected Python or Visual C++ runtime download.'
    }
    return $catalog
}

function Test-BootstrapDownload([string]$Path, [string]$Sha256, [long]$Bytes) {
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) { return $false }
    if ((Get-Item -LiteralPath $Path).Length -ne $Bytes) { return $false }
    $hash = [Security.Cryptography.SHA256]::Create()
    $stream = [IO.File]::OpenRead($Path)
    try { return ([BitConverter]::ToString($hash.ComputeHash($stream))).Replace('-', '') -eq $Sha256 }
    finally { $stream.Dispose(); $hash.Dispose() }
}

function Receive-BootstrapFile([string]$Url, [string]$Destination) {
    [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
    Invoke-WebRequest -UseBasicParsing -Uri $Url -OutFile $Destination
}

function Get-BootstrapDownload([string]$CacheDirectory, $Entry) {
    $path = Join-Path $CacheDirectory ([string]$Entry.filename)
    Assert-BootstrapManagedPath $CacheDirectory $path
    if (Test-BootstrapDownload $path $Entry.sha256 $Entry.bytes) { return $path }
    New-Item -ItemType Directory -Path $CacheDirectory -Force | Out-Null
    $partial = $path + '.' + [Guid]::NewGuid().ToString('N') + '.partial'
    try {
        Write-Host "Downloading $($Entry.filename)..."
        Receive-BootstrapFile $Entry.url $partial
        if (-not (Test-BootstrapDownload $partial $Entry.sha256 $Entry.bytes)) {
            throw "Downloaded $($Entry.filename) failed its SHA-256/size check. Run again to retry."
        }
        Move-Item -LiteralPath $partial -Destination $path -Force
        return $path
    } catch {
        throw "Runtime download failed. Check the internet/proxy connection, then run again. $($_.Exception.Message)"
    } finally {
        if (Test-Path -LiteralPath $partial) { Remove-Item -LiteralPath $partial -Force }
    }
}

function Expand-BootstrapArchive([string]$ArchivePath, [string]$Destination, [string]$RuntimeRoot) {
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $destinationRoot = [IO.Path]::GetFullPath($Destination).TrimEnd('\', '/') + [IO.Path]::DirectorySeparatorChar
    Assert-BootstrapManagedPath $RuntimeRoot $Destination
    New-Item -ItemType Directory -Path $Destination -Force | Out-Null
    $archive = [IO.Compression.ZipFile]::OpenRead($ArchivePath)
    try {
        foreach ($entry in $archive.Entries) {
            $target = [IO.Path]::GetFullPath((Join-Path $Destination $entry.FullName))
            if (-not $target.StartsWith($destinationRoot, [StringComparison]::OrdinalIgnoreCase) -or
                (($entry.ExternalAttributes -shr 16) -band 0xF000) -eq 0xA000) {
                throw 'Unsafe path in the runtime archive.'
            }
            Assert-BootstrapManagedPath $RuntimeRoot $target
            if (-not $entry.Name) {
                New-Item -ItemType Directory -Path $target -Force | Out-Null
                continue
            }
            New-Item -ItemType Directory -Path ([IO.Path]::GetDirectoryName($target)) -Force | Out-Null
            $incoming = $entry.Open()
            try {
                $outgoing = [IO.File]::Open($target, [IO.FileMode]::Create, [IO.FileAccess]::Write)
                try { $incoming.CopyTo($outgoing) } finally { $outgoing.Dispose() }
            } finally { $incoming.Dispose() }
        }
    } finally { $archive.Dispose() }
}

function Test-BootstrapVcRuntime {
    $system = Join-Path $env:SystemRoot 'System32'
    return ((Test-Path -LiteralPath (Join-Path $system 'msvcp140.dll')) -and
        (Test-Path -LiteralPath (Join-Path $system 'vcruntime140_1.dll')))
}

function Test-BootstrapMicrosoftSignature([string]$Path) {
    $signature = Get-AuthenticodeSignature -LiteralPath $Path
    return ($signature.Status -eq 'Valid' -and $null -ne $signature.SignerCertificate -and
        $signature.SignerCertificate.Subject -match '(^|,\s*)O=Microsoft Corporation(,|$)')
}

function Invoke-BootstrapVcInstaller([string]$Installer) {
    $process = Start-Process -FilePath $Installer -ArgumentList @('/install', '/quiet', '/norestart') -Wait -PassThru -WindowStyle Hidden
    if ($process.ExitCode -notin @(0, 1638, 3010)) {
        throw "Microsoft Visual C++ runtime installation failed (exit $($process.ExitCode))."
    }
}

function Initialize-BootstrapVcRuntime([string]$CacheDirectory, [string]$Url) {
    if (Test-BootstrapVcRuntime) { return }
    $installer = Join-Path $CacheDirectory 'vc_redist.x64.exe'
    Assert-BootstrapManagedPath $CacheDirectory $installer
    New-Item -ItemType Directory -Path $CacheDirectory -Force | Out-Null
    if (-not (Test-Path -LiteralPath $installer) -or -not (Test-BootstrapMicrosoftSignature $installer)) {
        $partial = $installer + '.' + [Guid]::NewGuid().ToString('N') + '.partial'
        try {
            Write-Host 'Downloading the Microsoft Visual C++ x64 runtime...'
            Receive-BootstrapFile $Url $partial
            if (-not (Test-BootstrapMicrosoftSignature $partial)) {
                throw 'The Visual C++ installer does not have a valid Microsoft signature.'
            }
            Move-Item -LiteralPath $partial -Destination $installer -Force
        } finally {
            if (Test-Path -LiteralPath $partial) { Remove-Item -LiteralPath $partial -Force }
        }
    }
    Write-Host 'Installing the Microsoft Visual C++ x64 runtime. Windows may request administrator approval.'
    Invoke-BootstrapVcInstaller $installer
    if (-not (Test-BootstrapVcRuntime)) {
        throw 'Visual C++ x64 runtime DLLs are still missing. Restart Windows, then run this package again.'
    }
}

function Invoke-BootstrapPython([string]$Python, [string[]]$Arguments, [string]$Step) {
    & $Python @Arguments | Out-Host
    if ($LASTEXITCODE -ne 0) { throw "$Step failed (exit $LASTEXITCODE). Run again to retry." }
}

function Test-BootstrapInterpreter([string]$Python) {
    if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) { return $false }
    try {
        $code = 'import pathlib,struct,sys; assert sys.version_info[:3]==(3,11,9) and struct.calcsize(chr(80))==8 and sys.flags.isolated; assert pathlib.Path(sys.executable).resolve()==pathlib.Path(sys.argv[1]).resolve()'
        & $Python '-c' $code $Python *> $null
        return $LASTEXITCODE -eq 0
    } catch { return $false }
}

function Test-BootstrapDependencies([string]$Python, [string]$Mode) {
    try {
        $distribution = if ($Mode -eq 'gpu') { 'onnxruntime-gpu,onvif-zeep-async' } else { 'onnxruntime,onvif-zeep-async' }
        $code = 'import importlib.metadata as m,importlib.util as u,sys; assert all(m.version(v) for v in sys.argv[1].split(chr(44))); assert all(u.find_spec(v) is not None for v in sys.argv[2:])'
        $modules = @('numpy', 'cv2', 'fastapi', 'uvicorn', 'supervision', 'onnxruntime', 'pydantic', 'yaml', 'psutil', 'onvif', 'zeep')
        $probeArguments = @('-c', $code, $distribution) + $modules
        & $Python @probeArguments *> $null
        return $LASTEXITCODE -eq 0
    } catch { return $false }
}

function Test-BootstrapPip([string]$Python, [string]$Version) {
    try {
        & $Python '-c' 'import pip,sys; assert pip.__version__==sys.argv[1]' $Version *> $null
        return $LASTEXITCODE -eq 0
    } catch { return $false }
}

function Get-BootstrapFingerprint([string]$LockPath, [string]$Salt) {
    $hash = [Security.Cryptography.SHA256]::Create()
    try {
        $saltBytes = [Text.Encoding]::UTF8.GetBytes($Salt + "`n")
        $bytes = $saltBytes + [IO.File]::ReadAllBytes($LockPath)
        return ([BitConverter]::ToString($hash.ComputeHash($bytes))).Replace('-', '').ToLowerInvariant()
    } finally { $hash.Dispose() }
}

function Write-BootstrapReady([string]$Path, $State) {
    $temporary = $Path + '.' + [Guid]::NewGuid().ToString('N') + '.tmp'
    try {
        [IO.File]::WriteAllText($temporary, ($State | ConvertTo-Json), [Text.UTF8Encoding]::new($false))
        Move-Item -LiteralPath $temporary -Destination $Path -Force
    } finally {
        if (Test-Path -LiteralPath $temporary) { Remove-Item -LiteralPath $temporary -Force }
    }
}

function Read-BootstrapReady([string]$Path) {
    if (Test-Path -LiteralPath $Path) {
        try {
            $state = Get-Content -LiteralPath $Path -Raw | ConvertFrom-Json
            $fields = @('format', 'mode', 'base_fingerprint')
            if (@($fields | Where-Object { $_ -notin $state.PSObject.Properties.Name }).Count -eq 0) {
                return @{ format = $state.format; mode = $state.mode;
                    base_fingerprint = $state.base_fingerprint }
            }
        } catch { }
    }
    return $null
}

function Initialize-BootstrapPythonCore([string]$ProjectRoot, [string]$Mode, $Catalog) {
    # Caller owns this mode's setup lock. This core is also used by Transfer.cmd,
    # which needs Python's standard library without installing the application.
    $runtimeRoot = Join-Path $ProjectRoot '.runtime-env'
    $runtimePath = Join-Path $runtimeRoot "auto-$Mode"
    $cache = Join-Path $runtimeRoot 'downloads'
    Assert-BootstrapManagedPath $runtimeRoot $runtimePath
    Assert-BootstrapManagedPath $runtimeRoot $cache
    Initialize-BootstrapVcRuntime $cache $Catalog.vc_redist_url
    New-Item -ItemType Directory -Path $runtimePath -Force | Out-Null
    $python = Join-Path $runtimePath 'python.exe'
    $pth = Join-Path $runtimePath 'python311._pth'
    Assert-BootstrapManagedPath $runtimeRoot $python
    Assert-BootstrapManagedPath $runtimeRoot $pth
    $searchPath = "python311.zip`n.`nLib/site-packages`n../../src`n"
    [IO.File]::WriteAllText($pth, $searchPath, [Text.Encoding]::ASCII)
    if (-not (Test-BootstrapInterpreter $python)) {
        $pythonArchive = Get-BootstrapDownload $cache $Catalog.python
        Expand-BootstrapArchive $pythonArchive $runtimePath $runtimeRoot
        [IO.File]::WriteAllText($pth, $searchPath, [Text.Encoding]::ASCII)
        if (-not (Test-BootstrapInterpreter $python)) { throw 'The downloaded Python runtime could not start.' }
    }
    if (-not (Test-BootstrapPip $python $Catalog.pip.version)) {
        $sitePackages = Join-Path $runtimePath 'Lib\site-packages'
        Assert-BootstrapManagedPath $runtimeRoot $sitePackages
        $pipArchive = Get-BootstrapDownload $cache $Catalog.pip
        Expand-BootstrapArchive $pipArchive $sitePackages $runtimeRoot
        if (-not (Test-BootstrapPip $python $Catalog.pip.version)) { throw 'The pinned pip installer could not start.' }
    }
    return $python
}

function Initialize-DownloadedPython {
    param(
        [Parameter(Mandatory=$true)][string]$ProjectRoot,
        [ValidateSet('cpu', 'gpu')][string]$Mode = 'cpu'
    )
    Assert-BootstrapWindows
    $Mode = $Mode.ToLowerInvariant()
    $ProjectRoot = [IO.Path]::GetFullPath($ProjectRoot)
    $runtimeRoot = Join-Path $ProjectRoot '.runtime-env'
    Assert-BootstrapManagedPath $runtimeRoot $runtimeRoot
    New-Item -ItemType Directory -Path $runtimeRoot -Force | Out-Null
    $lockPath = Join-Path $runtimeRoot "bootstrap-$Mode.lock"
    Assert-BootstrapManagedPath $runtimeRoot $lockPath
    try { $setupLock = [IO.File]::Open($lockPath, [IO.FileMode]::OpenOrCreate, [IO.FileAccess]::ReadWrite, [IO.FileShare]::None) }
    catch { throw 'Another window is preparing this runtime. Wait for it to finish, then retry.' }
    try { return Initialize-BootstrapPythonCore $ProjectRoot $Mode (Get-BootstrapCatalog $ProjectRoot) }
    finally { $setupLock.Dispose() }
}

function Initialize-DownloadedRuntime {
    param(
        [Parameter(Mandatory=$true)][string]$ProjectRoot,
        [ValidateSet('cpu', 'gpu')][string]$Mode = 'cpu'
    )
    Assert-BootstrapWindows
    $Mode = $Mode.ToLowerInvariant()
    $ProjectRoot = [IO.Path]::GetFullPath($ProjectRoot)
    $runtimeRoot = Join-Path $ProjectRoot '.runtime-env'
    $runtimePath = Join-Path $runtimeRoot "auto-$Mode"
    $cache = Join-Path $runtimeRoot 'downloads'
    Assert-BootstrapManagedPath $runtimeRoot $runtimePath
    Assert-BootstrapManagedPath $runtimeRoot $cache
    $catalog = Get-BootstrapCatalog $ProjectRoot
    $lockName = if ($Mode -eq 'gpu') { 'requirements-gpu.lock.txt' } else { 'requirements-dashboard-cpu.lock.txt' }
    $lock = Join-Path $ProjectRoot $lockName
    $baseFingerprint = Get-BootstrapFingerprint $lock ("bootstrap-v1|" + $Mode + '|' + $catalog.python.sha256 + '|' + $catalog.pip.sha256)
    New-Item -ItemType Directory -Path $runtimeRoot -Force | Out-Null
    $lockPath = Join-Path $runtimeRoot "bootstrap-$Mode.lock"
    Assert-BootstrapManagedPath $runtimeRoot $lockPath
    try { $setupLock = [IO.File]::Open($lockPath, [IO.FileMode]::OpenOrCreate, [IO.FileAccess]::ReadWrite, [IO.FileShare]::None) }
    catch { throw 'Another window is preparing this runtime. Keep that window open until it finishes, then retry.' }
    try {
        $python = Initialize-BootstrapPythonCore $ProjectRoot $Mode $catalog
        $readyPath = Join-Path $runtimePath 'ready.json'
        Assert-BootstrapManagedPath $runtimeRoot $readyPath
        $ready = Read-BootstrapReady $readyPath
        $baseReady = $null -ne $ready -and $ready.format -eq 1 -and $ready.mode -eq $Mode -and $ready.base_fingerprint -eq $baseFingerprint
        if ($baseReady) { $baseReady = Test-BootstrapDependencies $python $Mode }
        if (-not $baseReady) {
            # An interrupted repair must not leave a previous success marker
            # making the partially installed environment appear complete.
            $ready = @{ format = 1; mode = $Mode; base_fingerprint = '' }
            Write-BootstrapReady $readyPath $ready
            Write-Host "Installing $Mode application libraries. Downloads are needed only for the first setup or a repair."
            Invoke-BootstrapPython $python @('-m', 'pip', '--isolated', 'install', '--disable-pip-version-check', '--only-binary=:all:', '--no-warn-script-location', '--index-url', 'https://pypi.org/simple', '-r', $lock) 'Installing application libraries'
            Invoke-BootstrapPython $python @('-m', 'pip', '--isolated', 'check') 'Checking installed dependencies'
            if (-not (Test-BootstrapDependencies $python $Mode)) { throw 'Application libraries are incomplete. Run again to repair them.' }
            $ready = @{ format = 1; mode = $Mode; base_fingerprint = $baseFingerprint }
            Write-BootstrapReady $readyPath $ready
        }
        return $python
    } finally { $setupLock.Dispose() }
}

if (-not $LibraryOnly) {
    try {
        $bootstrapRoot = Split-Path -Parent $PSScriptRoot
        $bootstrapPython = Initialize-DownloadedRuntime -ProjectRoot $bootstrapRoot -Mode $BootstrapMode
        Write-Host "Runtime ready: $bootstrapPython" -ForegroundColor Green
    } catch {
        Write-Host $_.Exception.Message -ForegroundColor Red
        exit 1
    }
}
