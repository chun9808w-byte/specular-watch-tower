"""Exercise PowerShell's first-run installer without network or native installers."""

# ruff: noqa: E501 -- Keep embedded PowerShell fixture statements intact.

import hashlib
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows bootstrap")
PROJECT = Path(__file__).resolve().parents[1]
BOOTSTRAP = PROJECT / "scripts/bootstrap_windows.ps1"


def ps_quote(value):
    return "'" + str(value).replace("'", "''") + "'"


def run_powershell(tmp_path, body):
    script = tmp_path / "bootstrap test.ps1"
    script.write_text(
        "$ErrorActionPreference='Stop'\n"
        "$projectRoot='caller value'\n"
        f". {ps_quote(BOOTSTRAP)} -LibraryOnly\n"
        "if ($projectRoot -ne 'caller value') { throw 'Dot-source overwrote caller root' }\n"
        + body,
        encoding="utf-8",
    )
    result = subprocess.run(
        ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script)],
        capture_output=True,
        text=True,
        timeout=25,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    output = [line[7:] for line in result.stdout.splitlines() if line.startswith("RESULT=")]
    assert len(output) == 1, result.stdout
    return json.loads(output[0])


@pytest.fixture
def bootstrap_project(tmp_path):
    root = tmp_path / "project with spaces"
    (root / "scripts").mkdir(parents=True)
    shutil.copyfile(PROJECT / "scripts/bootstrap_downloads.json", root / "scripts/bootstrap_downloads.json")
    for filename in (
        "requirements-dashboard-cpu.lock.txt", "requirements-gpu.lock.txt",
        "requirements-tensorrt.lock.txt",
    ):
        (root / filename).write_text(f"# fixture {filename}\nfixture-package==1\n", encoding="utf-8")
    return root


STUB_RUNTIME = r"""
$script:Downloads=0; $script:BaseInstalls=0; $script:TrtInstalls=0
$script:FailBase=$false; $script:FailTrt=$false
function Assert-BootstrapWindows { }
function Initialize-BootstrapVcRuntime { param($CacheDirectory,$Url) }
function Test-BootstrapInterpreter { param($Python) return (Test-Path -LiteralPath $Python) }
function Test-BootstrapPip {
    param($Python,$Version)
    return (Test-Path -LiteralPath (Join-Path (Split-Path $Python) 'Lib\site-packages\pip\__init__.py'))
}
function Get-BootstrapDownload { param($CacheDirectory,$Entry) $script:Downloads++; return $Entry.filename }
function Expand-BootstrapArchive {
    param($ArchivePath,$Destination,$RuntimeRoot)
    New-Item -ItemType Directory -Path $Destination -Force | Out-Null
    if ($ArchivePath -like '*.zip') {
        [IO.File]::WriteAllText((Join-Path $Destination 'python.exe'),'fixture')
        [IO.File]::WriteAllText((Join-Path $Destination 'python311._pth'),'import site')
    } else {
        New-Item -ItemType Directory -Path (Join-Path $Destination 'pip') -Force | Out-Null
        [IO.File]::WriteAllText((Join-Path $Destination 'pip\__init__.py'),'fixture')
    }
}
function Test-BootstrapDependencies {
    param($Python,$Mode,[switch]$WithTensorRT)
    $name=if($WithTensorRT){'trt-installed.txt'}else{'base-installed.txt'}
    return (Test-Path -LiteralPath (Join-Path (Split-Path $Python) $name))
}
function Invoke-BootstrapPython {
    param($Python,[string[]]$Arguments,$Step)
    if ($Arguments -contains 'install') {
        if ($Arguments[-1] -like '*requirements-tensorrt.lock.txt') {
            $script:TrtInstalls++
            if ($Arguments -notcontains '--no-deps') { throw 'TensorRT must not alter CUDA dependencies' }
            if ($Arguments -notcontains '--force-reinstall') { throw 'TensorRT repairs must replace incomplete installed files' }
            [IO.File]::WriteAllText((Join-Path (Split-Path $Python) 'trt-installed.txt'),'partial')
            if ($script:FailTrt) { throw 'fixture TensorRT download failure' }
        } else {
            $script:BaseInstalls++
            if ($Arguments -notcontains '--only-binary=:all:' -or $Arguments -notcontains '--isolated') {
                throw 'Expected isolated wheel-only installation'
            }
            [IO.File]::WriteAllText((Join-Path (Split-Path $Python) 'base-installed.txt'),'partial')
            if ($script:FailBase) { throw 'fixture interrupted installation' }
        }
    }
}
"""


def test_first_launch_installs_once_and_warm_launch_reuses_libraries(tmp_path, bootstrap_project):
    data = run_powershell(tmp_path, STUB_RUNTIME + f"\n$fixture={ps_quote(bootstrap_project)}\n" + r"""
$first=Initialize-DownloadedRuntime -ProjectRoot $fixture -Mode gpu
$second=Initialize-DownloadedRuntime -ProjectRoot $fixture -Mode gpu
if ($first -isnot [string] -or $second -ne $first) { throw 'Runtime must return only its Python path' }
$pth=[IO.File]::ReadAllText((Join-Path (Split-Path $first) 'python311._pth'))
$ready=Get-Content -LiteralPath (Join-Path (Split-Path $first) 'ready.json') -Raw | ConvertFrom-Json
Write-Output ('RESULT='+(@{downloads=$script:Downloads;base=$script:BaseInstalls;trt=$script:TrtInstalls;pth=$pth;ready=$ready} | ConvertTo-Json -Compress))
""")
    assert data["downloads"] == 2
    assert data["base"] == 1
    assert data["trt"] == 0
    assert data["pth"].splitlines() == ["python311.zip", ".", "Lib/site-packages", "../../src"]
    assert len(data["ready"]["base_fingerprint"]) == 64
    assert "tensorrt_fingerprint" not in data["ready"]


@pytest.mark.parametrize("variant,expected", [
    ("working", True), ("missing", False), ("failed", False), ("no_gpu", False),
])
def test_nvidia_detection_requires_a_working_driver_and_a_reported_gpu(tmp_path, variant, expected):
    data = run_powershell(tmp_path, f"$variant={ps_quote(variant)}\n" + r"""
function Get-Command {
    param($Name,$ErrorAction)
    if ($variant -eq 'missing') { return $null }
    return [pscustomobject]@{Source='Get-FixtureGpuNames'}
}
function Get-FixtureGpuNames {
    $global:LASTEXITCODE=if($variant -eq 'failed'){1}else{0}
    if ($variant -eq 'no_gpu') { return '' }
    return 'NVIDIA fixture GPU'
}
Write-Output ('RESULT='+(@{ready=(Test-BootstrapNvidiaHardware)} | ConvertTo-Json -Compress))
""")
    assert data["ready"] is expected


def test_python_only_transfer_bootstrap_does_not_install_application(tmp_path, bootstrap_project):
    data = run_powershell(tmp_path, STUB_RUNTIME + f"\n$fixture={ps_quote(bootstrap_project)}\n" + r"""
$python=Initialize-DownloadedPython -ProjectRoot $fixture
Write-Output ('RESULT='+(@{downloads=$script:Downloads;base=$script:BaseInstalls;trt=$script:TrtInstalls;python=$python;ready=(Test-Path -LiteralPath (Join-Path (Split-Path $python) 'ready.json'))} | ConvertTo-Json -Compress))
""")
    assert data["downloads"] == 2
    assert data["base"] == data["trt"] == 0
    assert not data["ready"]
    assert Path(data["python"]) == bootstrap_project / ".runtime-env/auto-cpu/python.exe"


def test_legacy_ready_marker_reuses_runtime_without_tensorrt_lockfile(tmp_path, bootstrap_project):
    data = run_powershell(tmp_path, STUB_RUNTIME + f"\n$fixture={ps_quote(bootstrap_project)}\n" + r"""
$python=Initialize-DownloadedRuntime -ProjectRoot $fixture -Mode gpu
$readyPath=Join-Path (Split-Path $python) 'ready.json'
$ready=Read-BootstrapReady $readyPath
$ready.tensorrt_fingerprint='legacy-installed-sdk'
Write-BootstrapReady $readyPath $ready
Remove-Item -LiteralPath (Join-Path $fixture 'requirements-tensorrt.lock.txt')
$python=Initialize-DownloadedRuntime -ProjectRoot $fixture -Mode gpu
Write-Output ('RESULT='+(@{base=$script:BaseInstalls;trt=$script:TrtInstalls} | ConvertTo-Json -Compress))
""")
    assert data == {"base": 1, "trt": 0}


@pytest.mark.parametrize("arguments,mode", [([], "cpu"), (["-Device", "cuda"], "gpu")])
def test_launcher_uses_cpu_on_nvidia_unless_cuda_is_explicit(tmp_path, arguments, mode):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    shutil.copyfile(PROJECT / "scripts/run_windows.ps1", scripts / "run_windows.ps1")
    (scripts / "bootstrap_windows.ps1").write_text(
        "param([switch]$LibraryOnly)\n"
        "function Test-BootstrapNvidiaHardware { return $true }\n"
        "function Initialize-DownloadedRuntime { param($ProjectRoot,$Mode) "
        f"Write-Host ('SELECTED='+$Mode); return {ps_quote(sys.executable)} }}\n",
        encoding="utf-8",
    )
    (scripts / "portable_runtime.py").write_text("pass\n", encoding="utf-8")
    result = subprocess.run(
        ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
         str(scripts / "run_windows.ps1"), *arguments],
        capture_output=True, text=True, timeout=25, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"SELECTED={mode}" in result.stdout


def test_retired_bootstrap_option_cannot_download_tensorrt(tmp_path, bootstrap_project):
    data = run_powershell(tmp_path, STUB_RUNTIME + f"\n$fixture={ps_quote(bootstrap_project)}\n" + r"""
$rejected=$false
try { Initialize-DownloadedRuntime -ProjectRoot $fixture -Mode gpu -WithTensorRT | Out-Null }
catch { $rejected=$true }
Write-Output ('RESULT='+(@{rejected=$rejected;downloads=$script:Downloads;trt=$script:TrtInstalls} | ConvertTo-Json -Compress))
""")
    assert data == {"rejected": True, "downloads": 0, "trt": 0}


def test_interrupted_base_install_and_changed_lockfile_are_retried(tmp_path, bootstrap_project):
    data = run_powershell(tmp_path, STUB_RUNTIME + f"\n$fixture={ps_quote(bootstrap_project)}\n" + r"""
$script:FailBase=$true
try { Initialize-DownloadedRuntime -ProjectRoot $fixture -Mode cpu | Out-Null } catch { }
$script:FailBase=$false
$python=Initialize-DownloadedRuntime -ProjectRoot $fixture -Mode cpu
$afterRetry=$script:BaseInstalls
[IO.File]::AppendAllText((Join-Path $fixture 'requirements-dashboard-cpu.lock.txt'),'new-pin==2')
$python=Initialize-DownloadedRuntime -ProjectRoot $fixture -Mode cpu
Write-Output ('RESULT='+(@{afterRetry=$afterRetry;base=$script:BaseInstalls;downloads=$script:Downloads} | ConvertTo-Json -Compress))
""")
    assert data["afterRetry"] == 2
    assert data["base"] == 3
    assert data["downloads"] == 2


def test_download_cache_hashes_reused_files_and_replaces_corruption(tmp_path):
    cache = tmp_path / ".runtime-env/downloads"
    cache.mkdir(parents=True)
    content = b"verified fixture download"
    cached = cache / "python.zip"
    cached.write_bytes(content)
    digest = hashlib.sha256(content).hexdigest()
    data = run_powershell(tmp_path, f"""
$entry=[pscustomobject]@{{filename='python.zip';url='https://www.python.org/fixture';sha256='{digest}';bytes={len(content)}}}
$cache={ps_quote(cache)}
$script:count=0
function Receive-BootstrapFile {{ param($Url,$Destination) $script:count++; [IO.File]::WriteAllBytes($Destination,[Text.Encoding]::UTF8.GetBytes('verified fixture download')) }}
$first=Get-BootstrapDownload $cache $entry
$afterReuse=$script:count
[IO.File]::WriteAllText($first,'corrupt')
$second=Get-BootstrapDownload $cache $entry
Write-Output ('RESULT='+(@{{reuse=$afterReuse;downloads=$script:count;valid=(Test-BootstrapDownload $second $entry.sha256 $entry.bytes)}} | ConvertTo-Json -Compress))
""")
    assert data == {"reuse": 0, "downloads": 1, "valid": True}


def test_failed_download_hash_never_publishes_or_leaves_partial_file(tmp_path):
    cache = tmp_path / ".runtime-env/downloads"
    data = run_powershell(tmp_path, f"""
$entry=[pscustomobject]@{{filename='python.zip';url='https://www.python.org/fixture';sha256='{'0' * 64}';bytes=3}}
function Receive-BootstrapFile {{ param($Url,$Destination) [IO.File]::WriteAllText($Destination,'bad') }}
$failed=$false
try {{ Get-BootstrapDownload {ps_quote(cache)} $entry | Out-Null }} catch {{ $failed=$true }}
Write-Output ('RESULT='+(@{{failed=$failed;files=@(Get-ChildItem -LiteralPath {ps_quote(cache)}).Count}} | ConvertTo-Json -Compress))
""")
    assert data == {"failed": True, "files": 0}


def test_archive_and_managed_runtime_reject_paths_outside_the_runtime(tmp_path):
    archive = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(archive, "w") as target:
        target.writestr("../../escaped.py", "unsafe")
    root = tmp_path / ".runtime-env"
    data = run_powershell(tmp_path, f"""
$archiveRejected=$false; $pathRejected=$false
try {{ Expand-BootstrapArchive {ps_quote(archive)} {ps_quote(root / 'auto-cpu')} {ps_quote(root)} }} catch {{ $archiveRejected=$true }}
try {{ Assert-BootstrapManagedPath {ps_quote(root)} {ps_quote(tmp_path / 'outside/python.exe')} }} catch {{ $pathRejected=$true }}
Write-Output ('RESULT='+(@{{archive=$archiveRejected;path=$pathRejected}} | ConvertTo-Json -Compress))
""")
    assert data == {"archive": True, "path": True}
    assert not (tmp_path / "escaped.py").exists()


@pytest.mark.parametrize("exit_code", [0, 1638, 3010])
def test_vc_installer_uses_hidden_window_and_accepts_documented_success_codes(tmp_path, exit_code):
    data = run_powershell(tmp_path, f"""
function Start-Process {{
    param($FilePath,$ArgumentList,[switch]$Wait,[switch]$PassThru,$WindowStyle)
    if ($WindowStyle -ne 'Hidden' -or -not $Wait -or -not $PassThru) {{ throw 'Unexpected process launch' }}
    if (($ArgumentList -join ' ') -ne '/install /quiet /norestart') {{ throw 'Unexpected installer flags' }}
    return [pscustomobject]@{{ExitCode={exit_code}}}
}}
Invoke-BootstrapVcInstaller 'fixture.exe'
Write-Output 'RESULT={{"ok":true}}'
""")
    assert data == {"ok": True}


def test_unsigned_vc_download_is_rejected_before_installation(tmp_path):
    cache = tmp_path / ".runtime-env/downloads"
    data = run_powershell(tmp_path, f"""
function Test-BootstrapVcRuntime {{ return $false }}
function Test-BootstrapMicrosoftSignature {{ param($Path) return $false }}
function Receive-BootstrapFile {{ param($Url,$Destination) [IO.File]::WriteAllText($Destination,'unsigned') }}
function Invoke-BootstrapVcInstaller {{ throw 'Must never execute unsigned content' }}
$failed=$false
try {{ Initialize-BootstrapVcRuntime {ps_quote(cache)} 'https://aka.ms/vs/17/release/vc_redist.x64.exe' }} catch {{ $failed=$_.Exception.Message -like '*Microsoft signature*' }}
Write-Output ('RESULT='+(@{{failed=$failed;files=@(Get-ChildItem -LiteralPath {ps_quote(cache)}).Count}} | ConvertTo-Json -Compress))
""")
    assert data == {"failed": True, "files": 0}
