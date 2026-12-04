"""Exercise the actual CMD entry points without installing or starting anything."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows CMD entry points")
PROJECT = Path(__file__).resolve().parents[1]


def invoke(launcher: Path, working: Path, arguments: str = ""):
    command = os.environ.get("COMSPEC") or shutil.which("cmd.exe") or "cmd.exe"
    # CMD does not interpret the C-runtime quote escaping used by list2cmdline.
    # Its /s /c form needs an outer quote pair around the quoted batch path.
    return subprocess.run(
        f'"{command}" /d /s /c ""{launcher}" {arguments}"',
        executable=command,
        cwd=working,
        input="\n\n",
        text=True,
        capture_output=True,
        timeout=20,
        check=False,
    )


@pytest.mark.parametrize("name", ["Run.cmd", "Setup.cmd"])
def test_orphan_launcher_explains_extract_all_instead_of_powershell_error(tmp_path, name):
    partial = tmp_path / "ZIP temporary folder with spaces"
    partial.mkdir()
    launcher = partial / name
    shutil.copyfile(PROJECT / name, launcher)

    result = invoke(launcher, tmp_path)

    assert result.returncode == 1
    output = (result.stdout + result.stderr).lower()
    assert "extract all" in output
    assert "setup.cmd" in output
    assert "run.cmd" in output
    assert "the -file parameter" not in output


@pytest.fixture
def complete_package(tmp_path):
    package = tmp_path / "complete project with spaces"
    (package / "scripts").mkdir(parents=True)
    (package / "src/chokepoint").mkdir(parents=True)
    for name in ("Run.cmd", "Setup.cmd", "Transfer.cmd"):
        shutil.copyfile(PROJECT / name, package / name)
    for name in (
        "pyproject.toml",
        "config.example.yaml",
        "src/chokepoint/__init__.py",
        "scripts/portable_runtime.py",
        "scripts/bootstrap_windows.ps1",
        "scripts/bootstrap_downloads.json",
    ):
        (package / name).write_text("# Launcher fixture only\n", encoding="utf-8")
    return package


@pytest.mark.parametrize("exit_code", [0, 23])
def test_run_forwards_arguments_and_preserves_powershell_exit_code(
    complete_package, tmp_path, exit_code
):
    (complete_package / "scripts/run_windows.ps1").write_text(
        "param([int]$Port=8765, [switch]$NoBrowser)\n"
        'Write-Output "RUN|$Port|$NoBrowser"\n'
        f"exit {exit_code}\n",
        encoding="utf-8",
    )

    result = invoke(complete_package / "Run.cmd", tmp_path, "-Port 18799 -NoBrowser")

    assert result.returncode == exit_code, result.stdout + result.stderr
    assert "RUN|18799|True" in result.stdout
    assert "extract all" not in result.stdout.lower()


@pytest.mark.parametrize("exit_code", [0, 7])
def test_setup_forwards_gpu_mode_and_preserves_powershell_exit_code(
    complete_package, tmp_path, exit_code
):
    (complete_package / "scripts/setup_windows.ps1").write_text(
        "param([string]$Mode='cpu', [switch]$NoPrompt)\n"
        'Write-Output "SETUP|$Mode|$NoPrompt"\n'
        f"exit {exit_code}\n",
        encoding="utf-8",
    )

    result = invoke(complete_package / "Setup.cmd", tmp_path, "gpu -NoPrompt")

    assert result.returncode == exit_code, result.stdout + result.stderr
    assert "SETUP|gpu|True" in result.stdout
    assert "extract all" not in result.stdout.lower()


@pytest.mark.parametrize("script_name", ["run_windows.ps1", "setup_windows.ps1"])
def test_launch_scripts_have_no_sdk_probe_or_install_option(script_name):
    source = (PROJECT / "scripts" / script_name).read_text(encoding="utf-8-sig")
    assert "tensorrt" not in source.lower()
    assert "-WithTensorRT" not in source
    assert "Initialize-DownloadedRuntime" in source


@pytest.mark.parametrize("legacy,target", [
    ("Run-TensorRT.cmd", "run_windows.ps1"),
    ("Setup-CUDA-TensorRT.cmd", "setup_windows.ps1"),
])
def test_legacy_tensorrt_shortcuts_redirect_to_cpu(complete_package, tmp_path, legacy, target):
    shutil.copyfile(PROJECT / legacy, complete_package / legacy)
    (complete_package / "scripts" / target).write_text(
        "param([string]$Mode='cpu')\n"
        'Write-Output "LEGACY|$Mode"\n'
        "exit 0\n", encoding="utf-8",
    )
    result = invoke(complete_package / legacy, tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "LEGACY|cpu" in result.stdout
    assert "TensorRT has been retired" in result.stdout


@pytest.mark.parametrize("clean", [False, True])
def test_transfer_invokes_lightweight_builder_with_separate_optional_arguments(
    complete_package, tmp_path, clean
):
    scripts = complete_package / "scripts"
    shutil.copyfile(PROJECT / "scripts/transfer_windows.ps1", scripts / "transfer_windows.ps1")
    python = str(sys.executable).replace("'", "''")
    (scripts / "bootstrap_windows.ps1").write_text(
        "param([switch]$LibraryOnly)\n"
        "function Initialize-DownloadedPython { param($ProjectRoot,$Mode)\n"
        f"return '{python}'\n}}\n", encoding="utf-8",
    )
    (scripts / "build_installer.py").write_text(
        "import argparse\nparser=argparse.ArgumentParser()\n"
        "parser.add_argument('--include-data', action='store_true')\n"
        "print('INSTALLER_PRIVATE=' + str(parser.parse_args().include_data))\n",
        encoding="utf-8",
    )
    result = invoke(complete_package / "Transfer.cmd", tmp_path, "-Clean" if clean else "")
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"INSTALLER_PRIVATE={not clean}" in result.stdout
