"""Reuse the Windows credential saved by the TIGER PowerShell launcher."""

from os import getenv
from pathlib import Path
from subprocess import run
from sys import platform

_CREDENTIAL_PATH = r"""
$ErrorActionPreference = 'Stop'
$path = Join-Path $env:LOCALAPPDATA 'ml-log-agent-deepseek.credential'
"""

_READ_CREDENTIAL = _CREDENTIAL_PATH + r"""
if (Test-Path -LiteralPath $path -PathType Leaf) {
    $key = (Import-Clixml -LiteralPath $path).GetNetworkCredential().Password
    if ([string]::IsNullOrWhiteSpace($key)) { throw 'The saved credential is empty.' }
    [Console]::Out.Write($key)
}
"""

_SAVE_CREDENTIAL = _CREDENTIAL_PATH + r"""
if ([IO.File]::Exists($path)) { exit }
$secureKey = [Security.SecureString]::new()
foreach ($character in [Console]::In.ReadToEnd().ToCharArray()) {
    $secureKey.AppendChar($character)
}
$secureKey.MakeReadOnly()
$credential = [pscredential]::new('deepseek', $secureKey)
$stagingPath = Join-Path $env:LOCALAPPDATA ([IO.Path]::GetRandomFileName())
try {
    $credential | Export-Clixml -LiteralPath $stagingPath -NoClobber
    try {
        [IO.File]::Move($stagingPath, $path)
    } catch [IO.IOException] {
        if (-not [IO.File]::Exists($path)) { throw }
    }
} finally {
    [IO.File]::Delete($stagingPath)
}
"""


def _run_powershell(script: str, stdin: str = "") -> str:
    executable = Path(getenv("SystemRoot", r"C:\Windows")) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    result = run(
        [str(executable), "-NoLogo", "-NoProfile", "-NonInteractive", "-Command", script],
        input=stdin,
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )
    return result.stdout.strip()


def load_deepseek_api_key() -> str:
    """Return the current environment override or the saved Windows key."""
    for name in ("ML_LOG_AGENT_API_KEY", "DEEPSEEK_API_KEY"):
        if key := getenv(name, "").strip():
            return key
    return _run_powershell(_READ_CREDENTIAL) if platform == "win32" else ""


def save_deepseek_api_key(key: str) -> None:
    """Store an accepted key under the current Windows user account."""
    if platform == "win32":
        _run_powershell(_SAVE_CREDENTIAL, stdin=key)
