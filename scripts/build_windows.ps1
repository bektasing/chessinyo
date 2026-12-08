$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot

# 1. Validate STOCKFISH_BINARY (or locate stockfish.exe on PATH)
$StockfishBin = $env:STOCKFISH_BINARY
if ([string]::IsNullOrWhiteSpace($StockfishBin)) {
    $cmd = Get-Command "stockfish.exe" -ErrorAction SilentlyContinue
    if ($null -eq $cmd) {
        $cmd = Get-Command "stockfish" -ErrorAction SilentlyContinue
    }
    if ($null -ne $cmd) {
        $StockfishBin = $cmd.Source
    }
}

if ([string]::IsNullOrWhiteSpace($StockfishBin) -or -not (Test-Path -LiteralPath $StockfishBin -PathType Leaf)) {
    Write-Error "STOCKFISH_BINARY is not set or does not point to an existing stockfish.exe file."
    exit 1
}

$env:STOCKFISH_BINARY = (Resolve-Path -LiteralPath $StockfishBin).Path
Write-Host "[1/3] Bundling Stockfish: $env:STOCKFISH_BINARY"

# 2. Locate PyInstaller (prefer .venv, fall back to PATH for CI)
$VenvPyInstaller = Join-Path $RepoRoot ".venv\Scripts\pyinstaller.exe"
if (Test-Path -LiteralPath $VenvPyInstaller -PathType Leaf) {
    $PyInstallerBin = $VenvPyInstaller
} else {
    $piCmd = Get-Command "pyinstaller" -ErrorAction SilentlyContinue
    if ($null -eq $piCmd) {
        Write-Error "PyInstaller not found. Install it with: pip install pyinstaller"
        exit 1
    }
    $PyInstallerBin = $piCmd.Source
}

# 3. Clean previous outputs & build single-file Chessinyo-Windows.exe
$BuildDir = Join-Path $RepoRoot "build"
$OutputExe = Join-Path $RepoRoot "dist\Chessinyo-Windows.exe"

if (Test-Path -LiteralPath $BuildDir) {
    Remove-Item -LiteralPath $BuildDir -Recurse -Force
}
if (Test-Path -LiteralPath $OutputExe) {
    Remove-Item -LiteralPath $OutputExe -Force
}

Write-Host "[2/3] Building Chessinyo-Windows.exe with $PyInstallerBin..."
& $PyInstallerBin --clean --noconfirm (Join-Path $RepoRoot "chessinyo.spec")
if ($LASTEXITCODE -ne 0) {
    Write-Error "PyInstaller build failed with exit code $LASTEXITCODE."
    exit $LASTEXITCODE
}

if (-not (Test-Path -LiteralPath $OutputExe -PathType Leaf)) {
    Write-Error "Expected executable was not created: $OutputExe"
    exit 1
}

$SizeMB = [Math]::Round((Get-Item -LiteralPath $OutputExe).Length / 1MB, 1)
Write-Host "[3/3] Done:"
Write-Host "  EXE: $OutputExe ($SizeMB MB)"
