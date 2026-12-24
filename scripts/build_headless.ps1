param(
    [string]$Configuration = "Release",
    [string]$GameDataDir = ""
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Csproj = Join-Path $Root "src/headless/FuldaHeadless.csproj"
$OutDir = Join-Path $Root "runtime/程序"

dotnet publish $Csproj -c $Configuration -o $OutDir
if ($LASTEXITCODE -ne 0) { throw "dotnet publish failed" }

$pyArgs = @((Join-Path $Root "scripts/prepare_runtime.py"))
if ($GameDataDir -ne "") { $pyArgs += @("--src-data", $GameDataDir) }
python @pyArgs
if ($LASTEXITCODE -ne 0) { throw "prepare_runtime failed" }
Write-Host "Headless runtime ready: $OutDir"
