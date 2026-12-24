[CmdletBinding()]
param([string]$Destination = (Join-Path (Split-Path -Parent $PSScriptRoot) 'PC发行版'))

$ErrorActionPreference = 'Stop'
$Destination = [IO.Path]::GetFullPath($Destination)
$stage = Join-Path $PSScriptRoot 'bin\发行暂存'
$publish = Join-Path $stage '程序'
New-Item -ItemType Directory -Path $stage, $publish -Force | Out-Null

dotnet publish (Join-Path $PSScriptRoot 'SilentCorridor.csproj') -c Release -r win-x64 --self-contained true `
    -p:PublishSingleFile=false -p:DebugType=none -p:DebugSymbols=false --nologo -o $publish
if ($LASTEXITCODE -ne 0) { throw '游戏程序构建失败。' }

$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
if (-not (Test-Path -LiteralPath $vswhere)) { throw '构建启动器需要 Visual Studio Build Tools 的 C++ 工具。' }
$vs = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) { throw '找不到 Visual Studio 的 MSVC x64 工具。' }
$vc = Join-Path $vs 'VC\Auxiliary\Build\vcvars64.bat'
Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'launcher\Launch.c') -Destination (Join-Path $stage 'Launch.c') -Force
@(
    '@echo off'
    ('call "' + $vc + '" >nul')
    'if errorlevel 1 exit /b 1'
    'cl.exe /nologo /utf-8 /O2 /MT Launch.c /Fe:Launch.exe /link /SUBSYSTEM:WINDOWS user32.lib'
) | Set-Content -LiteralPath (Join-Path $stage 'build-launcher.cmd') -Encoding ascii

Push-Location -LiteralPath $stage
try {
    & $env:ComSpec /d /c build-launcher.cmd
    if ($LASTEXITCODE -ne 0) { throw 'Windows 启动器构建失败。' }
} finally { Pop-Location }

$exeFolder = Join-Path $Destination '程序'
$mapRoot = Join-Path $Destination '数据\地图'
$overviewFolder = Join-Path $mapRoot '底图'
$detailsFolder = Join-Path $mapRoot '细节瓦片'
$heightFolder = Join-Path $mapRoot '高程'
$scenarioFolder = Join-Path $Destination '数据\剧本'
$rulesFolder = Join-Path $Destination '数据\规则'
New-Item -ItemType Directory -Path $exeFolder, $overviewFolder, $detailsFolder, $heightFolder, $scenarioFolder, $rulesFolder -Force | Out-Null
Copy-Item -Path (Join-Path $publish '*') -Destination $exeFolder -Recurse -Force

$source = Join-Path $PSScriptRoot 'Assets'
foreach ($name in @('world.png', 'region.png', 'central-europe-atlas.jpg', 'terrain-overview.jpg', 'europe-map.jpg', 'europe-terrain.jpg', 'world-terrain.jpg')) {
    Copy-Item -LiteralPath (Join-Path $source $name) -Destination $overviewFolder -Force
}
$details = @(Get-ChildItem -LiteralPath $source -Filter 'terrain-?-?.jpg' -File)
$elevations = @(Get-ChildItem -LiteralPath $source -Filter 'height-?-?.bin.gz' -File)
if ($details.Count -ne 25 -or $elevations.Count -ne 25) { throw '地图瓦片不完整，未更新启动入口。' }
Copy-Item -LiteralPath $details.FullName -Destination $detailsFolder -Force
Copy-Item -LiteralPath $elevations.FullName -Destination $heightFolder -Force
Copy-Item -Path (Join-Path $PSScriptRoot 'Scenarios\*.json') -Destination $scenarioFolder -Force
Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'Data\central-europe.json') -Destination $rulesFolder -Force
Copy-Item -LiteralPath (Join-Path $PSScriptRoot '游玩说明.md') -Destination $Destination -Force
Copy-Item -LiteralPath (Join-Path $stage 'Launch.exe') -Destination (Join-Path $Destination '静默走廊.exe') -Force
Get-Item -LiteralPath (Join-Path $Destination '静默走廊.exe') | Select-Object FullName, Length
