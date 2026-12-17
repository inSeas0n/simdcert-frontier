<#
.SYNOPSIS
    Build artifacts\build\simdcert_avx512.dll via VS 2022 BuildTools (C++20 / AVX-512F + GFNI / static CRT).
#>
[CmdletBinding()]
param(
    [string]$OutDir = ""
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
if ([string]::IsNullOrWhiteSpace($OutDir)) {
    $OutDir = Join-Path $RepoRoot "artifacts\build"
}
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
$vcvars = $null
if (Test-Path $vswhere) {
    $inst = @(& $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath)[0]
    if ($inst) {
        $cand = Join-Path $inst "VC\Auxiliary\Build\vcvars64.bat"
        if (Test-Path $cand) { $vcvars = $cand }
    }
}
if (-not $vcvars) {
    $fallbacks = @(
        "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
        "C:\Program Files\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
        "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
    )
    foreach ($f in $fallbacks) {
        if (Test-Path $f) { $vcvars = $f; break }
    }
}
if (-not $vcvars) {
    throw "VS 2022 BuildTools vcvars64.bat not found."
}

$src = Join-Path $RepoRoot "csrc\simdcert_avx512.cpp"
$dll = Join-Path $OutDir "simdcert_avx512.dll"
$lib = Join-Path $OutDir "simdcert_avx512.lib"
$obj = Join-Path $OutDir "simdcert_avx512.obj"

$cmd = "`"$vcvars`" >nul && cl /nologo /O2 /arch:AVX512 /fp:precise /std:c++20 /MT /LD /W3 /WX `"$src`" /Fo:`"$obj`" /Fe:`"$dll`" /link /IMPLIB:`"$lib`" && dumpbin /nologo /imports `"$dll`""
cmd /c $cmd
if ($LASTEXITCODE -ne 0) {
    throw "MSVC compilation failed with exit code $LASTEXITCODE"
}
Write-Output "Built $dll cleanly."
