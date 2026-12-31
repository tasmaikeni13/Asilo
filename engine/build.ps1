param(
    [ValidateSet("Release", "Debug", "Profile", "PGO")]
    [string]$Config = "Release",
    [string]$OutName = "asilo.exe",
    [switch]$NoAvx2
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$SrcDir = Join-Path $Root "src"
$BinDir = Join-Path $Root "bin"
New-Item -ItemType Directory -Force -Path $BinDir | Out-Null

$SrcFiles = Get-ChildItem $SrcDir -Filter "*.cpp" | ForEach-Object { $_.FullName }
$OutPath = Join-Path $BinDir $OutName

$ExtraDefs = @()
if (Test-Path (Join-Path $SrcDir "nnue.cpp"))    { $ExtraDefs += "-DRITH_HAS_NNUE" }
if (Test-Path (Join-Path $SrcDir "datagen.cpp")) { $ExtraDefs += "-DRITH_HAS_DATAGEN" }
if ($NoAvx2)                                     { $ExtraDefs += "-DNO_AVX2" }

# Locate g++ (PATH or WinGet WinLibs package)
$Gpp = (Get-Command g++ -ErrorAction SilentlyContinue).Source
if (-not $Gpp) {
    $PkgRoot = Join-Path $env:LOCALAPPDATA "Microsoft\WinGet\Packages"
    if (Test-Path $PkgRoot) {
        $Found = Get-ChildItem $PkgRoot -Recurse -Filter "g++.exe" -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($Found) {
            $Gpp = $Found.FullName
            $env:PATH = "$(Split-Path -Parent $Gpp);$env:PATH"
        }
    }
}

if ($Gpp) {
    $Common = @("-std=c++20", "-Wall", "-Wextra", "-Wno-unused-parameter", "-pthread", "-static") + $ExtraDefs
    if ($Config -eq "PGO") {
        $PgoDir = Join-Path $BinDir "pgo_data"
        if (Test-Path $PgoDir) { Remove-Item -Recurse -Force $PgoDir }
        New-Item -ItemType Directory -Force -Path $PgoDir | Out-Null

        # On Windows MinGW GCC, passing an absolute -o path with -fprofile-generate embeds ':'
        # (from "C:\...") inside the .gcda subpath, which fails CreateDirectory.
        # Compiling inside $SrcDir with relative source files AND relative -o $OutName avoids ':'
        # completely, writing clean flat *.gcda files under $PgoDir.
        $PgoPrefix = $PgoDir -replace "\\", "/"
        $RelSrc = Get-ChildItem $SrcDir -Filter "*.cpp" | ForEach-Object { $_.Name }
        $TempExe = Join-Path $SrcDir $OutName
        Push-Location $SrcDir
        try {
            Write-Host "Building $OutName (PGO Stage 1: generate) with g++: $Gpp"
            $GenFlagsFlat = $Common + @("-O3", "-march=native", "-flto=auto", "-DNDEBUG", "-fprofile-generate=$PgoPrefix", "-o", $OutName)
            & $Gpp @RelSrc @GenFlagsFlat
            if ($LASTEXITCODE -ne 0) { throw "g++ PGO generate build failed ($LASTEXITCODE)" }

            Write-Host "Running PGO training workload..."
            $env:GCOV_PREFIX = $PgoPrefix
            $env:GCOV_PREFIX_STRIP = "99"
            try {
                & $TempExe --perft 4 | Out-Null
                if ($LASTEXITCODE -ne 0) { throw "PGO perft workload failed ($LASTEXITCODE)" }
                & $TempExe --bench 7 full | Out-Null
                if ($LASTEXITCODE -ne 0) { throw "PGO bench full workload failed ($LASTEXITCODE)" }
                & $TempExe --bench 6 classical | Out-Null
                if ($LASTEXITCODE -ne 0) { throw "PGO bench classical workload failed ($LASTEXITCODE)" }
                & $TempExe --bench 6 pruning | Out-Null
                if ($LASTEXITCODE -ne 0) { throw "PGO bench pruning workload failed ($LASTEXITCODE)" }
            } finally {
                Remove-Item Env:GCOV_PREFIX -ErrorAction SilentlyContinue
                Remove-Item Env:GCOV_PREFIX_STRIP -ErrorAction SilentlyContinue
            }

            $GcdaCount = (Get-ChildItem $PgoDir -Recurse -Filter "*.gcda" -ErrorAction SilentlyContinue | Measure-Object).Count
            if ($GcdaCount -eq 0) {
                throw "PGO training generated 0 .gcda files in $PgoDir"
            }
            Write-Host "PGO collected $GcdaCount .gcda profile file(s)."

            Write-Host "Building $OutName (PGO Stage 2: use) with g++: $Gpp"
            $UseFlagsFlat = $Common + @("-O3", "-march=native", "-flto=auto", "-DNDEBUG", "-fprofile-use=$PgoPrefix", "-fprofile-correction", "-Wno-missing-profile", "-o", $OutName)
            & $Gpp @RelSrc @UseFlagsFlat
            if ($LASTEXITCODE -ne 0) { throw "g++ PGO use build failed ($LASTEXITCODE)" }

            Move-Item -Force $TempExe $OutPath
        } finally {
            if (Test-Path $TempExe) { Remove-Item -Force $TempExe -ErrorAction SilentlyContinue }
            Pop-Location
        }

        Remove-Item -Recurse -Force $PgoDir -ErrorAction SilentlyContinue
        Write-Host "Built (PGO): $OutPath"
        exit 0
    }

    $Flags = switch ($Config) {
        "Release" { $Common + @("-O3", "-march=native", "-flto=auto", "-DNDEBUG", "-o", $OutPath) }
        "Profile" { $Common + @("-O2", "-g", "-march=native", "-DNDEBUG", "-o", $OutPath) }
        "Debug"   { $Common + @("-O0", "-g", "-o", $OutPath) }
    }
    Write-Host "Building $OutName ($Config) with g++: $Gpp"
    & $Gpp @SrcFiles @Flags
    if ($LASTEXITCODE -ne 0) {
        throw "g++ build failed with exit code $LASTEXITCODE"
    }
    Write-Host "Built: $OutPath"
    exit 0
}

# Fallback to MSVC if Windows SDK is installed
$VcVars = "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat"
if (Test-Path $VcVars) {
    $SrcQuoted = ($SrcFiles | ForEach-Object { "`"$_`"" }) -join " "
    $BinFwd = ($BinDir -replace "\\", "/")
    $OutFwd = ($OutPath -replace "\\", "/")
    $MsvcDefs = ($ExtraDefs | ForEach-Object { $_ -replace "^-D", "/D" }) -join " "
    $Arch = if ($NoAvx2) { "" } else { "/arch:AVX2" }
    $Flags = switch ($Config) {
        "Release" { "/O2 /Oi /Ot /GL $Arch /DNDEBUG $MsvcDefs /MT /EHsc /std:c++20 /W4 /utf-8 /Fe:`"$OutFwd`" /Fo:`"$BinFwd/`" /link /LTCG" }
        "Profile" { "/O2 /Oi /Zi $Arch /DNDEBUG $MsvcDefs /MT /EHsc /std:c++20 /W4 /utf-8 /Fe:`"$OutFwd`" /Fo:`"$BinFwd/`" /link /DEBUG" }
        "Debug"   { "/Od /Zi /RTC1 $MsvcDefs /MTd /EHsc /std:c++20 /W4 /utf-8 /Fe:`"$OutFwd`" /Fo:`"$BinFwd/`"" }
        "PGO"     { "/O2 /Oi /Ot /GL $Arch /DNDEBUG $MsvcDefs /MT /EHsc /std:c++20 /W4 /utf-8 /Fe:`"$OutFwd`" /Fo:`"$BinFwd/`" /link /LTCG" }
    }
    Write-Host "Building $OutName ($Config) with MSVC cl.exe..."
    cmd /c "`"$VcVars`" >nul && cl.exe /nologo $SrcQuoted $Flags"
    if ($LASTEXITCODE -ne 0) {
        throw "MSVC build failed with exit code $LASTEXITCODE"
    }
    Write-Host "Built: $OutPath"
    exit 0
}

throw "No working C++20 compiler found (install WinLibs GCC or MSVC with Windows SDK)."
