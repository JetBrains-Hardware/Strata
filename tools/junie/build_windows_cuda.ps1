<#
.SYNOPSIS
    Build and package Windows CUDA runtime artifacts (x64 or ARM64) for junie-local.

.DESCRIPTION
    Locates Python 3 and invokes tools/junie/build_windows_cuda.py to build
    strata.exe (q4_lite), strata-inkling.exe, and optional strata-vision.exe,
    bundle standalone CPython + hash-locked server wheels into python/,
    audit DLL dependencies, and package the Strata runtime and cudart ZIP archives.
#>
[CmdletBinding()]
param(
    [string]$Arch,
    [string]$Archs,
    [string]$CudaVersion,
    [int]$Jobs,
    [int]$NvccThreads,
    [string]$BuildDir,
    [string]$OutDir,
    [string]$BuildId,
    [string]$Python,
    [string]$PythonCacheDir,
    [string]$SummaryJson,
    [switch]$SkipVision,
    [switch]$SkipCudart,
    [switch]$SkipPython,
    [switch]$SkipSmokeTest,
    [switch]$UseCcache,
    [switch]$DryRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

function Test-PythonExecutable {
    param(
        [Parameter(Mandatory = $true)][string]$Exe,
        [string[]]$PrefixArgs = @()
    )
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $null = & $Exe @PrefixArgs --version 2>$null
        return ($LASTEXITCODE -eq 0)
    } catch {
        return $false
    } finally {
        $ErrorActionPreference = $prevEap
    }
}

function Resolve-PythonCommand {
    param([string]$ExplicitPython)

    if (-not [string]::IsNullOrWhiteSpace($ExplicitPython)) {
        if (Test-Path -LiteralPath $ExplicitPython -PathType Leaf) {
            return @{ Exe = (Resolve-Path -LiteralPath $ExplicitPython).Path; Prefix = @() }
        }
        $cmd = Get-Command -Name $ExplicitPython -ErrorAction SilentlyContinue
        if ($null -ne $cmd) {
            return @{ Exe = $cmd.Source; Prefix = @() }
        }
        throw "Specified -Python executable not found: '$ExplicitPython'"
    }

    $pyCmd = Get-Command -Name 'python' -ErrorAction SilentlyContinue
    if ($null -ne $pyCmd -and (Test-PythonExecutable -Exe $pyCmd.Source)) {
        return @{ Exe = $pyCmd.Source; Prefix = @() }
    }

    $pyLauncher = Get-Command -Name 'py' -ErrorAction SilentlyContinue
    if ($null -ne $pyLauncher -and (Test-PythonExecutable -Exe $pyLauncher.Source -PrefixArgs @('-3'))) {
        return @{ Exe = $pyLauncher.Source; Prefix = @('-3') }
    }

    $py3Cmd = Get-Command -Name 'python3' -ErrorAction SilentlyContinue
    if ($null -ne $py3Cmd -and (Test-PythonExecutable -Exe $py3Cmd.Source)) {
        return @{ Exe = $py3Cmd.Source; Prefix = @() }
    }

    throw 'Python 3 executable not found (checked python, py -3, python3). Install Python 3.11+ or pass -Python <path>.'
}

$scriptPath = Join-Path -Path $PSScriptRoot -ChildPath 'build_windows_cuda.py'
if (-not (Test-Path -LiteralPath $scriptPath -PathType Leaf)) {
    throw "Build script not found: $scriptPath"
}

$py = Resolve-PythonCommand -ExplicitPython $Python

$argsList = [System.Collections.Generic.List[string]]::new()
foreach ($prefixArg in $py.Prefix) {
    $argsList.Add($prefixArg)
}
$argsList.Add($scriptPath)

if (-not [string]::IsNullOrWhiteSpace($Arch)) {
    $argsList.Add('--arch')
    $argsList.Add($Arch)
}
if (-not [string]::IsNullOrWhiteSpace($Archs)) {
    $argsList.Add('--archs')
    $argsList.Add($Archs)
}
if (-not [string]::IsNullOrWhiteSpace($CudaVersion)) {
    $argsList.Add('--cuda')
    $argsList.Add($CudaVersion)
}
if ($PSBoundParameters.ContainsKey('Jobs')) {
    $argsList.Add('--jobs')
    $argsList.Add($Jobs.ToString())
}
if ($PSBoundParameters.ContainsKey('NvccThreads')) {
    $argsList.Add('--nvcc-threads')
    $argsList.Add($NvccThreads.ToString())
}
if (-not [string]::IsNullOrWhiteSpace($BuildDir)) {
    $argsList.Add('--build-dir')
    $argsList.Add($BuildDir)
}
if (-not [string]::IsNullOrWhiteSpace($OutDir)) {
    $argsList.Add('--out')
    $argsList.Add($OutDir)
}
if (-not [string]::IsNullOrWhiteSpace($BuildId)) {
    $argsList.Add('--build-id')
    $argsList.Add($BuildId)
}
if (-not [string]::IsNullOrWhiteSpace($PythonCacheDir)) {
    $argsList.Add('--python-cache-dir')
    $argsList.Add($PythonCacheDir)
}
if (-not [string]::IsNullOrWhiteSpace($SummaryJson)) {
    $argsList.Add('--summary-json')
    $argsList.Add($SummaryJson)
}
if ($SkipVision.IsPresent) {
    $argsList.Add('--skip-vision')
}
if ($SkipCudart.IsPresent) {
    $argsList.Add('--skip-cudart')
}
if ($SkipPython.IsPresent) {
    $argsList.Add('--skip-python')
}
if ($SkipSmokeTest.IsPresent) {
    $argsList.Add('--skip-smoke-test')
}
if ($UseCcache.IsPresent) {
    $argsList.Add('--use-ccache')
}
if ($DryRun.IsPresent) {
    $argsList.Add('--dry-run')
}

$argArray = $argsList.ToArray()
$prevErrorActionPreference = $ErrorActionPreference
$ErrorActionPreference = 'Continue'
try {
    & $py.Exe @argArray
    $exitCode = $LASTEXITCODE
} finally {
    $ErrorActionPreference = $prevErrorActionPreference
}
exit $exitCode
