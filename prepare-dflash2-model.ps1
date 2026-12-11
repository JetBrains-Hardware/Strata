<#
.SYNOPSIS
    Download a DFlash2 drafter from Hugging Face, pack it into a verified Strata DF2P .pack, and write dist\<name>.pack.

.DESCRIPTION
    Zero-setup wrapper around tools/junie/package_dflash2_hf.py. Automatically handles Python and
    numpy (via uv if available, else a local venv in build\prepare-venv), caches resumable
    downloads in build\hf-cache, verifies LFS SHA-256 digests and DF2P pack structure, and writes
    the prepared .pack + .pack.sha256 into dist\ (or a .zip + .zip.sha256 with --zip).

    Defaults to https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2 with --format q4_0-selq4
    (222.7 MB, Q4_0 weights + Q4_0 selector codebooks), matching the Strata Junie CUDA 13.5
    release recommendation.

.EXAMPLE
    .\prepare-dflash2-model.ps1

.EXAMPLE
    .\prepare-dflash2-model.ps1 https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2

.EXAMPLE
    .\prepare-dflash2-model.ps1 --hf incoai/Qwen4-35B-A3B-DFlash2 --format q4_0-selq4 --force

.EXAMPLE
    .\prepare-dflash2-model.ps1 https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2 --zip --keep-work
#>
[CmdletBinding()]
param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$RawArgs = @()
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$repoRoot = $PSScriptRoot
$pyScript = Join-Path $repoRoot 'tools\junie\package_dflash2_hf.py'
if (-not (Test-Path -LiteralPath $pyScript -PathType Leaf)) {
    throw "Packager script not found: $pyScript"
}

$defaultHf = 'https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2'

function Show-Usage {
    @"
Usage:
  .\prepare-dflash2-model.ps1 [HF_URL_OR_REPO] [options]
  .\prepare-dflash2-model.ps1 --hf <HF_URL_OR_REPO> [options]
  .\prepare-dflash2-model.ps1 --local-dir <DIR> [options]
  .\prepare-dflash2-model.ps1 --verify <PACK_PATH>

Examples:
  .\prepare-dflash2-model.ps1
  .\prepare-dflash2-model.ps1 https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2
  .\prepare-dflash2-model.ps1 incoai/Qwen4-35B-A3B-DFlash2 --dry-run
  .\prepare-dflash2-model.ps1 --hf incoai/Qwen4-35B-A3B-DFlash2 --format q4_0-selq4 --out-dir dist\Qwen4-35B-A3B-UD-Q3_K_XL
  .\prepare-dflash2-model.ps1 --hf incoai/Qwen4-35B-A3B-DFlash2 --zip --keep-work

Default source:
  $defaultHf (format: q4_0-selq4)

Output:
  dist\<name>.<format>.pack and dist\<name>.<format>.pack.sha256 (downloads cached in build\hf-cache).
  Pass --zip for dist\<name>.<format>.zip + .sha256 (add --keep-work to keep the .pack beside it).
  Extra flags (--format q4_0-selq4|q4_0|q8_0, --force, --dry-run, --out, --out-dir, --token, etc.) are forwarded.
"@ | Write-Host
}

$forward = [System.Collections.Generic.List[string]]::new()
$hasHf = $false
$hasLocalDir = $false
$hasVerify = $false
$hasOut = $false
$hasOutDir = $false
$hasCacheDir = $false

for ($i = 0; $i -lt $RawArgs.Count; $i++) {
    $arg = $RawArgs[$i]
    switch -Regex ($arg) {
        '^(-h|--help|-\?)$' {
            Show-Usage
            exit 0
        }
        '^(--hf|-hf|--model|-model)$' {
            if (($i + 1) -lt $RawArgs.Count -and $RawArgs[$i + 1] -match '^(--hf|-hf|--model|-model)$') {
                continue
            }
            if (($i + 1) -ge $RawArgs.Count) {
                throw "Missing value after $arg"
            }
            $forward.Add('--hf')
            $forward.Add($RawArgs[++$i])
            $hasHf = $true
        }
        '^(--local-dir|-localdir)$' {
            if (($i + 1) -ge $RawArgs.Count) { throw "Missing value after $arg" }
            $forward.Add('--local-dir')
            $forward.Add($RawArgs[++$i])
            $hasLocalDir = $true
        }
        '^(--verify|-verify)$' {
            if (($i + 1) -ge $RawArgs.Count) { throw "Missing value after $arg" }
            $forward.Add('--verify')
            $forward.Add($RawArgs[++$i])
            $hasVerify = $true
        }
        '^(--format|-format)$' {
            if (($i + 1) -ge $RawArgs.Count) { throw "Missing value after $arg" }
            $forward.Add('--format')
            $forward.Add($RawArgs[++$i])
        }
        '^(--out|-out)$' {
            if (($i + 1) -ge $RawArgs.Count) { throw "Missing value after $arg" }
            $forward.Add('--out')
            $forward.Add($RawArgs[++$i])
            $hasOut = $true
        }
        '^(--out-dir|-outdir)$' {
            if (($i + 1) -ge $RawArgs.Count) { throw "Missing value after $arg" }
            $forward.Add('--out-dir')
            $forward.Add($RawArgs[++$i])
            $hasOutDir = $true
        }
        '^(--cache-dir|-cachedir)$' {
            if (($i + 1) -ge $RawArgs.Count) { throw "Missing value after $arg" }
            $forward.Add('--cache-dir')
            $forward.Add($RawArgs[++$i])
            $hasCacheDir = $true
        }
        '^(--revision|--name|--model-name|--safetensors-file|--config-file|--zip-root|--token)$' {
            if (($i + 1) -ge $RawArgs.Count) { throw "Missing value after $arg" }
            $forward.Add($arg)
            $forward.Add($RawArgs[++$i])
        }
        default {
            if (-not $hasHf -and -not $hasLocalDir -and -not $hasVerify -and -not $arg.StartsWith('-')) {
                $forward.Add('--hf')
                $forward.Add($arg)
                $hasHf = $true
            } else {
                $forward.Add($arg)
            }
        }
    }
}

if (-not $hasVerify) {
    if (-not $hasHf -and -not $hasLocalDir) {
        $forward.Add('--hf')
        $forward.Add($defaultHf)
    }
    if (-not $hasOut -and -not $hasOutDir) {
        $forward.Add('--out-dir')
        $forward.Add((Join-Path $repoRoot 'dist'))
    }
    if (-not $hasCacheDir -and -not $hasLocalDir) {
        $forward.Add('--cache-dir')
        $forward.Add((Join-Path $repoRoot 'build\hf-cache'))
    }
}

function Find-Uv {
    $cmd = Get-Command -Name 'uv' -ErrorAction SilentlyContinue
    if ($null -ne $cmd) { return $cmd.Source }
    $bundled = Join-Path $HOME '.local\share\junie-local\tools\uv.exe'
    if (Test-Path -LiteralPath $bundled -PathType Leaf) { return $bundled }
    return $null
}

function Find-Python {
    foreach ($candidate in @(
        @{ Exe = 'python'; Prefix = @() },
        @{ Exe = 'py'; Prefix = @('-3') },
        @{ Exe = 'python3'; Prefix = @() }
    )) {
        $cmd = Get-Command -Name $candidate.Exe -ErrorAction SilentlyContinue
        if ($null -eq $cmd) { continue }
        $prev = $ErrorActionPreference
        $ErrorActionPreference = 'Continue'
        try {
            $null = & $cmd.Source @($candidate.Prefix) --version 2>$null
            if ($LASTEXITCODE -eq 0) {
                return @{ Exe = $cmd.Source; Prefix = $candidate.Prefix }
            }
        } finally {
            $ErrorActionPreference = $prev
        }
    }
    throw 'Python 3 or uv not found on PATH. Install Python 3.10+ or uv.'
}

$uv = Find-Uv
$argArray = $forward.ToArray()
$prevEap = $ErrorActionPreference
$ErrorActionPreference = 'Continue'
try {
    if ($null -ne $uv) {
        & $uv run --no-project --with numpy python $pyScript @argArray
        $exitCode = $LASTEXITCODE
    } else {
        $py = Find-Python
        $null = & $py.Exe @($py.Prefix) -c 'import numpy' 2>$null
        if ($LASTEXITCODE -eq 0) {
            & $py.Exe @($py.Prefix) $pyScript @argArray
            $exitCode = $LASTEXITCODE
        } else {
            $venvDir = Join-Path $repoRoot 'build\prepare-venv'
            $venvPy = Join-Path $venvDir 'Scripts\python.exe'
            if (-not (Test-Path -LiteralPath $venvPy -PathType Leaf)) {
                Write-Host "[prepare-dflash2-model] Creating helper venv in $venvDir (numpy)..."
                & $py.Exe @($py.Prefix) -m venv $venvDir
                if ($LASTEXITCODE -ne 0) { throw "Failed to create venv in $venvDir" }
            }
            $null = & $venvPy -c 'import numpy' 2>$null
            if ($LASTEXITCODE -ne 0) {
                & $venvPy -m pip install --quiet numpy
                if ($LASTEXITCODE -ne 0) { throw 'Failed to install numpy' }
            }
            & $venvPy $pyScript @argArray
            $exitCode = $LASTEXITCODE
        }
    }
} finally {
    $ErrorActionPreference = $prevEap
}
exit $exitCode
