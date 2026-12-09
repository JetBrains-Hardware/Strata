<#
.SYNOPSIS
    Download a Qwen4-35B-A3B GGUF from Hugging Face, prepare a Strata bundle, and write dist\<model>.zip.

.DESCRIPTION
    Zero-setup wrapper around tools/junie/package_qwen4_hf.py. Automatically handles Python,
    numpy, and regex (via uv if available, else a local venv in build\prepare-venv), caches
    resumable downloads in build\hf-cache, verifies SHA-256 digests, and outputs the prepared
    ZIP + .sha256 into dist\.

.EXAMPLE
    .\prepare-qwen-model.ps1 https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-Q3_K_XL

.EXAMPLE
    .\prepare-qwen-model.ps1 --hf https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-Q3_K_XL

.EXAMPLE
    .\prepare-qwen-model.ps1 --model unsloth/Qwen4-35B-A3B-GGUF --quant UD-Q3_K_XL --force
#>
[CmdletBinding()]
param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$RawArgs = @()
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$repoRoot = $PSScriptRoot
$pyScript = Join-Path $repoRoot 'tools\junie\package_qwen4_hf.py'
if (-not (Test-Path -LiteralPath $pyScript -PathType Leaf)) {
    throw "Packager script not found: $pyScript"
}

function Show-Usage {
    @"
Usage:
  .\prepare-qwen-model.ps1 <HF_URL_OR_REPO> [options]
  .\prepare-qwen-model.ps1 --hf <HF_URL_OR_REPO> [options]
  .\prepare-qwen-model.ps1 --model <HF_URL_OR_REPO> [--quant <SUBDIR>] [options]

Examples:
  .\prepare-qwen-model.ps1 https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-Q3_K_XL
  .\prepare-qwen-model.ps1 --hf unsloth/Qwen4-35B-A3B-GGUF --quant UD-Q3_K_XL
  .\prepare-qwen-model.ps1 https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-Q3_K_XL --dry-run

Output:
  dist\<model_name>.zip and dist\<model_name>.zip.sha256 (downloads cached in build\hf-cache).
  Extra flags (--force, --dry-run, --mtp-from-shard1, --no-mmproj, --out, etc.) are forwarded.
"@ | Write-Host
}

if ($RawArgs.Count -eq 0) {
    Show-Usage
    exit 2
}

$forward = [System.Collections.Generic.List[string]]::new()
$hasHf = $false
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
            # Accept `--model --hf <url>` gracefully as well as `--model <url>` or `--hf <url>`.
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
        '^(--quant|-quant)$' {
            if (($i + 1) -ge $RawArgs.Count) { throw "Missing value after $arg" }
            $forward.Add('--quant')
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
        default {
            if (-not $hasHf -and -not $arg.StartsWith('-')) {
                $forward.Add('--hf')
                $forward.Add($arg)
                $hasHf = $true
            } else {
                $forward.Add($arg)
            }
        }
    }
}

if (-not $hasHf) {
    Show-Usage
    throw 'Specify a Hugging Face URL or repo ID (e.g. https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-Q3_K_XL).'
}
if (-not $hasOut -and -not $hasOutDir) {
    $forward.Add('--out-dir')
    $forward.Add((Join-Path $repoRoot 'dist'))
}
if (-not $hasCacheDir) {
    $forward.Add('--cache-dir')
    $forward.Add((Join-Path $repoRoot 'build\hf-cache'))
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
        & $uv run --no-project --with numpy --with regex python $pyScript @argArray
        $exitCode = $LASTEXITCODE
    } else {
        $py = Find-Python
        $null = & $py.Exe @($py.Prefix) -c 'import numpy, regex' 2>$null
        if ($LASTEXITCODE -eq 0) {
            & $py.Exe @($py.Prefix) $pyScript @argArray
            $exitCode = $LASTEXITCODE
        } else {
            $venvDir = Join-Path $repoRoot 'build\prepare-venv'
            $venvPy = Join-Path $venvDir 'Scripts\python.exe'
            if (-not (Test-Path -LiteralPath $venvPy -PathType Leaf)) {
                Write-Host "[prepare-qwen-model] Creating helper venv in $venvDir (numpy, regex)..."
                & $py.Exe @($py.Prefix) -m venv $venvDir
                if ($LASTEXITCODE -ne 0) { throw "Failed to create venv in $venvDir" }
            }
            $null = & $venvPy -c 'import numpy, regex' 2>$null
            if ($LASTEXITCODE -ne 0) {
                & $venvPy -m pip install --quiet numpy regex
                if ($LASTEXITCODE -ne 0) { throw 'Failed to install numpy and regex' }
            }
            & $venvPy $pyScript @argArray
            $exitCode = $LASTEXITCODE
        }
    }
} finally {
    $ErrorActionPreference = $prevEap
}
exit $exitCode
