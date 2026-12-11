<#
.SYNOPSIS
    One-command Strata launcher — pass your GGUF file(s) (or model folder) and go.

.DESCRIPTION
    Simplifies running Strata from an unpacked release archive (or a source checkout):
    - Uses the bundled python\python.exe automatically (no system Python required).
    - Automatically detects GPU VRAM (12 GB / 16 GB / 24-32 GB) and applies the recommended
      KV cache, resident-expert, PLE, and speculative decoding defaults (any explicit flag overrides).
    - Automatically prepares raw Qwen4-35B-A3B GGUF shards once on first run (cached in
      .strata-prepared\ beside the GGUF so subsequent launches start immediately).
    - Automatically picks up paired shard 2 (PLE), mmproj-*.gguf, and any DFlash2 .pack beside
      the model (or pass -DFlash2 to download & pack incoai/Qwen4-35B-A3B-DFlash2 once).

.EXAMPLE
    .\run-strata.ps1 C:\models\Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf

.EXAMPLE
    .\run-strata.ps1 C:\models\UD-Q3_K_XL -DFlash2

.EXAMPLE
    .\run-strata.ps1 C:\models\shard1.gguf C:\models\shard2.gguf C:\models\mmproj-BF16.gguf C:\models\dflash2.pack

.EXAMPLE
    .\run-strata.ps1 C:\models\Inkling-2-Mini-UD-Q3_K_XL.gguf
#>
[CmdletBinding()]
param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$RawArgs = @()
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$rootDir = $PSScriptRoot
$bundledPy = Join-Path $rootDir 'python\python.exe'
$packagedServer = Join-Path $rootDir 'server\strata_server.py'
$sourceServer = Join-Path $rootDir 'strata_server.py'

if (Test-Path -LiteralPath $packagedServer -PathType Leaf) {
    $serverScript = $packagedServer
    $dflash2Script = Join-Path $rootDir 'server\package_dflash2_hf.py'
} elseif (Test-Path -LiteralPath $sourceServer -PathType Leaf) {
    $serverScript = $sourceServer
    $dflash2Script = Join-Path $rootDir 'package_dflash2_hf.py'
} else {
    throw "strata_server.py not found under $rootDir"
}

function Show-Usage {
    @"
Usage:
  .\run-strata.ps1 <GGUF_OR_MODEL_DIR> [extra GGUF / .pack files...] [options]

Examples:
  .\run-strata.ps1 C:\models\Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf
  .\run-strata.ps1 C:\models\UD-Q3_K_XL
  .\run-strata.ps1 C:\models\UD-Q3_K_XL -DFlash2
  .\run-strata.ps1 C:\models\shard1.gguf C:\models\shard2.gguf C:\models\mmproj-BF16.gguf
  .\run-strata.ps1 C:\models\Inkling-2-Mini-UD-Q3_K_XL.gguf
  .\run-strata.ps1 C:\models\UD-Q3_K_XL -Tier 16gb -Port 19238

Options:
  -DFlash2, --dflash2           Download & pack incoai/Qwen4-35B-A3B-DFlash2 once (cached in models\dflash2\)
  -DraftModel, --draft-model    Path to a DFlash2 .pack file (or folder with model.safetensors + config.json)
  -Tier, --preset               VRAM preset: auto (default), 12gb, 16gb, 24gb, 32gb, or off
  -Port, --port                 Bind port (default: 19238)
  -Host, --host                 Bind host (default: 127.0.0.1)
  -PrepareDir, --prepare-dir    Custom cache directory for auto-prepared Qwen4 bundles
  -DryRun, --print-config       Print resolved config / auto-prepare plan without starting the server
  -h, --help                    Show this help message

All other strata_server.py flags (--ctx-size, --spec, --no-vision, --gpu, --api-key, --no-api-key, etc.)
are forwarded directly and override any preset default.
"@ | Write-Host
}

if ($RawArgs.Count -eq 0) {
    Show-Usage
    exit 2
}

$modelPath = $null
$plePath = $null
$mmprojPath = $null
$draftPath = $null
$preset = 'auto'
$wantDFlash2 = $false
$draftingOff = $false
$isVersion = $false
$hasConfig = $false
$extra = [System.Collections.Generic.List[string]]::new()

# Value-taking flags forwarded verbatim to strata_server.py
$valueFlags = @(
    '--bin-dir', '--family', '--tokenizer', '--alias', '--ctx-size', '--kv-cache',
    '--vram-reserve-mib', '--chunk', '--kvq-rcap', '--kvq-lead2', '--kvq-score-m',
    '--kvq-phase-sep', '--kvq-exact', '--kvq-prof', '--dspark-kv-cap', '--emulate-vram-mib',
    '--tier-shadow-mb', '--tier-bg-d2h', '--kv-resident', '--kv-early-pf', '--kv-early-lead',
    '--kv-early-max-miss', '--kv-early-rows', '--kv-early-hc', '--exchange-rotate',
    '--resident-shadow-mb', '--shadow-bg-d2h', '--ple-io', '--adapt-every', '--adapt-decay',
    '--adapt-nowait', '--draft-vocab', '--spec', '--parallel', '--reasoning', '--host', '-host',
    '--port', '-port', '--gpu', '-gpu', '--slot-save-path', '--api-key', '--extra-engine-arg',
    '--prepare-dir', '-preparedir'
)

function Test-IsDFlash2Dir([string]$path) {
    if (-not (Test-Path -LiteralPath $path -PathType Container)) { return $false }
    $st = Join-Path $path 'model.safetensors'
    $cfg = Join-Path $path 'config.json'
    return (Test-Path -LiteralPath $st -PathType Leaf) -and (Test-Path -LiteralPath $cfg -PathType Leaf)
}

for ($i = 0; $i -lt $RawArgs.Count; $i++) {
    $arg = $RawArgs[$i]
    $low = $arg.ToLowerInvariant()
    switch -Regex ($low) {
        '^(-h|--help|-\?)$' {
            Show-Usage
            exit 0
        }
        '^(--version|-version)$' {
            $isVersion = $true
            $extra.Add('--version')
        }
        '^(--config|-config)$' {
            if (($i + 1) -ge $RawArgs.Count) { throw "Missing value after $arg" }
            $hasConfig = $true
            $extra.Add('--config')
            $extra.Add($RawArgs[++$i])
        }
        '^(--model|-model)$' {
            if (($i + 1) -ge $RawArgs.Count) { throw "Missing value after $arg" }
            $modelPath = $RawArgs[++$i]
        }
        '^(--ple-gguf|-plegguf|-ple)$' {
            if (($i + 1) -ge $RawArgs.Count) { throw "Missing value after $arg" }
            $plePath = $RawArgs[++$i]
        }
        '^(--mmproj|-mmproj)$' {
            if (($i + 1) -ge $RawArgs.Count) { throw "Missing value after $arg" }
            $mmprojPath = $RawArgs[++$i]
        }
        '^(--draft-model|-draftmodel|-draft)$' {
            if (($i + 1) -ge $RawArgs.Count) { throw "Missing value after $arg" }
            $draftPath = $RawArgs[++$i]
        }
        '^(--dflash2|-dflash2)$' {
            $wantDFlash2 = $true
        }
        '^(--preset|-preset|--tier|-tier)$' {
            if (($i + 1) -ge $RawArgs.Count) { throw "Missing value after $arg" }
            $preset = $RawArgs[++$i]
        }
        '^(--dry-run|-dryrun|--print-config|-printconfig)$' {
            $extra.Add('--print-config')
        }
        '^(--drafting|-drafting)$' {
            if (($i + 1) -ge $RawArgs.Count) { throw "Missing value after $arg" }
            $val = $RawArgs[++$i]
            if ($val.ToLowerInvariant() -eq 'off') { $draftingOff = $true }
            $extra.Add('--drafting')
            $extra.Add($val)
        }
        default {
            if ($valueFlags -contains $low) {
                if (($i + 1) -ge $RawArgs.Count) { throw "Missing value after $arg" }
                $canon = switch ($low) {
                    '-host' { '--host' }
                    '-port' { '--port' }
                    '-gpu' { '--gpu' }
                    '-preparedir' { '--prepare-dir' }
                    default { $arg }
                }
                $extra.Add($canon)
                $extra.Add($RawArgs[++$i])
            } elseif ($arg.StartsWith('-')) {
                $extra.Add($arg)
            } else {
                # Classify positional files automatically: mmproj, shard2/PLE, DFlash2 .pack/folder, or primary model
                $leaf = [System.IO.Path]::GetFileName($arg).ToLowerInvariant()
                if ($leaf -like 'mmproj*.gguf') {
                    if ($null -eq $mmprojPath) { $mmprojPath = $arg } else { throw "Multiple mmproj files passed: $mmprojPath and $arg" }
                } elseif ($leaf -match '-00002-of-00002\.gguf$' -or ($leaf.EndsWith('.gguf') -and ($leaf -like '*ple*' -or $leaf -like '*ngram*'))) {
                    if ($null -eq $plePath) { $plePath = $arg } else { throw "Multiple PLE/shard-2 GGUF files passed: $plePath and $arg" }
                } elseif ($leaf.EndsWith('.pack') -or ($leaf.EndsWith('.safetensors') -and $leaf -like '*dflash2*') -or (Test-IsDFlash2Dir $arg)) {
                    if ($null -eq $draftPath) { $draftPath = $arg } else { throw "Multiple draft model paths passed: $draftPath and $arg" }
                } elseif ($null -eq $modelPath) {
                    $modelPath = $arg
                } else {
                    throw "Unexpected extra positional argument: $arg (model is already $modelPath)"
                }
            }
        }
    }
}

function Resolve-PythonCommand {
    if (Test-Path -LiteralPath $bundledPy -PathType Leaf) {
        return @{ Exe = $bundledPy; Prefix = @('-I', '-B'); Bundled = $true }
    }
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
                return @{ Exe = $cmd.Source; Prefix = $candidate.Prefix; Bundled = $false }
            }
        } finally {
            $ErrorActionPreference = $prev
        }
    }
    throw "Bundled python\python.exe not found and no Python 3 found on PATH."
}

$py = Resolve-PythonCommand

if ($isVersion -or $hasConfig) {
    $cmdArgs = $extra.ToArray()
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        & $py.Exe @($py.Prefix) $serverScript @cmdArgs
        exit $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prevEap
    }
}

if ([string]::IsNullOrWhiteSpace($modelPath)) {
    Show-Usage
    throw 'Specify a GGUF file or model directory (e.g. .\run-strata.ps1 C:\models\Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf).'
}

$dflash2CacheDir = Join-Path $rootDir 'models\dflash2'
$defaultDFlash2Pack = Join-Path $dflash2CacheDir 'qwen4-35b-a3b-dflash2-incoai.q4_0-selq4.pack'

if ($wantDFlash2 -and -not $draftingOff -and [string]::IsNullOrWhiteSpace($draftPath)) {
    if (-not (Test-Path -LiteralPath $defaultDFlash2Pack -PathType Leaf)) {
        if (-not (Test-Path -LiteralPath $dflash2Script -PathType Leaf)) {
            throw "DFlash2 downloader/packer script not found: $dflash2Script"
        }
        Write-Host "[run-strata] Preparing recommended DFlash2 drafter (incoai/Qwen4-35B-A3B-DFlash2) -> $defaultDFlash2Pack"
        $prevEap = $ErrorActionPreference
        $ErrorActionPreference = 'Continue'
        try {
            & $py.Exe @($py.Prefix) $dflash2Script `
                --hf 'https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2' `
                --format 'q4_0-selq4' `
                --out-dir $dflash2CacheDir `
                --cache-dir (Join-Path $dflash2CacheDir 'hf-cache')
            if ($LASTEXITCODE -ne 0) {
                throw "Failed to prepare DFlash2 drafter (exit $LASTEXITCODE)"
            }
        } finally {
            $ErrorActionPreference = $prevEap
        }
    }
    $draftPath = $defaultDFlash2Pack
}

# Auto-discover an existing Qwen4 DFlash2 .pack beside the model or in models\dflash2\ / runtime root
if (-not $draftingOff -and [string]::IsNullOrWhiteSpace($draftPath)) {
    $modelLeaf = [System.IO.Path]::GetFileName($modelPath).ToLowerInvariant()
    if ($modelLeaf -notlike '*inkling*') {
        $searchDirs = [System.Collections.Generic.List[string]]::new()
        if (Test-Path -LiteralPath $modelPath -PathType Container) {
            $searchDirs.Add($modelPath)
            $parentDir = Split-Path -Parent $modelPath
            if (-not [string]::IsNullOrWhiteSpace($parentDir)) { $searchDirs.Add($parentDir) }
        } elseif (Test-Path -LiteralPath $modelPath -PathType Leaf) {
            $parentDir = Split-Path -Parent $modelPath
            if (-not [string]::IsNullOrWhiteSpace($parentDir)) {
                $searchDirs.Add($parentDir)
                $grandDir = Split-Path -Parent $parentDir
                if (-not [string]::IsNullOrWhiteSpace($grandDir)) { $searchDirs.Add($grandDir) }
            }
        }
        $searchDirs.Add($dflash2CacheDir)
        $searchDirs.Add($rootDir)

        $packNames = @(
            'qwen4-35b-a3b-dflash2-incoai.q4_0-selq4.pack',
            'qwen4-35b-a3b-dflash2.q4_0-selq4.pack',
            'qwen4-35b-a3b-dflash2.q4_0.pack'
        )
        :findPack foreach ($d in $searchDirs) {
            if (-not (Test-Path -LiteralPath $d -PathType Container)) { continue }
            foreach ($name in $packNames) {
                $cand = Join-Path $d $name
                if (Test-Path -LiteralPath $cand -PathType Leaf) {
                    $draftPath = $cand
                    break findPack
                }
            }
        }
    }
}

$forward = [System.Collections.Generic.List[string]]::new()
$forward.Add('--model')
$forward.Add($modelPath)
$forward.Add('--auto-prepare')
$forward.Add('--preset')
$forward.Add($preset)

if (-not [string]::IsNullOrWhiteSpace($plePath)) {
    $forward.Add('--ple-gguf')
    $forward.Add($plePath)
}
if (-not [string]::IsNullOrWhiteSpace($mmprojPath)) {
    $forward.Add('--mmproj')
    $forward.Add($mmprojPath)
}
if (-not [string]::IsNullOrWhiteSpace($draftPath)) {
    $forward.Add('--draft-model')
    $forward.Add($draftPath)
}
foreach ($item in $extra) {
    $forward.Add($item)
}

$argArray = $forward.ToArray()
$prevEap = $ErrorActionPreference
$ErrorActionPreference = 'Continue'
try {
    & $py.Exe @($py.Prefix) $serverScript @argArray
    $exitCode = $LASTEXITCODE
} finally {
    $ErrorActionPreference = $prevEap
}
exit $exitCode
