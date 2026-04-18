param(
    [Parameter(Mandatory = $false)]
    [string]$Provider = "openai",

    [Parameter(Mandatory = $false)]
    [string]$Model = "gpt-4o-mini",

    [Parameter(Mandatory = $false)]
    [string]$OpenAiApiKey = $env:OPENAI_API_KEY,

    [Parameter(Mandatory = $false)]
    [string]$GeminiApiKey = $env:GEMINI_API_KEY,

    [Parameter(Mandatory = $false)]
    [string]$HuggingFaceApiKey = $env:HF_TOKEN,

    [Parameter(Mandatory = $false)]
    [string]$OpenAiBaseUrl = "",

    [Parameter(Mandatory = $false)]
    [string]$HuggingFaceBaseUrl = "",

    [Parameter(Mandatory = $false)]
    [string]$Phase1DataDir = "ml-100k",

    [Parameter(Mandatory = $false)]
    [string]$Phase1OutputDir = "phase1_outputs",

    [Parameter(Mandatory = $false)]
    [string]$Phase2OutputDir = "phase2_outputs",

    [Parameter(Mandatory = $false)]
    [string]$Phase3OutputDir = "phase3_outputs",

    [Parameter(Mandatory = $false)]
    [string]$Phase4OutputDir = "phase4_outputs",

    [Parameter(Mandatory = $false)]
    [string]$Phase5OutputDir = "phase5_outputs",

    [Parameter(Mandatory = $false)]
    [double]$Temperature = 0.0,

    [Parameter(Mandatory = $false)]
    [int]$MaxTokens = 1200,

    [Parameter(Mandatory = $false)]
    [int]$BundleSize = 100,

    [Parameter(Mandatory = $false)]
    [int]$MaxBundlesPerUser = 10,

    [Parameter(Mandatory = $false)]
    [int]$TestRatioPercent = 20,

    [Parameter(Mandatory = $false)]
    [int]$PositiveThreshold = 4,

    [Parameter(Mandatory = $false)]
    [int]$Limit = 0,

    [Parameter(Mandatory = $false)]
    [switch]$DryRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

function Assert-Python {
    $python = Get-Command python -ErrorAction SilentlyContinue
    if (-not $python) {
        throw "Python was not found on PATH. Install Python or adjust the script to use your interpreter explicitly."
    }
}

function Invoke-Python {
    param(
        [string[]]$Arguments
    )
    & python @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed: python $($Arguments -join ' ')"
    }
}

function Ensure-ApiKey {
    param(
        [string]$KeyName,
        [string]$KeyValue,
        [string]$ProviderName
    )
    if ([string]::IsNullOrWhiteSpace($KeyValue)) {
        throw "Missing $KeyName for $ProviderName. Set it in your shell or pass it as a parameter to pipeline.ps1."
    }
}

Assert-Python

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

$env:OPENAI_API_KEY = $OpenAiApiKey
$env:GEMINI_API_KEY = $GeminiApiKey
$env:HF_TOKEN = $HuggingFaceApiKey

switch ($Provider.ToLowerInvariant()) {
    "openai" {
        $phase4Args = @(
            "phase4.py",
            "--provider", "openai",
            "--model", $Model,
            "--phase3-dir", $Phase3OutputDir,
            "--phase2-dir", $Phase2OutputDir,
            "--output-dir", $Phase4OutputDir,
            "--temperature", $Temperature.ToString([System.Globalization.CultureInfo]::InvariantCulture),
            "--max-output-tokens", $MaxTokens.ToString(),
            "--limit", $Limit.ToString()
        )
        if (-not [string]::IsNullOrWhiteSpace($OpenAiBaseUrl)) {
            $phase4Args += @("--base-url", $OpenAiBaseUrl)
        }
        if ($DryRun) {
            $phase4Args += "--dry-run"
        } else {
            Ensure-ApiKey -KeyName "OPENAI_API_KEY" -KeyValue $env:OPENAI_API_KEY -ProviderName "OpenAI"
        }
    }
    "gemini" {
        $phase4Args = @(
            "phase4.py",
            "--provider", "gemini",
            "--model", $Model,
            "--phase3-dir", $Phase3OutputDir,
            "--phase2-dir", $Phase2OutputDir,
            "--output-dir", $Phase4OutputDir,
            "--temperature", $Temperature.ToString([System.Globalization.CultureInfo]::InvariantCulture),
            "--max-output-tokens", $MaxTokens.ToString(),
            "--limit", $Limit.ToString()
        )
        if (-not [string]::IsNullOrWhiteSpace($OpenAiBaseUrl)) {
            $phase4Args += @("--base-url", $OpenAiBaseUrl)
        }
        if ($DryRun) {
            $phase4Args += "--dry-run"
        } else {
            Ensure-ApiKey -KeyName "GEMINI_API_KEY" -KeyValue $env:GEMINI_API_KEY -ProviderName "Gemini"
        }
    }
    "huggingface" {
        $phase4Args = @(
            "phase4.py",
            "--provider", "huggingface",
            "--model", $Model,
            "--phase3-dir", $Phase3OutputDir,
            "--phase2-dir", $Phase2OutputDir,
            "--output-dir", $Phase4OutputDir,
            "--temperature", $Temperature.ToString([System.Globalization.CultureInfo]::InvariantCulture),
            "--max-output-tokens", $MaxTokens.ToString(),
            "--limit", $Limit.ToString()
        )
        if (-not [string]::IsNullOrWhiteSpace($HuggingFaceBaseUrl)) {
            $phase4Args += @("--base-url", $HuggingFaceBaseUrl)
        }
        if ($DryRun) {
            $phase4Args += "--dry-run"
        } else {
            Ensure-ApiKey -KeyName "HF_TOKEN" -KeyValue $env:HF_TOKEN -ProviderName "Hugging Face"
        }
    }
    default {
        throw "Unsupported provider '$Provider'. Use 'openai', 'gemini', or 'huggingface'."
    }
}

Write-Host "Running Phase 1..."
Invoke-Python @("phase1.py", "--data-dir", $Phase1DataDir, "--output-dir", $Phase1OutputDir, "--positive-threshold", $PositiveThreshold.ToString(), "--test-ratio", (($TestRatioPercent / 100.0).ToString([System.Globalization.CultureInfo]::InvariantCulture)), "--min-test-items", "1")

Write-Host "Running Phase 2..."
Invoke-Python @("phase2.py", "--phase1-dir", $Phase1OutputDir, "--data-dir", $Phase1DataDir, "--output-dir", $Phase2OutputDir, "--bundle-size", $BundleSize.ToString(), "--max-bundles-per-user", $MaxBundlesPerUser.ToString(), "--seed", "42")

Write-Host "Running Phase 3..."
Invoke-Python @("phase3.py", "--phase1-dir", $Phase1OutputDir, "--phase2-dir", $Phase2OutputDir, "--output-dir", $Phase3OutputDir, "--provider", "openai_compatible", "--model", $Model, "--temperature", $Temperature.ToString([System.Globalization.CultureInfo]::InvariantCulture), "--max-tokens", $MaxTokens.ToString(), "--max-history-titles", "30", "--bundle-limit", $Limit.ToString())

Write-Host "Running Phase 4..."
Invoke-Python $phase4Args

Write-Host "Running Phase 5..."
Invoke-Python @("phase5.py", "--phase4-dir", $Phase4OutputDir, "--output-dir", $Phase5OutputDir, "--ks", "1,3,5,10")

Write-Host "Pipeline complete"
Write-Host "Outputs:"
Write-Host "  Phase 1 -> $Phase1OutputDir"
Write-Host "  Phase 2 -> $Phase2OutputDir"
Write-Host "  Phase 3 -> $Phase3OutputDir"
Write-Host "  Phase 4 -> $Phase4OutputDir"
Write-Host "  Phase 5 -> $Phase5OutputDir"
