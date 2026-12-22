<#
.SYNOPSIS
  AmpereXceed-Dense (`axd`) Windows x64 Installer (sm_80 / sm_86 Ampere)
.EXAMPLE
  irm https://raw.githubusercontent.com/wjsghk7664/AmpereXceed-Dense/main/scripts/install.ps1 | iex
#>
param(
  [string]$Version = "latest",
  [string]$InstallDir = "$env:LOCALAPPDATA\AmpereXceed",
  [string]$Repo = "wjsghk7664/AmpereXceed-Dense",
  [switch]$NoPath
)

$ErrorActionPreference = "Stop"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

if (-not [Environment]::Is64BitOperatingSystem) {
  throw "AmpereXceed-Dense requires 64-bit Windows (x64)."
}

$Candidates = @(
  "axd-win64-sm80-sm86.exe",
  "axd-win64-sm80-sm86.zip",
  "axd-win64-sm86.exe",
  "axd-win64-sm86.zip"
)

if ($Version -eq "latest") {
  $BaseUrl = "https://github.com/$Repo/releases/latest/download"
} else {
  $BaseUrl = "https://github.com/$Repo/releases/download/$Version"
}

$TmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("axd-install-" + [Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $TmpDir -Force | Out-Null

try {
  $SumPath = Join-Path $TmpDir "SHA256SUMS.txt"
  Write-Host "[axd] Fetching SHA256SUMS.txt ($Version) from $Repo..."
  Invoke-WebRequest -Uri "$BaseUrl/SHA256SUMS.txt" -OutFile $SumPath -UseBasicParsing

  $Sums = @{}
  foreach ($line in Get-Content -Path $SumPath) {
    $trim = $line.Trim()
    if ($trim -match '^([0-9a-fA-F]{64})\s+\*?(?:\./)?(.+)$') {
      $Sums[$Matches[2].Trim()] = $Matches[1].ToLowerInvariant()
    }
  }

  $Asset = $null
  $Expected = $null
  foreach ($cand in $Candidates) {
    if ($Sums.ContainsKey($cand)) {
      $Asset = $cand
      $Expected = $Sums[$cand]
      break
    }
  }
  if (-not $Asset -or -not $Expected) {
    throw "Could not find a matching Windows x64 asset in SHA256SUMS.txt (checked: $($Candidates -join ', '))"
  }

  $BinPath = Join-Path $TmpDir $Asset
  Write-Host "[axd] Downloading $Asset ($Version) from $Repo..."
  Invoke-WebRequest -Uri "$BaseUrl/$Asset" -OutFile $BinPath -UseBasicParsing

  $Actual = (Get-FileHash -Path $BinPath -Algorithm SHA256).Hash.ToLowerInvariant()
  if ($Actual -ne $Expected) {
    throw "SHA-256 mismatch for $Asset! Expected=$Expected Actual=$Actual"
  }
  Write-Host "[axd] SHA-256 verified ($($Actual.Substring(0, 16))...)"

  $SrcExe = $BinPath
  if ($Asset.EndsWith(".zip", [System.StringComparison]::OrdinalIgnoreCase)) {
    $ExtractDir = Join-Path $TmpDir "extract"
    Expand-Archive -Path $BinPath -DestinationPath $ExtractDir -Force
    $Found = Get-ChildItem -Path $ExtractDir -Recurse -File -Filter "*.exe" |
      Where-Object { $_.Name -ieq "axd.exe" -or $_.Name -like "axd-win64-*.exe" } |
      Select-Object -First 1
    if (-not $Found) {
      throw "Archive $Asset did not contain axd.exe"
    }
    $SrcExe = $Found.FullName
  }

  New-Item -ItemType Directory -Path $InstallDir -Force | Out-Null
  $DestExe = Join-Path $InstallDir "axd.exe"
  Copy-Item -Path $SrcExe -Destination $DestExe -Force
  Write-Host "[axd] Installed to $DestExe"

  if (-not $NoPath) {
    $UserPath = [Environment]::GetEnvironmentVariable("Path", "User")
    $Entries = @()
    if ($UserPath) { $Entries = $UserPath -split ";" | Where-Object { $_ -ne "" } }
    if ($Entries -notcontains $InstallDir) {
      $NewPath = if ($UserPath) { "$UserPath;$InstallDir" } else { $InstallDir }
      [Environment]::SetEnvironmentVariable("Path", $NewPath, "User")
      $env:Path = "$env:Path;$InstallDir"
      Write-Host "[axd] Added $InstallDir to User PATH (restart terminal if needed)."
    }
  }

  & $DestExe --version
  Write-Host ""
  Write-Host "Quick Start:"
  Write-Host "  axd probe"
  Write-Host "  axd pull hf:<org>/<repo>"
  Write-Host "  axd serve"
} finally {
  Remove-Item -Path $TmpDir -Recurse -Force -ErrorAction SilentlyContinue
}
