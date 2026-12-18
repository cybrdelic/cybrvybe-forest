<#
.SYNOPSIS
    Creates branded Windows Desktop shortcuts for every CYBRVYBE Forest standalone example
    under Desktop\CYBR Examples\04 Cybrvybe-Forest\.
#>
[CmdletBinding()]
param(
    [string]$DesktopRoot = (Join-Path ([Environment]::GetFolderPath('Desktop')) 'CYBR Examples\04 Cybrvybe-Forest')
)

$ErrorActionPreference = 'Stop'
$examplesDir = $PSScriptRoot
$repoRoot    = Split-Path -Parent $examplesDir
$pythonExe   = (Get-Command python -ErrorAction Stop).Source

$iconCandidate = Join-Path (Split-Path -Parent $repoRoot) 'shortcut-icons\simulature-forest.ico'
$iconLoc = if (Test-Path $iconCandidate) { "$iconCandidate,0" } else { "$env:SystemRoot\System32\SHELL32.dll,21" }

New-Item -ItemType Directory -Force -Path $DesktopRoot | Out-Null
$wsh = New-Object -ComObject WScript.Shell

function New-Shortcut {
    param([string]$Name, [string]$Target, [string]$Arguments, [string]$WorkingDir, [string]$Description)
    $lnkPath = Join-Path $DesktopRoot "$Name.lnk"
    $sc = $wsh.CreateShortcut($lnkPath)
    $sc.TargetPath       = $Target
    $sc.Arguments        = $Arguments
    $sc.WorkingDirectory = $WorkingDir
    $sc.IconLocation     = $iconLoc
    $sc.Description      = $Description
    $sc.Save()
    Write-Host "  [OK] $lnkPath"
}

Write-Host "Installing CYBRVYBE Forest example shortcuts -> $DesktopRoot"

New-Shortcut `
    -Name '01 4-Species Micro-Grove (Live RT)' `
    -Target $pythonExe `
    -Arguments "`"$(Join-Path $examplesDir '01_micro_grove_4species.py')`" --interactive" `
    -WorkingDir $examplesDir `
    -Description 'Build 4-species native bark micro-grove GLB and open live Vulkan 1.3 RT window'

New-Shortcut `
    -Name '02 Yosemite Ecology & Mycelium Map' `
    -Target $pythonExe `
    -Arguments "`"$(Join-Path $examplesDir '02_ecology_and_mycelium_map.py')`" --show" `
    -WorkingDir $examplesDir `
    -Description 'Parse SV18 terrain, SFM1 tree census & SMH1 Wood-Wide Web highways and open map'

New-Shortcut `
    -Name '03 Yosemite Forest Live RT Tour' `
    -Target $pythonExe `
    -Arguments "`"$(Join-Path $examplesDir '03_forest_camera_tour.py')`" --interactive" `
    -WorkingDir $examplesDir `
    -Description 'Verify asset links and launch live interactive Yosemite Valley Forest RT Studio'

New-Shortcut `
    -Name 'Run All Forest Examples (Headless Verify)' `
    -Target $pythonExe `
    -Arguments "`"$(Join-Path $examplesDir 'run_all.py')`" --pause" `
    -WorkingDir $examplesDir `
    -Description 'Run all 3 CYBRVYBE Forest standalone examples in headless verification mode'

Write-Host "Installed 4 CYBRVYBE Forest shortcuts successfully."
