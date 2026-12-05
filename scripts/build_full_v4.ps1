# Continue the full v4 hand pipeline after extract_remaining_landmarks_v4.py.
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)
$python = '.\.venv\Scripts\python.exe'
$failures = @()
$logRoot = 'data\quality_reports\v4_full_stage_logs'
New-Item -ItemType Directory -Path $logRoot -Force | Out-Null

function Run-Stage($name, [string[]]$arguments) {
    Write-Host "Running $name"
    $log = Join-Path $logRoot ($name.Replace(' ', '_') + '.log')
    & $python @arguments *> $log
    if ($LASTEXITCODE -ne 0) {
        $script:failures += $name
        Get-Content $log | Select-Object -Last 5
    }
    Write-Host "$name exit=$LASTEXITCODE"
}

Run-Stage 'identity' @('-m','scripts.correct_hand_identity_v2',
    '--input-root','data\landmarks_v4_full_raw',
    '--output-root','data\landmarks_v4_full_corrected',
    '--report-root','data\quality_reports\hand_identity_v4_full')
Run-Stage 'arm motion' @('scripts\build_motion_v2.py','--config','configs\motion_v4_full.json')
Run-Stage 'hand orientation' @('-m','scripts.build_hand_orientation_v2',
    '--frame-alignment','torso',
    '--landmark-root','data\landmarks_v2_corrected',
    '--landmark-root','data\landmarks_v4_full_corrected',
    '--motion-root','data\processed\motion_v2_corrected',
    '--motion-root','data\processed\motion_v4_full',
    '--output-root','data\processed\hand_orientation_v4_full',
    '--report-root','data\quality_reports\hand_orientation_v4_full')
Run-Stage 'hand retarget' @('-m','scripts.retarget_hands_v2',
    '--image-aligned',
    '--landmark-root','data\landmarks_v2_corrected',
    '--landmark-root','data\landmarks_v4_full_corrected',
    '--motion-root','data\processed\motion_v2_corrected',
    '--motion-root','data\processed\motion_v4_full',
    '--orientation-root','data\processed\hand_orientation_v4_full',
    '--output-root','data\processed\hand_retarget_v4_full',
    '--report-root','data\quality_reports\hand_retarget_v4_full')
Run-Stage 'previews' @('-m','scripts.export_full_v4_previews',
    '--hand-root','data\processed\hand_retarget_v4_full')
Run-Stage 'coverage summary' @('-m','scripts.summarize_full_v4')
Run-Stage 'preview quality' @('-m','scripts.export_full_v4_previews',
    '--hand-root','data\processed\hand_retarget_v4_full')

if ($failures.Count) {
    Write-Error "Stages with errors: $($failures -join ', ')"
    exit 1
}
Write-Host 'Full v4 pipeline completed.'
