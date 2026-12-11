param([ValidateRange(1, 60)][int]$RefreshSeconds = 3)

$Host.UI.RawUI.WindowTitle = 'REASON - Live training monitor'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new()
$queuePath = Join-Path $PSScriptRoot 'work_dir\ntu120\all_runs_status.json'

while ($true) {
    Clear-Host
    Write-Host ('REASON LIVE | ' + (Get-Date -Format 'yyyy-MM-dd HH:mm:ss')) -ForegroundColor Cyan
    Write-Host 'Ctrl+C or close this window to stop monitoring. Training keeps running.'
    try {
        $queue = Get-Content -LiteralPath $queuePath -Raw -Encoding UTF8 -ErrorAction Stop | ConvertFrom-Json
        $complete = @($queue.jobs | Where-Object { $_.status -eq 'complete' }).Count
        Write-Host ("Queue: {0} | Completed runs: {1}/{2}" -f $queue.status, $complete, @($queue.jobs).Count)
        $active = $queue.jobs | Where-Object { $_.status -eq 'running' } | Select-Object -First 1
        if ($queue.error) { Write-Host $queue.error -ForegroundColor Red }
        if ($active) {
            Write-Host ("Active: {0}/{1} | Target: {2} epochs" -f $active.split, $active.stream, $queue.epochs_per_run) -ForegroundColor Green
            $runDir = Join-Path $PSScriptRoot ("work_dir\ntu120\{0}\{1}" -f $active.split, $active.stream)
            $progressPath = Join-Path $runDir 'progress_latest.json'
            if (Test-Path -LiteralPath $progressPath) {
                $progress = Get-Content -LiteralPath $progressPath -Raw -Encoding UTF8 | ConvertFrom-Json
                Write-Host ("Completed epochs: {0}/{1} ({2:N1}%) | Test Action Top-1: {3:N2}%" -f $progress.completed_epochs, $progress.total_epochs, $progress.progress_pct, $progress.action_top1_pct)
                Write-Host ("Test concept accuracy: {0:N2}% | Spatial: {1:N2}% | Temporal: {2:N2}% | All-concepts exact match: {3:N2}%" -f $progress.concept_accuracy_pct, $progress.spatial_accuracy_pct, $progress.temporal_accuracy_pct, $progress.concept_exact_match_pct)
            }
            $checkpoint = Join-Path $runDir 'last.pth'
            if (Test-Path -LiteralPath $checkpoint) {
                Write-Host ('Latest checkpoint: ' + (Get-Item -LiteralPath $checkpoint).LastWriteTime)
            }
            $logPath = Join-Path $runDir 'train_log.txt'
            if (Test-Path -LiteralPath $logPath) {
                Write-Host ("`nLive log (updated {0}):" -f (Get-Item -LiteralPath $logPath).LastWriteTime)
                Get-Content -LiteralPath $logPath -Tail 30 -Encoding UTF8 |
                    Where-Object { -not [string]::IsNullOrWhiteSpace($_) } |
                    Select-Object -Last 8 | ForEach-Object { Write-Host $_ }
            }
        }
    } catch {
        Write-Host ('Waiting for status: ' + $_.Exception.Message) -ForegroundColor Yellow
    }
    Write-Host "`nGPU:" -ForegroundColor Cyan
    & nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,power.draw --format=csv,noheader
    Start-Sleep -Seconds $RefreshSeconds
}
