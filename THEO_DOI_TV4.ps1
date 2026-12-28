param(
    [int]$PollSeconds = 3,
    [int]$MaxRetries = 2,
    [int]$RetryCooldownSeconds = 30,
    [string]$PythonExe = ""
)

$ErrorActionPreference = "Continue"

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path

function Resolve-WorkingPython([string]$Preferred) {
    $candidates = @()
    if ($Preferred) { $candidates += $Preferred }
    $candidates += @(
        (Join-Path $Root ".venv\Scripts\python.exe"),
        (Join-Path $env:USERPROFILE "miniconda3\envs\badminton-cv\python.exe"),
        (Join-Path $env:USERPROFILE "anaconda3\envs\badminton-cv\python.exe"),
        "py",
        "python"
    )
    foreach ($c in $candidates) {
        if (-not $c) { continue }
        $isPath = ($c -like "*\*") -or ($c -like "*/*")
        if ($isPath -and -not (Test-Path $c)) { continue }
        try {
            & $c -c "import cv2, pandas, scipy, matplotlib" 2>$null | Out-Null
            if ($LASTEXITCODE -eq 0) { return $c }
        } catch {}
    }
    foreach ($fallback in @("py", "python")) {
        try {
            & $fallback --version 2>$null | Out-Null
            if ($LASTEXITCODE -eq 0) { return $fallback }
        } catch {}
    }
    throw "Khong tim thay Python hop le. Hay cai Python 3.10+ va chay: pip install -r requirements.txt"
}

$Py = Resolve-WorkingPython $PythonExe
Write-Host "[WATCHER] Python duoc chon: $Py"

$Tv3Outputs = Join-Path $Root "pipeline_TV1_to_TV3\outputs"
$Tv4Dir     = Join-Path $Root "tv4_heatmap_eval"
$Tv4Outputs = Join-Path $Tv4Dir "outputs"
$MetricsPy  = Join-Path $Tv4Dir "src\metrics_3x3.py"
$RenderPy   = Join-Path $Tv4Dir "src\render_heatmaps.py"
$MakeV5Py   = Join-Path $Tv4Dir "make_v5.py"
$LockFile   = Join-Path $Root ".tv4_watcher.lock"
$LogDir     = Join-Path $Tv4Outputs "_watcher_logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

# Tránh chạy trùng 2 cửa sổ Watcher cùng lúc (MO_APP_VA_TV4.bat + app_tv1_to_tv3.py)
if (Test-Path $LockFile) {
    $oldPidStr = (Get-Content $LockFile -ErrorAction SilentlyContinue | Select-Object -First 1)
    if ($oldPidStr) {
        $oldPid = 0
        if ([int]::TryParse($oldPidStr.Trim(), [ref]$oldPid) -and $oldPid -gt 0 -and $oldPid -ne $PID) {
            if (Get-Process -Id $oldPid -ErrorAction SilentlyContinue) {
                Write-Host "[WATCHER] Da co TV4 Watcher dang chay (PID $oldPid) -> thoat ban trung lap."
                exit 0
            }
        }
    }
}
Set-Content -Path $LockFile -Value "$PID" -Encoding ascii

$Handled   = @{}
$Attempts  = @{}
$NextRetry = @{}

function Get-MissingTv4Outputs([string]$matchDir) {
    $missing = @()
    $imgs = @(
        "heatmap_cumulative.png",
        "heatmap_decay_end.png",
        "heatmap_grid_3x3.png"
    )
    foreach ($name in $imgs) {
        if (-not (Test-Path (Join-Path $matchDir $name))) {
            $missing += $name
        }
    }
    $videoPath = Join-Path $matchDir "heatmap_video.mp4"
    if (-not (Test-Path $videoPath) -or ((Get-Item $videoPath).Length -le 0)) {
        $missing += "heatmap_video.mp4"
    }
    return $missing
}

function Invoke-LoggedPython([string]$Label, [string]$ScriptPath, [string]$MatchId, [string]$LogFile) {
    if (-not (Test-Path $ScriptPath)) {
        Write-Host "[TV4 AUTO] Khong tim thay script cho ${Label}: $ScriptPath"
        return $false
    }
    Add-Content -Path $LogFile -Value "`n--- [$Label] $(Get-Date -Format 'HH:mm:ss') ---"
    if ($Label -eq "render_heatmaps") {
        & $Py $ScriptPath 2>&1 | ForEach-Object {
            $line = $_.ToString()
            Add-Content -Path $LogFile -Value $line
            if ($line -match 'Rendered|error|Error|Traceback|Exception|FAILED') {
                Write-Host $line
            }
        }
    }
    else {
        & $Py $ScriptPath --match-id $MatchId 2>&1 | ForEach-Object {
            $line = $_.ToString()
            Add-Content -Path $LogFile -Value $line
            if ($Label -ne "make_v5" -or $line -match '^\[OK\]|error|Error|Traceback|Exception|FAILED') {
                Write-Host $line
            }
        }
    }
    $code = $LASTEXITCODE
    if ($code -ne 0) {
        Write-Host "[TV4 AUTO] $Label loi (exit=$code). Xem log: $LogFile"
        return $false
    }
    return $true
}

$env:MPLBACKEND = "Agg"
Write-Host "[WATCHER] Dang theo doi TV1-TV3 -> TV4 tai: $Tv3Outputs"

try {
    while ($true) {
        $now = Get-Date
        if (Test-Path $Tv3Outputs) {
            foreach ($csv in Get-ChildItem -Path $Tv3Outputs -Filter "trajectory_tv3_clean.csv" -Recurse -ErrorAction SilentlyContinue) {
                $matchDir = $csv.Directory
                $matchId  = $matchDir.Name
                $forceFlag = Join-Path $matchDir.FullName ".force_tv4"
                $key      = "$matchId|$($csv.LastWriteTimeUtc.Ticks)|$($csv.Length)"

                $forced = $false
                if (Test-Path $forceFlag) {
                    $forced = $true
                    $Handled.Remove($key)
                    $Attempts.Remove($key)
                    $NextRetry.Remove($key)
                    Remove-Item $forceFlag -Force -ErrorAction SilentlyContinue
                    Write-Host "[TV4 AUTO] Nhan co .force_tv4 -> reset retry cho '$matchId'."
                }

                if ($Handled.ContainsKey($key)) { continue }

                # Nếu trận đã có đủ ảnh + video TV4 mới hơn CSV (và không có cờ .force_tv4) thì bỏ qua ngay,
                # tránh render lại các trận cũ tốn CPU khi mở app chạy video mới!
                $dstMatchCheck = Join-Path $Tv4Outputs $matchId
                $existingVideo = Join-Path $dstMatchCheck "heatmap_video.mp4"
                if ((-not $forced) -and (Test-Path $existingVideo) -and ((Get-MissingTv4Outputs $dstMatchCheck).Count -eq 0)) {
                    if ((Get-Item $existingVideo).LastWriteTimeUtc -ge $csv.LastWriteTimeUtc) {
                        $Handled[$key] = $true
                        continue
                    }
                }

                $curAttempts = if ($Attempts.ContainsKey($key)) { [int]$Attempts[$key] } else { 0 }
                if ($curAttempts -ge $MaxRetries) { continue }

                if ($NextRetry.ContainsKey($key) -and ($now -lt $NextRetry[$key])) { continue }

                $len1 = $csv.Length
                Start-Sleep -Seconds 2
                $csv.Refresh()
                if ($csv.Length -ne $len1 -or $csv.Length -eq 0) { continue }

                $Attempts[$key] = $curAttempts + 1
                $dstMatch = Join-Path $Tv4Outputs $matchId
                New-Item -ItemType Directory -Force -Path $dstMatch | Out-Null
                $matchLog = Join-Path $LogDir "$matchId.log"

                $staged = @()
                foreach ($name in @("trajectory_tv3_clean.csv", "trajectory_tv3_stats.json")) {
                    $srcFile = Join-Path $matchDir.FullName $name
                    $dstFile = Join-Path $dstMatch $name
                    if (Test-Path $srcFile) {
                        Copy-Item $srcFile $dstFile -Force
                        $staged += $dstFile
                    }
                }
                $srcCal = Join-Path $matchDir.FullName "tv1_calibration"
                $dstCal = Join-Path $dstMatch "tv1_calibration"
                if (Test-Path $srcCal) {
                    Copy-Item $srcCal $dstCal -Recurse -Force
                    $staged += $dstCal
                }

                $env:PYTHONPATH = $Tv4Dir
                $startTime = Get-Date
                Write-Host "`n[TV4 AUTO] Bat dau xu ly '$matchId' (lan $($Attempts[$key])/$MaxRetries)..."
                $ok = $true
                try {
                    Push-Location $Tv4Dir

                    if (-not (Invoke-LoggedPython "metrics_3x3" $MetricsPy $matchId $matchLog)) { $ok = $false }
                    if ($ok -and -not (Invoke-LoggedPython "render_heatmaps" $RenderPy $matchId $matchLog)) { $ok = $false }

                    $videoPath = Join-Path $dstMatch "heatmap_video.mp4"
                    $needV5 = (-not (Test-Path $videoPath)) -or ((Get-Item $videoPath).LastWriteTime -lt $startTime)
                    if ($ok -and $needV5) {
                        if (-not (Invoke-LoggedPython "make_v5" $MakeV5Py $matchId $matchLog)) { $ok = $false }
                    }

                    if ($ok) {
                        $missing = Get-MissingTv4Outputs $dstMatch
                        if ($missing.Count -gt 0) {
                            $ok = $false
                            Write-Host "[TV4 AUTO] Thieu dau ra cho '$matchId': $($missing -join ', ') (log: $matchLog)"
                        }
                    }
                }
                catch {
                    $ok = $false
                    Add-Content -Path $matchLog -Value "[EXCEPTION] $_"
                    Write-Host "[TV4 AUTO] Loi '$matchId': $_"
                }
                finally {
                    Pop-Location -ErrorAction SilentlyContinue
                    if ($ok) {
                        foreach ($p in $staged) {
                            Remove-Item $p -Recurse -Force -ErrorAction SilentlyContinue
                        }
                    }
                }

                if ($ok) {
                    $Handled[$key] = $true
                    $vidInfo = Get-Item (Join-Path $dstMatch "heatmap_video.mp4") -ErrorAction SilentlyContinue
                    Write-Host "[TV4 AUTO] Hoan tat '$matchId' (video: $($vidInfo.Length) bytes, $($vidInfo.LastWriteTime))."
                }
                else {
                    if ($Attempts[$key] -ge $MaxRetries) {
                        Write-Host "[TV4 AUTO] Tam dung '$matchId' sau $MaxRetries lan loi. Xem $matchLog"
                    }
                    else {
                        $NextRetry[$key] = (Get-Date).AddSeconds($RetryCooldownSeconds)
                        Write-Host "[TV4 AUTO] Chua hoan tat '$matchId' - thu lai sau ${RetryCooldownSeconds}s."
                    }
                }
            }
        }
        Start-Sleep -Seconds $PollSeconds
    }
}
finally {
    if (Test-Path $LockFile) {
        $lockPid = (Get-Content $LockFile -ErrorAction SilentlyContinue | Select-Object -First 1).Trim()
        if ($lockPid -eq "$PID") {
            Remove-Item $LockFile -Force -ErrorAction SilentlyContinue
        }
    }
}

