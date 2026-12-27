# Memory test for llama.cpp. Double-click START.bat to run it. See README.txt.
# Uses only this folder and the local address 127.0.0.1. Changes no settings. Needs no administrator rights.
param([switch]$Rehearse)
$ErrorActionPreference = 'Stop'
$kit = Split-Path -Parent $MyInvocation.MyCommand.Path
$bin = Join-Path $kit 'llama'
$work = Join-Path $kit 'work'
$out = Join-Path $kit 'results'
$MinimumFree = 3e9
$script:server = $null
[Net.ServicePointManager]::Expect100Continue = $false

function Say($text) { Write-Host $text }
function Clean($text) { ([string]$text).Replace($kit, '<kit>').Replace($kit.Replace('\', '/'), '<kit>').Replace($kit.Replace('\', '\\'), '<kit>') }
function Stop-Server {
    if ($script:server) { try { if (-not $script:server.HasExited) { $script:server.Kill(); [void]$script:server.WaitForExit(20000) } } catch {} ; $script:server = $null }
}
function Free-Ram { [double](Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory * 1024 }

function Invoke-Local($port, $method, $path, $body, $seconds) {
    $request = [Net.HttpWebRequest]::Create("http://127.0.0.1:$port$path")
    $request.Method = $method; $request.Proxy = $null; $request.KeepAlive = $false
    $request.Timeout = $seconds * 1000; $request.ReadWriteTimeout = $seconds * 1000
    if ($method -eq 'POST') {
        $bytes = [Text.Encoding]::UTF8.GetBytes($body)
        $request.ContentType = 'application/json'; $request.ContentLength = $bytes.Length
        $stream = $request.GetRequestStream(); $stream.Write($bytes, 0, $bytes.Length); $stream.Close()
    }
    $response = $request.GetResponse()
    $reader = New-Object IO.StreamReader($response.GetResponseStream(), [Text.Encoding]::UTF8)
    try { $reader.ReadToEnd() } finally { $reader.Close(); $response.Close() }
}

function Test-Hashes {
    Say 'Checking the files. This takes about a minute.'
    foreach ($line in Get-Content (Join-Path $kit 'SHA256.txt')) {
        if (-not $line.Trim()) { continue }
        $hash, $name = $line -split '  ', 2
        $path = Join-Path $kit $name
        if (-not (Test-Path -LiteralPath $path)) { throw "Missing file: $name. Please copy the folder again." }
        if ((Get-FileHash -Algorithm SHA256 -LiteralPath $path).Hash -ne $hash) { throw "Damaged file: $name. Please copy the folder again." }
    }
}

function Measure-Visit($file, $threads, $off, $round) {
    if ((Free-Ram) -lt $MinimumFree) { throw 'Less than 3 GB of RAM is free. Please close other programs and start again. Finished visits are kept.' }
    $listener = New-Object Net.Sockets.TcpListener([Net.IPAddress]::Loopback, 0)
    $listener.Start(); $port = $listener.LocalEndpoint.Port; $listener.Stop()
    $log = Join-Path $work 'server.err.txt'; $stdout = Join-Path $work 'server.out.txt'
    Remove-Item -LiteralPath $log, $stdout -ErrorAction SilentlyContinue
    $options = "-m `"$kit\models\$file.gguf`" --host 127.0.0.1 --port $port --load-mode none -t $threads -tb $threads -ngl 0 -np 1 -c 1280 -b 2048 -ub 512 -ctk f16 -ctv f16 " +
        "--cache-ram 0 --cache-reuse 0 --no-context-shift --no-warmup --spec-type none --no-ui --slots --slot-save-path `"$work`" --offline -fit off -lv 4"
    # Environment variables are set for this script and its child only. They disappear when the window closes.
    foreach ($name in @([Environment]::GetEnvironmentVariables('Process').Keys)) { if ($name -like 'GGML_*' -or $name -like 'LLAMA_ARG_*') { [Environment]::SetEnvironmentVariable($name, $null, 'Process') } }
    if ($off) { $env:GGML_CPU_TILED_MM = '0' }
    $clock = [Diagnostics.Stopwatch]::StartNew()
    try {
        $script:server = Start-Process -FilePath (Join-Path $bin 'llama-server.exe') -ArgumentList $options -WorkingDirectory $kit -NoNewWindow -PassThru -RedirectStandardError $log -RedirectStandardOutput $stdout
        [void]$script:server.Handle
        while ($true) {
            if ($script:server.HasExited -or $clock.Elapsed.TotalSeconds -gt 240) { throw 'llama-server did not start' }
            try { if ((Invoke-Local $port 'GET' '/health' $null 3) -match '"ok"') { break } } catch { Start-Sleep -Milliseconds 300 }
        }
        $speed = @{ short = @(); long = @() }
        $order = @(@('dev-short-ledger', $true), @('dev-long-inventory', $true))
        foreach ($i in 1..2) { foreach ($name in 'dev-short-ledger', 'dev-short-route', 'dev-long-inventory', 'dev-long-garden') { $order += , @($name, $false) } }
        foreach ($step in $order) {
            [void](Invoke-Local $port 'POST' '/slots/0?action=erase' '{}' 30)
            $body = '{"prompt": [' + ($prompts.($step[0]) -join ',') + '], "stream": true, "return_tokens": true, "cache_prompt": false, "n_predict": 64, "id_slot": 0, "seed": 307, "temperature": 0, "ignore_eos": true}'
            $answer = Invoke-Local $port 'POST' '/completion' $body 600
            $last = (($answer -split "`n") | Where-Object { $_ -like 'data: *' -and $_ -like '*"timings"*' } | Select-Object -Last 1)
            if (-not $last) { throw 'The server gave no final answer' }
            $final = $last.Substring(6) | ConvertFrom-Json
            if ($final.timings.predicted_n -ne 64 -or $final.timings.prompt_n -ne $prompts.($step[0]).Count) { throw 'A request had the wrong length' }
            if (-not $step[1]) { $kind = $step[0].Split('-')[1]; $speed[$kind] += [double]$final.timings.predicted_per_second }
        }
        $script:server.Refresh()
        $peak = $script:server.PeakWorkingSet64; $commit = $script:server.PeakPagedMemorySize64
        $library = ($script:server.Modules | Where-Object { $_.ModuleName -like 'ggml-cpu*' } | ForEach-Object { $_.ModuleName }) -join ' '
    } finally { Stop-Server; Remove-Item Env:GGML_CPU_TILED_MM -ErrorAction SilentlyContinue }
    $text = [IO.File]::ReadAllText($log) + [IO.File]::ReadAllText($stdout)
    foreach ($needed in 'load_mode = none', "n_threads = $threads (n_threads_batch = $threads)", 'offloaded 0/') { if (-not $text.Contains($needed)) { throw "The server log lacks: $needed" } }
    $size = (Get-Item -LiteralPath "$kit\models\$file.gguf").Length
    $features = if ($text -match 'system_info:[^\r\n]*') { $matches[0] } else { '' }
    $visit = [ordered]@{ file = $file; threads = $threads; tiled_path_off = [bool]$off; round = $round; status = 'completed'; file_bytes = $size
        cpu_library = $library; cpu_features = (Clean $features); short_tokens_per_second = [math]::Round(($speed.short | Measure-Object -Average).Average, 2)
        long_tokens_per_second = [math]::Round(($speed.long | Measure-Object -Average).Average, 2); seconds = [math]::Round($clock.Elapsed.TotalSeconds, 1) }
    if (-not $Rehearse) { $visit.peak_working_set_bytes = $peak; $visit.peak_commit_bytes = $commit; $visit.overhead_mb = [math]::Round(($peak - $size) / 1e6, 3) }
    $visit
}

$lock = $null
try {
    if (-not [Environment]::Is64BitOperatingSystem) { throw 'This test needs 64-bit Windows.' }
    foreach ($folder in $work, $out) { [void](New-Item -ItemType Directory -Force -Path $folder) }
    try { $lock = [IO.File]::Open((Join-Path $work 'lock'), 'OpenOrCreate', 'ReadWrite', 'None') } catch { throw 'The test is already running in another window.' }
    $missing = 'msvcp140.dll', 'vcruntime140.dll', 'vcruntime140_1.dll' | Where-Object { -not (Test-Path (Join-Path ([Environment]::SystemDirectory) $_)) }
    if ($missing) { throw "This computer lacks $($missing -join ', ') (Microsoft Visual C++ runtime). Please do not install anything. Just tell us." }
    Test-Hashes
    $prompts = [IO.File]::ReadAllText((Join-Path $kit 'prompts.json')) | ConvertFrom-Json
    $cpu = @(Get-CimInstance Win32_Processor)
    $os = Get-CimInstance Win32_OperatingSystem
    $logical = ($cpu | Measure-Object NumberOfLogicalProcessors -Sum).Sum
    $few, $many = if ($logical -lt 8) { 2, 4 } else { 4, 8 }
    Add-Type -AssemblyName System.Windows.Forms
    $machine = [ordered]@{ processor = $cpu[0].Name.Trim(); cores = ($cpu | Measure-Object NumberOfCores -Sum).Sum; logical_processors = $logical
        ram_gb = [math]::Round($os.TotalVisibleMemorySize / 1MB, 1); windows = "$($os.Caption) $($os.Version)"; on_mains_power = ([Windows.Forms.SystemInformation]::PowerStatus.PowerLineStatus.ToString()) }
    $plan = @(@('q4_k', $few, $false), @('q5_k', $many, $false), @('q5_k', $few, $false), @('q4_k', $many, $false), @('q5_k', $many, $true))
    $rounds = if ($Rehearse) { 0 } else { 3 }
    $file = Get-ChildItem -LiteralPath $out -Filter 'result-*.json' | Where-Object { -not ((Get-Content -Raw -LiteralPath $_.FullName | ConvertFrom-Json).finished) } | Select-Object -First 1
    $visits = New-Object Collections.ArrayList
    if ($file) { $path = $file.FullName; foreach ($v in (Get-Content -Raw -LiteralPath $path | ConvertFrom-Json).visits) { [void]$visits.Add($v) } ; Say "Continuing after $($visits.Count) saved visits." }
    else { $path = Join-Path $out ("result-" + [Guid]::NewGuid().ToString('N').Substring(0, 8) + '.json') }
    $save = { param($finished) [ordered]@{ kit = 1; build = 'b12900'; machine = $machine; visits = $visits; finished = $finished } | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $path -Encoding UTF8 }
    if ($Rehearse) { Measure-Visit 'q5_k' $many $true 0 | ConvertTo-Json; return }
    $total = 5 * $rounds; $n = 0
    foreach ($round in 1..$rounds) {
        $rows = @(0..4 | ForEach-Object { , $plan[($_ + $round - 1) % 5] })        # the comma keeps each setup whole; the starting setup moves by one each round
        foreach ($row in $rows) {
            $n++
            $same = @($visits | Where-Object { $_.file -eq $row[0] -and $_.threads -eq $row[1] -and $_.tiled_path_off -eq $row[2] -and $_.round -eq $round })
            if (@($same | Where-Object { $_.status -eq 'completed' }).Count -or $same.Count -ge 2) { continue }
            foreach ($attempt in ($same.Count + 1)..2) {
                Say "Visit $n of ${total}: $($row[0]), $($row[1]) threads"
                try { $visit = Measure-Visit $row[0] $row[1] $row[2] $round }
                catch {
                    if ($_.Exception.Message -like '*RAM*') { throw }
                    $visit = [ordered]@{ file = $row[0]; threads = $row[1]; tiled_path_off = $row[2]; round = $round; status = 'invalid'; reason = (Clean $_.Exception.Message) }
                }
                [void]$visits.Add([pscustomobject]$visit); & $save $false
                if ($visit.status -eq 'completed') { break }
            }
        }
    }
    & $save $true
    Say ''; Say 'Finished. Thank you! Please send back this one file from the "results" folder:'; Say (Split-Path -Leaf $path)
} catch { Say ''; Say "STOPPED: $(Clean $_.Exception.Message)" ; $code = 1
} finally {
    Stop-Server
    if ($lock) { $lock.Close() }
    if (Test-Path -LiteralPath $work) { Remove-Item -LiteralPath $work -Recurse -Force -ErrorAction SilentlyContinue }
}
exit [int]$code
