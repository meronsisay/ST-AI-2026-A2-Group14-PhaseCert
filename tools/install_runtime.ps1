param([string]$Build)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$watch = [Diagnostics.Stopwatch]::StartNew()
$headers = @{ 'User-Agent' = 'PhaseCert-M1' }
$base = 'https://api.github.com/repos/ggml-org/llama.cpp/releases'
$assetPattern = '^llama-.+-bin-win-cpu-x64\.zip$'
$release = $null
$asset = $null
if ($Build) {
    $release = Invoke-RestMethod "$base/tags/$Build" -Headers $headers
    $asset = $release.assets | Where-Object name -Match $assetPattern | Select-Object -First 1
} else {
    foreach ($page in 1..3) {
        $releases = Invoke-RestMethod "${base}?per_page=30&page=$page" -Headers $headers
        foreach ($entry in $releases) {
            $asset = $entry.assets | Where-Object name -Match $assetPattern | Select-Object -First 1
            if ($asset) {
                $release = $entry
                break
            }
        }
        if ($asset) { break }
    }
}
if (!$asset) { throw 'Official Windows CPU x64 release asset not found' }

$root = Split-Path -Parent $PSScriptRoot
$relative = "tools/llama.cpp/$($release.tag_name)"
$folder = Join-Path $root $relative
New-Item -ItemType Directory -Path $folder -Force | Out-Null
$zip = Join-Path $folder $asset.name
if (!(Test-Path -LiteralPath $zip) -or "sha256:$((Get-FileHash $zip).Hash.ToLowerInvariant())" -ne $asset.digest) {
    curl.exe --fail --location --retry 2 --silent --show-error --output $zip $asset.browser_download_url
    if ($LASTEXITCODE) { throw 'Runtime ZIP download failed' }
}
$sha = (Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash.ToLowerInvariant()
if ($asset.digest -and "sha256:$sha" -ne $asset.digest) { throw 'Runtime ZIP SHA256 mismatch' }
Expand-Archive -LiteralPath $zip -DestinationPath $folder -Force
$metadata = [ordered]@{
    build = $release.tag_name
    commit = $release.target_commitish
    published_at = $release.published_at
    asset_url = $asset.browser_download_url
    sha256 = $sha
    archive = "$relative/$($asset.name)"
    path = $relative
    wall_seconds = $watch.Elapsed.TotalSeconds
}
$metadata | ConvertTo-Json | Set-Content -Encoding ASCII (Join-Path $folder 'release.json')
Write-Output (Join-Path $folder 'release.json')
