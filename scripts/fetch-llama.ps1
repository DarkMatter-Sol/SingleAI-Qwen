# Clone the llama.cpp commit shared with the Gemma program.
# v1.1.0, build b12774, 2026-11-26.
$ErrorActionPreference = "Stop"
$commit = "171527522610996f5f0acf12334e185156ca8f44"
$dest = Join-Path $PSScriptRoot "..\third_party\llama.cpp"
$note = Join-Path $PSScriptRoot "..\third_party\LLAMA_COMMIT.txt"

if (Test-Path (Join-Path $dest "CMakeLists.txt")) {
    $have = ""
    if (Test-Path (Join-Path $dest ".git")) {
        $have = & git -C $dest rev-parse HEAD 2>$null
        if ($have) {
            $have = "$have".Trim()
        }
    }
    if ($have -eq $commit) {
        Write-Host "already present: $have"
        exit 0
    }
    if ($have) {
        Write-Host "wrong commit $have, replacing it"
    } else {
        Write-Host "no git checkout, replacing it"
    }
    Remove-Item -Recurse -Force $dest
}

New-Item -ItemType Directory -Force -Path (Split-Path $dest) | Out-Null
git clone --filter=blob:none --no-checkout https://github.com/ggml-org/llama.cpp.git $dest
git -C $dest fetch --depth 1 origin $commit
git -C $dest checkout --detach FETCH_HEAD
git -C $dest rev-parse HEAD | Set-Content $note
Write-Host "pinned $(Get-Content $note)"
