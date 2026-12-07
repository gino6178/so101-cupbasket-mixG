# Join the release parts into deploy_<name>.tar, check md5, unpack to .\5999
# Usage: powershell -ExecutionPolicy Bypass -File join.ps1 [mixS|mixH|mixG]
#        (in the folder holding the parts and deploy_<name>.md5; with no argument it uses the deploy_*.md5 found here)
param([string]$Name = "")
$ErrorActionPreference = "Stop"
if (-not $Name) { $Name = ((Get-ChildItem "deploy_*.md5" | Sort-Object Name | Select-Object -First 1).BaseName) -replace '^deploy_', '' }
$tar = "deploy_$Name.tar"
$out = [System.IO.File]::Create((Join-Path $PWD $tar))
foreach ($p in (Get-ChildItem "$tar.part0?" | Sort-Object Name)) {
    $in = [System.IO.File]::OpenRead($p.FullName); $in.CopyTo($out); $in.Close()
}
$out.Close()
$want = ((Get-Content "deploy_$Name.md5" -TotalCount 1) -split ' ')[0]
$got = (Get-FileHash $tar -Algorithm MD5).Hash.ToLower()
if ($want -ne $got) { throw "MD5 mismatch: $got (expected $want)" }
"md5 OK $got"
tar -xf $tar
"unpacked: $PWD\5999"
