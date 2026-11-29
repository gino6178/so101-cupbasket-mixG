# Join the release parts into deploy_mixG.tar, check md5, unpack to .\5999
# Usage: powershell -ExecutionPolicy Bypass -File join.ps1   (in the folder holding the parts and deploy_mixG.md5)
$ErrorActionPreference = "Stop"
$out = [System.IO.File]::Create((Join-Path $PWD "deploy_mixG.tar"))
foreach ($p in (Get-ChildItem "deploy_mixG.tar.part0?" | Sort-Object Name)) {
    $in = [System.IO.File]::OpenRead($p.FullName); $in.CopyTo($out); $in.Close()
}
$out.Close()
$want = ((Get-Content deploy_mixG.md5 -TotalCount 1) -split ' ')[0]
$got = (Get-FileHash deploy_mixG.tar -Algorithm MD5).Hash.ToLower()
if ($want -ne $got) { throw "MD5 mismatch: $got (expected $want)" }
"md5 OK $got"
tar -xf deploy_mixG.tar
"unpacked: $PWD\5999"
