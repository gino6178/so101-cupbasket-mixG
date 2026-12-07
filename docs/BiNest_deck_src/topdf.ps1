param([string]$src, [string]$dst)
$ppt = New-Object -ComObject PowerPoint.Application
try {
  $p = $ppt.Presentations.Open($src, -1, 0, 0)
  $p.SaveAs($dst, 32)
  $p.Close()
  Write-Output "PDF_OK"
} finally { $ppt.Quit() }
