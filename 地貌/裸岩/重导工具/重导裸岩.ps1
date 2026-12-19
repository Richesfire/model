# 《锋镝》世界地貌。作者 沙漠蝗虫牛闪闪
# 默认只生成导出样品。加 -Install 时才替换游戏里的八个网格。
[CmdletBinding()]
param(
    [string]$Game = (Join-Path (Split-Path -Parent (Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $PSScriptRoot)))) 'FengDi\game'),
    [string]$Blender = 'C:\Program Files (x86)\Steam\steamapps\common\Blender\blender.exe',
    [string]$Godot = 'C:\Program Files (x86)\Steam\steamapps\common\Godot Engine\godot.windows.opt.tools.64.exe',
    [string]$Output = '',
    [switch]$Install
)
$ErrorActionPreference = 'Stop'
$master = Split-Path -Parent $PSScriptRoot
$source = Join-Path $master '锋镝_裸岩与岸砾.blend'
if (-not $Output) { $Output = Join-Path $master '导出预览' }
$Output = [IO.Path]::GetFullPath($Output)
$Game = [IO.Path]::GetFullPath($Game)
$exporter = Join-Path $PSScriptRoot 'export_outcrops.py'
$baker = Join-Path $PSScriptRoot 'bake_outcrops.gd'
foreach ($file in @($source,$Blender,$Godot,$exporter,$baker,(Join-Path $Game 'project.godot'))) {
    if (-not (Test-Path -LiteralPath $file -PathType Leaf)) { throw "找不到 $file" }
}
$target = Join-Path $Game 'assets\rocks'
$meshes = Join-Path $Output 'meshes'
if ([IO.Path]::GetFullPath($meshes) -eq [IO.Path]::GetFullPath($target)) { throw '请将预览目录与游戏资产目录分开。' }
[IO.Directory]::CreateDirectory($meshes) | Out-Null
$json = Join-Path $Output 'outcrops.json'
& $Blender -b --factory-startup --disable-autoexec --python-exit-code 1 -P $exporter -- $source $json | Out-Host
if ($LASTEXITCODE -ne 0) { throw 'Blender 导出失败，请查看上方提示。' }
& $Godot --headless --path $Game --script $baker -- $json $meshes | Out-Host
if ($LASTEXITCODE -ne 0) { throw '网格转换失败，未安装。' }
$labels = @('granite_crown','granite_split','fault_fin','fault_wedge','shale_shelf','shale_dip','talus_chips','bank_pebbles')
foreach ($label in $labels) {
    if (-not (Test-Path -LiteralPath (Join-Path $meshes "$label.res") -PathType Leaf)) { throw "缺少 $label.res" }
}
if (-not $Install) {
    Write-Output "八组网格已导出到 $meshes，游戏文件未更改。"
    return
}
$backup = Join-Path $Output ('安装前备份_' + (Get-Date -Format 'yyyyMMdd_HHmmss_fff'))
[IO.Directory]::CreateDirectory($backup) | Out-Null
[IO.Directory]::CreateDirectory($target) | Out-Null
foreach ($label in $labels) {
    $existing = Join-Path $target "$label.res"
    if (Test-Path -LiteralPath $existing) { Copy-Item -LiteralPath $existing -Destination $backup }
}
foreach ($label in $labels) {
    $inputFile = Join-Path $meshes "$label.res"
    $outputFile = Join-Path $target "$label.res"
    Copy-Item -LiteralPath $inputFile -Destination $outputFile
    if ((Get-FileHash -LiteralPath $inputFile).Hash -ne (Get-FileHash -LiteralPath $outputFile).Hash) {
        throw "校验失败，请从 $backup 恢复 $label.res"
    }
}
Copy-Item -LiteralPath $json -Destination (Join-Path $master 'outcrops.json')
Write-Output "已安装八组网格。原网格备份在 $backup"
& $Godot --headless --path $Game --script res://tests/outcrop_test.gd -- --fresh | Out-Host
if ($LASTEXITCODE -ne 0) { throw "自动检查未通过，原网格在 $backup" }
