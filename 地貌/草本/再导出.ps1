param(
 [string]$Blender='C:\Program Files (x86)\Steam\steamapps\common\Blender\blender.exe',
 [string]$Godot='C:\Program Files (x86)\Steam\steamapps\common\Godot Engine\godot.windows.opt.tools.64.exe',
 [string]$Game=(Join-Path (Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $PSScriptRoot))) 'FengDi\game')
)
$ErrorActionPreference='Stop'
$master=Join-Path $PSScriptRoot '锋镝_草本原型.blend'
$exporter=Join-Path $PSScriptRoot 'export_herbs.py'
$packer=Join-Path $PSScriptRoot 'bake_grass.gd'
foreach($file in @($Blender,$Godot,$master,$exporter,$packer,(Join-Path $Game 'project.godot'))){
 if(!(Test-Path -LiteralPath $file -PathType Leaf)){throw "找不到文件 $file"}
}
$folder=Join-Path $PSScriptRoot ('导出\'+(Get-Date -Format 'yyyyMMdd_HHmmss_fff'))
New-Item -ItemType Directory -Path $folder -Force | Out-Null
$data=Join-Path $folder 'meadow.json'
$result=Join-Path $folder 'meadow.res'
& $Blender -b -t 6 --factory-startup --disable-autoexec --python-exit-code 1 $master --python $exporter -- $data
if($LASTEXITCODE -ne 0 -or !(Test-Path -LiteralPath $data)){throw 'Blender 读取草本失败。请核对物种编号和材质。'}
$options=@('--headless','--path',$Game,'--log-file',(Join-Path $folder '导出.log'),'--script',$packer,'--',$data,$result)
& $Godot @options 2>&1 | Out-Host
if($LASTEXITCODE -ne 0 -or !(Test-Path -LiteralPath $result)){throw 'Godot 打包失败，请查看导出日志。'}
Write-Output "已生成 $result"
Write-Output '检查无误后，可用 meadow.res 替换游戏工程 game/assets/trees 下的同名文件。'
