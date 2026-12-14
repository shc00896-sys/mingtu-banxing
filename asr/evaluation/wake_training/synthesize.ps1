$ErrorActionPreference='Stop'
$folder=Join-Path $PSScriptRoot 'clips'
[IO.Directory]::CreateDirectory($folder) | Out-Null
$items=Get-Content -Raw -Encoding utf8 (Join-Path $PSScriptRoot 'sources.json') | ConvertFrom-Json
$cat=New-Object -ComObject SAPI.SpObjectTokenCategory
$cat.SetId('HKEY_LOCAL_MACHINE\SOFTWARE\Microsoft\Speech_OneCore\Voices',$false)
$tokens=@($cat.EnumerateTokens())
$engine=New-Object -ComObject SAPI.SpVoice
foreach($item in $items){
  $tok=@($tokens | Where-Object {$_.Id.EndsWith(('zhCN_'+$item.voice+'M'))})
  if ($tok.Count -ne 1){throw "Missing voice $($item.voice)"}
  $engine.Voice=$tok[0]
  $engine.Rate=$item.rate
  $stream=New-Object -ComObject SAPI.SpFileStream
  $stream.Format.Type=18
  try {
    $stream.Open((Join-Path $folder ($item.id+'.wav')),3,$false)
    $engine.AudioOutputStream=$stream
    [void]$engine.Speak($item.text,0)
  } finally { $stream.Close() }
}
"Generated $($items.Count) clips"
