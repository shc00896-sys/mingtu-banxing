param([Parameter(Mandatory=$true)][string]$RequestPath)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$request = [IO.File]::ReadAllText($RequestPath, [Text.Encoding]::UTF8) | ConvertFrom-Json
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
try {
    $voices = @($synth.GetInstalledVoices() | Where-Object { $_.Enabled -and $_.VoiceInfo.Culture.Name -eq 'zh-CN' })
    if ($voices.Count -eq 0) { throw 'No enabled zh-CN Windows voice is installed.' }
    $name = $voices[0].VoiceInfo.Name
    if ($request.voice) {
        if ($voices.VoiceInfo.Name -notcontains $request.voice) { throw 'Requested voice is not an enabled zh-CN voice.' }
        $name = [string]$request.voice
    }
    $synth.SelectVoice($name)
    $synth.Rate = [int]$request.rate
    $format = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000,
        [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen,
        [System.Speech.AudioFormat.AudioChannel]::Mono)
    $results = @()
    foreach ($item in $request.items) {
        $watch = [Diagnostics.Stopwatch]::StartNew()
        $synth.SetOutputToWaveFile([string]$item.path, $format)
        $synth.Speak([string]$item.text)
        $synth.SetOutputToNull()
        $watch.Stop()
        $results += @{ voice=$name; rate_parameter=[int]$request.rate; synthesis_ms=$watch.Elapsed.TotalMilliseconds }
    }
    [Console]::WriteLine((ConvertTo-Json -InputObject @($results) -Compress))
} finally { $synth.Dispose() }
