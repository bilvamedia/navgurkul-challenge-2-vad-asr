param([string]$Manifest = "manifest.tsv")
# Batch: each line is  voice<TAB>textFile<TAB>outWav  (tabs). Synthesises with a
# OneCore voice through SAPI desktop SpVoice via C# dynamic dispatch.
$ErrorActionPreference = "Stop"
$code = @"
using System;
using System.IO;
public static class SapiOneCoreBatch {
  public static string Speak(string voiceMatch, string text, string outPath) {
    dynamic cat = Activator.CreateInstance(Type.GetTypeFromProgID("SAPI.SpObjectTokenCategory"));
    cat.SetId("HKEY_LOCAL_MACHINE\\SOFTWARE\\Microsoft\\Speech_OneCore\\Voices", false);
    dynamic tokens = cat.EnumerateTokens();
    dynamic picked = null;
    int count = (int)tokens.Count;
    for (int i = 0; i < count; i++) {
      dynamic t = tokens.Item(i);
      string d = (string)t.GetDescription();
      if (d.IndexOf(voiceMatch, StringComparison.OrdinalIgnoreCase) >= 0) { picked = t; break; }
    }
    if (picked == null) return "VOICE_NOT_FOUND";
    dynamic voice = Activator.CreateInstance(Type.GetTypeFromProgID("SAPI.SpVoice"));
    voice.Voice = picked;
    dynamic stream = Activator.CreateInstance(Type.GetTypeFromProgID("SAPI.SpFileStream"));
    string dir = Path.GetDirectoryName(outPath);
    if (!string.IsNullOrEmpty(dir) && !Directory.Exists(dir)) Directory.CreateDirectory(dir);
    stream.Open(outPath, 3, false);
    voice.AudioOutputStream = stream;
    voice.Speak(text);
    stream.Close();
    return "OK";
  }
}
"@
Add-Type -TypeDefinition $code -ReferencedAssemblies Microsoft.CSharp, System.Core
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$mf = if ([IO.Path]::IsPathRooted($Manifest)) { $Manifest } else { Join-Path $scriptDir $Manifest }
$lines = Get-Content -LiteralPath $mf -Encoding UTF8
$n = 0
foreach ($line in $lines) {
  if (-not $line.Trim()) { continue }
  $parts = $line.Split("`t")
  $voice = $parts[0]; $tf = $parts[1]; $out = $parts[2]
  $text = [IO.File]::ReadAllText($tf, [Text.Encoding]::UTF8)
  $r = [SapiOneCoreBatch]::Speak($voice, $text, $out)
  $n++
  Write-Output ("$n " + $r + " " + (Split-Path -Leaf $out))
}
