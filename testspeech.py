import subprocess

subprocess.run([
    r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe",
    "-Command",
    "Add-Type -AssemblyName System.Speech; $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; $s.Speak('Hello Anusha')"
])