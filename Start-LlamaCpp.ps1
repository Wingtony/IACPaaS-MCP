param(
    [Parameter(Mandatory)][string]$Executable,
    [Parameter(Mandatory)][string]$ModelFile,
    [string]$ModelId = 'qwen4:35b-a3b',
    [ValidateRange(1,65535)][int]$Port = 11438
)
$ErrorActionPreference = 'Stop'
$server = (Get-Item -LiteralPath $Executable).FullName
$weights = (Get-Item -LiteralPath $ModelFile).FullName
& $server -m $weights --alias $ModelId --host 127.0.0.1 --port $Port -c 32768 -np 1 -ngl auto `
    -fa on -ctk q8_0 -ctv q8_0 --jinja --reasoning off --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU
exit $LASTEXITCODE
