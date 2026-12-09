[CmdletBinding(DefaultParameterSetName = 'AgentV2')]
param(
    [Parameter(ParameterSetName = 'Staged')][switch]$Staged,
    [Parameter(ParameterSetName = 'Baseline')][switch]$Baseline,
    [Parameter(ParameterSetName = 'AgentV1')][switch]$AgentV1
)

$ErrorActionPreference = 'Stop'

$condaPath = $env:CONDA_EXE
if (-not $condaPath) {
    $profileDir = [Environment]::GetFolderPath('UserProfile')
    $condaPath = Join-Path $profileDir 'miniconda3/Scripts/conda.exe'
}
if (-not (Test-Path -LiteralPath $condaPath)) {
    throw '找不到 Miniconda。请先启用 Conda，再运行此脚本。'
}

$model = 'qwen3.5:9b-q4_K_M'
$env:OLLAMA_BASE_URL = 'http://127.0.0.1:11434'
$env:OLLAMA_MODEL = $model
$env:OLLAMA_STAGED = if ($Staged) { '1' } else { '0' }
$env:OLLAMA_AGENT_V1 = if ($AgentV1) { '1' } else { '0' }
$env:OLLAMA_AGENT_V2 = if ($Staged -or $Baseline -or $AgentV1) { '0' } else { '1' }
$env:OLLAMA_NUM_CTX = '4096'
$env:OLLAMA_REQUEST_TIMEOUT = '120'
$env:GRADIO_ANALYTICS_ENABLED = 'False'

$tagsUrl = "$env:OLLAMA_BASE_URL/api/tags"
try {
    $tags = Invoke-RestMethod -Uri $tagsUrl -TimeoutSec 3
} catch {
    $localAppData = [Environment]::GetFolderPath('LocalApplicationData')
    $ollamaPath = Join-Path $localAppData 'Programs/Ollama/ollama.exe'
    if (-not (Test-Path -LiteralPath $ollamaPath)) {
        throw '找不到本机 Ollama，请先安装 Windows 版。'
    }
    $env:OLLAMA_HOST = '127.0.0.1:11434'
    $env:OLLAMA_NUM_PARALLEL = '1'
    $env:OLLAMA_NO_CLOUD = '1'
    $server = Start-Process -FilePath $ollamaPath -ArgumentList 'serve' -WindowStyle Hidden -PassThru
    for ($attempt = 0; $attempt -lt 15; $attempt++) {
        try {
            $tags = Invoke-RestMethod -Uri $tagsUrl -TimeoutSec 2
            break
        } catch {
            if ($server.HasExited) { break }
            Start-Sleep -Milliseconds 500
        }
    }
}
if (-not $tags -or $tags.models.name -notcontains $model) {
    throw "请确认 Ollama 服务已启动并安装本地模型 $model。"
}

Push-Location -LiteralPath $PSScriptRoot
try {
    & $condaPath run --name share-with-care-4060 --no-capture-output python -m app.web_ui
    if ($LASTEXITCODE -ne 0) { throw "应用退出，代码 $LASTEXITCODE。" }
} finally {
    Pop-Location
}
