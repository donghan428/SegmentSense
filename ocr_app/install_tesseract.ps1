# 下载 Tesseract-OCR 便携版
param(
    [string]$DownloadUrl = "https://digi.bib.uni-mannheim.de/tesseract/tesseract-ocr-w64-setup-5.5.0.20241111.exe",
    [string]$OutputDir = "$PSScriptRoot"
)

$TesseractDir = "$OutputDir\tesseract"
$InstallerPath = "$TesseractDir\setup.exe"

Write-Host "正在下载 Tesseract-OCR 5.5.0 安装程序..." -ForegroundColor Cyan

# 创建目录
New-Item -ItemType Directory -Force -Path $TesseractDir | Out-Null

# 下载
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
try {
    Invoke-WebRequest -Uri $DownloadUrl -OutFile $InstallerPath -UseBasicParsing
    Write-Host "下载完成!" -ForegroundColor Green
} catch {
    Write-Host "下载失败: $_" -ForegroundColor Red
    Write-Host "请手动下载: $DownloadUrl" -ForegroundColor Yellow
    exit 1
}

# 静默安装
Write-Host "正在静默安装 Tesseract-OCR..." -ForegroundColor Cyan
try {
    Start-Process -FilePath $InstallerPath -ArgumentList "/S" -Wait -NoNewWindow
    Write-Host "安装完成!" -ForegroundColor Green
} catch {
    Write-Host "安装失败: $_" -ForegroundColor Red
    Write-Host "请手动运行安装程序: $InstallerPath" -ForegroundColor Yellow
    exit 1
}

# 验证安装
$tesseractCmd = "C:\Program Files\Tesseract-OCR\tesseract.exe"
if (Test-Path $tesseractCmd) {
    $ver = & $tesseractCmd --version 2>&1 | Select-Object -First 1
    Write-Host "Tesseract 安装验证: $ver" -ForegroundColor Green
} else {
    Write-Host "警告: 未找到 tesseract.exe，请将安装目录添加到 PATH" -ForegroundColor Yellow
}

Write-Host ""
Write-Host "安装完成！现在可以运行 OCR 应用了。" -ForegroundColor Cyan
Write-Host "命令: .venv\Scripts\python.exe ocr_app\main.py"
