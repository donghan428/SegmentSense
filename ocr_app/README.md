# OCR 数字识别应用

独立于主项目的轻量级数字识别工具。

## 使用方法

```bash
cd SegmentSense
.venv\Scripts\python.exe ocr_app\main.py
```

## 界面

- **左侧**：摄像头实时画面
- **右侧**：当前数值 + 捕获峰值 + 控制按钮

## OCR 引擎

应用自动选择最佳引擎（按优先级）：

| 引擎 | 适用场景 | 速度 | 需要安装 |
|------|---------|------|---------|
| **7段码解码器** | 红色/橙色 7段数码管 | <10ms ✅ | 无需（已内置） |
| **Tesseract** | 通用数字（LCD、标签、印刷） | ~50ms ⚡ | 需安装 |

## 安装 Tesseract（可选，推荐）

安装后可识别非 7 段码的数字（如 LCD 屏、标签等）：

1. **下载安装包**（约 30MB）：
   [tesseract-ocr-w64-setup-5.5.0.20241111.exe](https://github.com/tesseract-ocr/tesseract/releases/download/5.5.0/tesseract-ocr-w64-setup-5.5.0.20241111.exe)

2. **安装**：运行安装程序，默认路径 `C:\Program Files\Tesseract-OCR\`

3. **验证**：
   ```powershell
   tesseract --version
   ```

> 应用启动时会自动检测 tesseract，无需额外配置。

## 双引擎优势

- **7段码解码器**：针对红色数码管优化，比通用 OCR 快 10-50 倍
- **Tesseract**：通用 OCR，支持各种数字显示格式
- 两个引擎同时运行，取置信度最高的结果
