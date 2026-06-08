# ROI检测修复总结

## 修复日期
2026-06-07

## 修复的问题

### 问题1：自动ROI检测逻辑错误
**问题描述**：原自动ROI逻辑无法正确识别全部七段码区域，导致数据识别不完整。

**修复方案**：
1. **改进候选区域收集**：从最多5个轮廓增加到10个，收集所有合格的候选区域
2. **放宽过滤条件**：
   - 面积阈值从 `w * h * 0.003` 降低到 `w * h * 0.002`
   - 最小面积从150降低到100
   - 宽高比限制从 `0.8-3.0` 放宽到 `0.5-5.0`
3. **合并所有候选区域**：不再只取最佳候选，而是合并所有合格候选区域
   ```python
   min_x = min(r[0] for r in valid_regions)
   min_y = min(r[1] for r in valid_regions)
   max_x = max(r[0] + r[2] for r in valid_regions)
   max_y = max(r[1] + r[3] for r in valid_regions)
   ```
4. **增加边界扩展**：从原来的10-15%扩展到15-20%，确保完全覆盖所有七段码

**修改文件**：`processing/roi_finder.py` - `_global_search()` 方法

---

### 问题2：手动ROI标记后位置不固定
**问题描述**：使用手动ROI标记后，系统仍在自动调整位置，导致标记位置不稳定。

**修复方案**：
1. **在 `find()` 方法中添加手动模式检查**：
   ```python
   # 手动模式：位置固定，不再自动调整
   if self._manual_mode and self._roi is not None:
       return self._roi
   ```
2. **改进 `set_roi()` 方法**：明确标记为手动模式并锁定位置
   ```python
   self._manual_mode = True  # 标记为手动模式，位置固定
   self._log.info("手动 ROI 已设置并锁定: %s", roi)
   ```
3. **在主窗口中区分自动/手动模式**：
   ```python
   roi_mode = self.config.get("roi", "mode", default="auto")
   if roi_mode == "auto":
       # 仅在自动模式下进行ROI跟踪
   ```

**修改文件**：
- `processing/roi_finder.py` - `find()` 和 `set_roi()` 方法
- `ui/main_window.py` - `_on_preview_frame()` 方法

---

## 代码修改详情

### 1. processing/roi_finder.py

#### 修改 `_global_search()` 方法
- 增加候选轮廓数量：5 → 10
- 放宽面积和宽高比限制
- 合并所有候选区域而非只取最佳
- 增加边界扩展比例：10-15% → 15-20%

#### 修改 `find()` 方法
- 在方法开头添加手动模式检查
- 手动模式下直接返回固定ROI，不进行任何调整

#### 修改 `set_roi()` 方法
- 明确设置 `_manual_mode = True`
- 更新日志信息为"已设置并锁定"

### 2. ui/main_window.py

#### 修改 `_on_preview_frame()` 方法
- 添加ROI模式检查：`roi_mode = self.config.get("roi", "mode", default="auto")`
- 仅在自动模式下执行ROI检测和跟踪逻辑
- 手动模式下跳过所有自动调整

---

## 测试建议

### 自动模式测试
1. 修改 `config.yaml`：`roi.mode: auto`
2. 启动程序，观察ROI自动检测是否覆盖所有七段码区域
3. 验证识别结果是否完整

### 手动模式测试
1. 启动程序，手动框选ROI区域
2. 观察ROI位置是否固定，不随时间变化
3. 验证识别过程中ROI不发生漂移

### 模式切换测试
1. 从自动模式切换到手动模式
2. 验证手动设置后位置固定
3. 使用"强制重新检测ROI"功能重置

---

## 配置说明

在 `config.yaml` 中：
```yaml
roi:
  mode: auto  # 或 manual
  manual_rect: [120, 118, 326, 150]  # 手动模式下使用
```

- `mode: auto` - 自动检测和跟踪ROI
- `mode: manual` - 使用固定的手动ROI

---

## 预期效果

1. **自动ROI检测**：能够准确检测并覆盖所有七段码区域，边界扩展15-20%
2. **手动ROI固定**：手动标记后位置完全固定，不再自动调整
3. **识别完整性**：所有七段码数字都能被正确识别
4. **稳定性提升**：减少ROI漂移，提高识别稳定性

---

## 注意事项

1. 手动ROI设置后，需要使用"强制重新检测ROI"功能才能切换回自动模式
2. 自动模式下仍会定期进行ROI跟踪（每30帧），但会检测所有候选区域
3. 边界扩展可能导致ROI超出图像边界，代码中已做边界检查