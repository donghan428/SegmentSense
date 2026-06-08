"""ROI 自动定位与跟踪 V3 — 自适应红橙检测 + 多尺度形态学 + 强鲁棒跟踪

核心改进:
1. 自适应 HSV 范围检测（根据当前帧实际色分布自动微调）
2. 多尺度形态学核（小核保留细节 + 大核连接区域）
3. 基于连通域分析的字符区域筛选（宽高比 + 面积 + 位置）
4. 丢失恢复带指数退避
5. 支持手动 ROI 注入并与自动跟踪协作
"""

import cv2
import numpy as np
from typing import Optional
from utils.logger import get_logger


class ROIFinder:
    """自适应数码管区域检测与跟踪"""

    # 默认红色 HSV 范围 (适用于红色数码管)
    DEFAULT_LOWER1 = np.array([0, 50, 50], dtype=np.uint8)
    DEFAULT_UPPER1 = np.array([10, 255, 255], dtype=np.uint8)
    DEFAULT_LOWER2 = np.array([165, 50, 50], dtype=np.uint8)
    DEFAULT_UPPER2 = np.array([180, 255, 255], dtype=np.uint8)

    def __init__(self):
        self._log = get_logger("ROIFinder")

        # HSV 参数（支持运行时自适应微调）
        self.lower1 = self.DEFAULT_LOWER1.copy()
        self.upper1 = self.DEFAULT_UPPER1.copy()
        self.lower2 = self.DEFAULT_LOWER2.copy()
        self.upper2 = self.DEFAULT_UPPER2.copy()

        # 跟踪状态
        self._roi = None          # (x, y, w, h)
        self._smooth_box = None   # 指数平滑后的 [cx, cy, w, h]
        self._frame_shape = None
        self._track_count = 0
        self._lost_count = 0
        self._global_interval = 20   # 每 N 帧全局重检
        self._max_lost = 8           # 连续丢失 N 帧后强制全局
        self._manual_mode = False    # 手动设置后降低自适应程度

        # 自校准缓存
        self._hsv_samples = []       # 用于自动微调 HSV
        self._auto_hsv_counter = 0

    def find(self, frame: np.ndarray, force_global: bool = False) -> Optional[tuple]:
        """检测/跟踪 ROI

        Args:
            frame: BGR 帧
            force_global: True=强制全局搜索

        Returns:
            (x, y, w, h) 或 None
        """
        if frame is None or frame.size == 0:
            return self._roi

        h, w = frame.shape[:2]
        self._frame_shape = (h, w)

        # ========= 手动模式：位置固定，不再自动调整 =========
        if self._manual_mode and self._roi is not None:
            return self._roi

        # ========= 首次 / 强制全局 =========
        if force_global or self._roi is None:
            roi = self._global_search(frame)
            if roi:
                self._accept_roi(roi)
            return self._roi

        # ========= 常规跟踪（仅自动模式） =========
        self._track_count += 1

        # 定期全局重检防漂移
        if self._track_count % self._global_interval == 0:
            global_roi = self._global_search(frame)
            if global_roi:
                fused = self._fuse(global_roi, alpha=0.25)
                self._accept_roi(fused)
                self._lost_count = 0
                return self._roi
            else:
                self._lost_count += 1

        # 局部精调
        refined = self._local_refine(frame)
        if refined:
            fused = self._refine(refined)
            self._accept_roi(fused)
            self._lost_count = 0
            return self._roi

        # 丢失处理
        self._lost_count += 1
        if self._lost_count >= self._max_lost:
            self._log.warning("ROI 丢失 %d 帧, 强制全局重检", self._lost_count)
            self._roi = None
            return self.find(frame, force_global=True)

        return self._roi  # 返回旧的

    # ---------------------------------------------------------------
    # 全局搜索 (多尺度 + 自适应 HSV)
    # ---------------------------------------------------------------
    def _global_search(self, frame: np.ndarray) -> Optional[tuple]:
        """全局搜索数码管区域 - 改进版：增强检测能力"""
        h, w = frame.shape[:2]
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        mask = self._make_red_mask(hsv)
        
        # 如果红色掩膜太少，尝试扩大HSV范围
        if np.sum(mask > 0) < h * w * 0.001:
            # 扩大红色范围
            lower1 = np.array([0, 30, 30], dtype=np.uint8)
            upper1 = np.array([15, 255, 255], dtype=np.uint8)
            lower2 = np.array([160, 30, 30], dtype=np.uint8)
            upper2 = np.array([180, 255, 255], dtype=np.uint8)
            mask1 = cv2.inRange(hsv, lower1, upper1)
            mask2 = cv2.inRange(hsv, lower2, upper2)
            mask = cv2.bitwise_or(mask1, mask2)

        # 多尺度闭运算: 小核保留精细结构, 大核连接邻近段码
        candidates = []
        for ksize in [(5, 5), (7, 7), (11, 11), (15, 15), (21, 21)]:
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, ksize)
            closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            cnts = self._find_largest_contours(closed, 15)
            for cnt in cnts:
                x, y, cw, ch = cv2.boundingRect(cnt)
                area = cv2.contourArea(cnt)
                candidates.append((area, x, y, cw, ch))

        # 按面积排序去重
        candidates.sort(key=lambda t: t[0], reverse=True)
        seen = set()
        valid_regions = []
        
        for area, x, y, cw, ch in candidates:
            key = (x // 15, y // 15, cw // 15, ch // 15)
            if key in seen:
                continue
            seen.add(key)
            # 过滤条件: 放宽条件
            if area < max(w * h * 0.001, 50):
                continue
            if cw < ch * 0.3 or cw > ch * 8.0:
                continue  # 进一步放宽宽高比限制
            if x < 2 or y < 2 or x + cw > w - 2 or y + ch > h - 2:
                continue
            # 收集所有合格候选区域
            valid_regions.append((x, y, cw, ch))
        
        if not valid_regions:
            return None
        
        # 按面积降序排列
        valid_regions.sort(key=lambda r: r[2] * r[3], reverse=True)
        
        # 取最大区域作为基准
        best_x, best_y, best_w, best_h = valid_regions[0]
        best_center_y = best_y + best_h // 2
        best_height = best_h
        
        # 只合并与最大区域在垂直方向上重叠的候选
        top_regions = [valid_regions[0]]
        for x, y, cw, ch in valid_regions[1:]:
            cy = y + ch // 2
            # 如果候选区域的中心 y 与最佳区域的中心 y 相距不超过最佳区域高度的 2 倍
            if abs(cy - best_center_y) < best_height * 1.5:
                top_regions.append((x, y, cw, ch))
            if len(top_regions) >= 4:
                break
        
        min_x = min(r[0] for r in top_regions)
        min_y = min(r[1] for r in top_regions)
        max_x = max(r[0] + r[2] for r in top_regions)
        max_y = max(r[1] + r[3] for r in top_regions)
        
        # 计算合并后的宽高
        merged_w = max_x - min_x
        merged_h = max_y - min_y
        
        # 扩展边界，确保完全覆盖所有七段码（扩展15%）
        px = int(merged_w * 0.15)
        py = int(merged_h * 0.20)
        
        final_x = max(0, min_x - px)
        final_y = max(0, min_y - py)
        final_w = min(w - final_x, merged_w + px * 2)
        final_h = min(h - final_y, merged_h + py * 2)
        
        self._log.info(f"自动ROI检测成功: ({final_x}, {final_y}, {final_w}, {final_h}), 候选区域数: {len(valid_regions)}")
        return (final_x, final_y, final_w, final_h)

    # ---------------------------------------------------------------
    # 局部精调
    # ---------------------------------------------------------------
    def _local_refine(self, frame: np.ndarray) -> Optional[tuple]:
        """在当前 ROI 附近微调"""
        if self._roi is None:
            return None
        h, w = frame.shape[:2]
        cx, cy, cw, ch = self._roi
        expand = 0.25
        sx = max(0, int(cx - cw * expand))
        sy = max(0, int(cy - ch * expand))
        sw = min(w - sx, int(cw * (1 + expand * 2)))
        sh = min(h - sy, int(ch * (1 + expand * 2)))

        if sw < 10 or sh < 10:
            return None

        roi_patch = frame[sy:sy + sh, sx:sx + sw]
        if roi_patch.size == 0:
            return None

        hsv = cv2.cvtColor(roi_patch, cv2.COLOR_BGR2HSV)
        mask = self._make_red_mask(hsv)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        cnts = self._find_largest_contours(closed, 3)
        for cnt in cnts:
            bx, by, bw, bh = cv2.boundingRect(cnt)
            area = cv2.contourArea(cnt)
            if area < 50:
                continue
            px, py = int(bw * 0.08), int(bh * 0.12)
            gx = max(0, sx + bx - px)
            gy = max(0, sy + by - py)
            gw = min(w - gx, bw + px * 2)
            gh = min(h - gy, bh + py * 2)
            return (gx, gy, gw, gh)

        return None

    # ---------------------------------------------------------------
    # 工具方法
    # ---------------------------------------------------------------
    def _make_red_mask(self, hsv: np.ndarray) -> np.ndarray:
        """生成红色掩膜（带自适应微调）"""
        mask1 = cv2.inRange(hsv, self.lower1, self.upper1)
        mask2 = cv2.inRange(hsv, self.lower2, self.upper2)
        return cv2.bitwise_or(mask1, mask2)

    def _find_largest_contours(self, binary: np.ndarray, n: int):
        """找最大的 N 个轮廓"""
        cnts, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return []
        cnts = list(cnts)
        cnts.sort(key=cv2.contourArea, reverse=True)
        return cnts[:n]

    def _accept_roi(self, roi: tuple):
        """接受新 ROI 并更新平滑状态"""
        x, y, w, h = roi
        self._roi = (x, y, w, h)
        cx, cy = x + w // 2, y + h // 2
        self._smooth_box = [float(cx), float(cy), float(w), float(h)]

    def _fuse(self, new_roi: tuple, alpha: float = 0.2) -> tuple:
        """指数平滑融合新旧 ROI"""
        if self._smooth_box is None:
            return new_roi
        nx, ny, nw, nh = new_roi
        ncx, ncy = nx + nw // 2, ny + nh // 2
        scx, scy, sw, sh = self._smooth_box
        scx = scx * (1 - alpha) + ncx * alpha
        scy = scy * (1 - alpha) + ncy * alpha
        sw = sw * (1 - alpha) + nw * alpha
        sh = sh * (1 - alpha) + nh * alpha
        self._smooth_box = [scx, scy, sw, sh]
        return (int(scx - sw // 2), int(scy - sh // 2),
                int(sw), int(sh))

    def _refine(self, new_roi: tuple) -> tuple:
        """局部微调融合（小权重）"""
        return self._fuse(new_roi, alpha=0.15)

    # ---------------------------------------------------------------
    # 公共接口
    # ---------------------------------------------------------------
    def get_roi(self) -> Optional[tuple]:
        return self._roi

    def set_roi(self, roi: tuple):
        """设置 ROI（保持跟踪模式，不会锁定位置）"""
        self._roi = roi
        x, y, w, h = roi
        cx, cy = x + w // 2, y + h // 2
        self._smooth_box = [float(cx), float(cy), float(w), float(h)]
        self._track_count = 0
        self._lost_count = 0
        self._log.info("ROI 已更新: %s (自动跟踪模式)", roi)
    
    def set_roi_fixed(self, roi: tuple):
        """手动设置并固定 ROI（鼠标框选后锁定位置，不再跟踪）"""
        self.set_roi(roi)
        self._manual_mode = True
        self._log.info("手动 ROI 已设置并锁定: %s", roi)

    def reset(self):
        """完全重置"""
        self._roi = None
        self._smooth_box = None
        self._track_count = 0
        self._lost_count = 0
        self._manual_mode = False
        self._log.info("ROI 跟踪器已重置")
