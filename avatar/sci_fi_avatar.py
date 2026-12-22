"""科幻头像生成器：OpenCV 算术、ROI、GrabCut、位运算和四种融合。

无参数运行：选择本人照片，再框选人物并修正掩模。
命令行示例：python sci_fi_avatar.py -i my_photo.jpg --interactive
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np


def read_image(path, flags=cv2.IMREAD_COLOR):
    """imdecode/fromfile 兼容 Windows 中文路径。"""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, flags)
    if img is None:
        raise ValueError(f"无法读取图片：{path}")
    return img


def save_image(path, img):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix, img)
    if not ok:
        raise ValueError(f"图片编码失败：{path}")
    encoded.tofile(str(path))


def binary_mask(labels):
    return np.where((labels == cv2.GC_FGD) | (labels == cv2.GC_PR_FGD),
                    255, 0).astype(np.uint8)


def validate_mask(mask):
    area = np.count_nonzero(mask)
    if area < 20:
        raise ValueError("人物掩模为空或太小。请重新框选，或用前景画笔标记人物。")
    if area == mask.size:
        raise ValueError("掩模必须同时包含人物和背景，不能整张都是白色。")


def validate_rect(rect, shape):
    x, y, w, h = map(int, rect)
    height, width = shape[:2]
    if x < 0 or y < 0 or w < 3 or h < 3 or x + w > width or y + h > height:
        raise ValueError("矩形应为图片范围内的 x,y,width,height，宽高至少 3。")
    if x == 0 and y == 0 and w == width and h == height:
        raise ValueError("请在人物框外留出背景，不能框选整张图片。")
    return x, y, w, h


def grabcut(img, rect, interactive=False):
    """矩形初始化；交互画笔提供确定前景/背景标记后再次迭代。"""
    labels = np.zeros(img.shape[:2], np.uint8)
    bg_model = np.zeros((1, 65), np.float64)
    fg_model = np.zeros((1, 65), np.float64)
    cv2.grabCut(img, labels, rect, bg_model, fg_model, 5, cv2.GC_INIT_WITH_RECT)
    if not interactive:
        mask = binary_mask(labels)
        validate_mask(mask)
        return mask

    name = "Refine: F foreground | B background | G update | Enter finish | Esc cancel"
    state = {"label": cv2.GC_FGD, "down": False, "radius": 7}
    strokes = np.zeros_like(img)

    def paint(event, x, y, flags, userdata):
        if event == cv2.EVENT_LBUTTONDOWN:
            state["down"] = True
        if event == cv2.EVENT_LBUTTONUP:
            state["down"] = False
        if state["down"] and event in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_MOUSEMOVE):
            cv2.circle(labels, (x, y), state["radius"], state["label"], -1)
            color = (30, 240, 30) if state["label"] == cv2.GC_FGD else (30, 30, 240)
            cv2.circle(strokes, (x, y), state["radius"], color, -1)

    cv2.namedWindow(name, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(name, paint)
    print("画笔：F 前景（绿），B 背景（红），[ / ] 调整粗细，G 更新，Enter 完成，Esc 取消。")
    try:
        while True:
            mask = binary_mask(labels)
            preview = img.copy()
            preview[mask == 0] = (preview[mask == 0].astype(np.float32) * 0.22).astype(np.uint8)
            painted = np.any(strokes != 0, axis=2)
            preview[painted] = strokes[painted]
            cv2.imshow(name, preview)
            key = cv2.waitKey(30) & 0xFF
            if key in (13, 10):
                # 最后一次画笔也会参与迭代，不必先按 G。
                cv2.grabCut(img, labels, None, bg_model, fg_model, 3, cv2.GC_INIT_WITH_MASK)
                mask = binary_mask(labels)
                validate_mask(mask)
                return mask
            if key == 27 or cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) < 1:
                raise InterruptedError("用户取消生成。")
            if key in (ord("f"), ord("F")):
                state["label"] = cv2.GC_FGD
            elif key in (ord("b"), ord("B")):
                state["label"] = cv2.GC_BGD
            elif key == ord("["):
                state["radius"] = max(1, state["radius"] - 2)
            elif key == ord("]"):
                state["radius"] = min(45, state["radius"] + 2)
            elif key in (ord("g"), ord("G")):
                cv2.grabCut(img, labels, None, bg_model, fg_model, 3, cv2.GC_INIT_WITH_MASK)
                strokes.fill(0)
    finally:
        cv2.destroyWindow(name)


def select_rect(img):
    name = "Select PERSON including hair and shoulders; Enter confirm, C cancel"
    print("用鼠标框住完整人物，框外保留背景；按 Enter 确认。")
    try:
        rect = cv2.selectROI(name, img, showCrosshair=True, fromCenter=False)
    finally:
        cv2.destroyWindow(name)
    if rect[2] == 0 or rect[3] == 0:
        raise InterruptedError("用户取消框选。")
    return validate_rect(rect, img.shape)


def prepare_portrait(img, mask, size):
    """按掩模包围盒提取 ROI，以等比缩放放入正方形头像。"""
    validate_mask(mask)
    x, y, w, h = cv2.boundingRect(mask)
    padding = max(2, round(max(w, h) * 0.04))
    x0, y0 = max(0, x - padding), max(0, y - padding)
    x1, y1 = min(img.shape[1], x + w + padding), min(img.shape[0], y + h + padding)
    roi = img[y0:y1, x0:x1].copy()  # NumPy 切片完成 ROI 提取
    roi_mask = mask[y0:y1, x0:x1]
    scale = size * 0.82 / max(roi.shape[:2])
    rw, rh = max(1, round(roi.shape[1] * scale)), max(1, round(roi.shape[0] * scale))
    resized = cv2.resize(roi, (rw, rh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    resized_mask = cv2.resize(roi_mask, (rw, rh), interpolation=cv2.INTER_NEAREST)
    source = np.zeros((size, size, 3), np.uint8)
    square_mask = np.zeros((size, size), np.uint8)
    left, top = (size - rw) // 2, (size - rh) // 2
    source[top:top + rh, left:left + rw] = resized
    square_mask[top:top + rh, left:left + rw] = resized_mask
    return source, square_mask, roi, [x0, y0, x1 - x0, y1 - y0]


def adjust_color(img, brightness=12, contrast=1.08, cyan=0.16):
    # 饱和算术避免 uint8 直接相加产生回绕。顺序：乘法 -> 加法 -> 冷色融合。
    gain = np.full(img.shape, contrast, dtype=np.float32)
    scaled = cv2.multiply(img.astype(np.float32), gain)
    scaled = np.clip(scaled, 0, 255).astype(np.uint8)
    offset = np.full_like(scaled, abs(brightness))
    bright = cv2.add(scaled, offset) if brightness >= 0 else cv2.subtract(scaled, offset)
    tint = np.full_like(img, (230, 190, 75))  # OpenCV 为 BGR 通道顺序
    return cv2.addWeighted(bright, 1 - cyan, tint, cyan, 0)


def cyber_background(size, seed=42):
    """程序绘制科幻背景，无需网络图片或模型。"""
    yy, xx = np.mgrid[:size, :size].astype(np.float32) / size
    cyan = np.exp(-((xx - 0.30) ** 2 + (yy - 0.36) ** 2) / 0.065)
    purple = np.exp(-((xx - 0.83) ** 2 + (yy - 0.64) ** 2) / 0.06)
    bg = np.stack((18 + 72 * cyan + 52 * purple,
                   9 + 40 * cyan + 7 * purple,
                   8 + 8 * cyan + 48 * purple), axis=2).astype(np.uint8)
    grid = np.zeros_like(bg)
    step = max(16, size // 18)
    for p in range(0, size, step):
        cv2.line(grid, (p, 0), (p, size - 1), (100, 48, 10), 1)
        cv2.line(grid, (0, p), (size - 1, p), (100, 48, 10), 1)
    bg = cv2.addWeighted(bg, 1, grid, 0.22, 0)
    center = (size // 2, round(size * 0.43))
    for factor, color in [(0.35, (230, 180, 30)), (0.37, (115, 65, 24))]:
        cv2.ellipse(bg, center, (round(size * factor), round(size * factor)),
                    0, 20, 335, color, max(1, size // 320), cv2.LINE_AA)
    rng = np.random.default_rng(seed)
    for _ in range(26):
        x, y = rng.integers(0, size, 2).tolist()
        length = int(rng.integers(max(3, size // 40), max(4, size // 7)))
        points = np.array([(x, y), (min(size - 1, x + length), y),
                           (min(size - 1, x + length), min(size - 1, y + length // 2))], np.int32)
        cv2.polylines(bg, [points], False, (125, 77, 28), 1, cv2.LINE_AA)
        cv2.circle(bg, (x, y), max(1, size // 256), (225, 175, 65), -1, cv2.LINE_AA)
    return bg


def feather(mask, size):
    return cv2.GaussianBlur(mask.astype(np.float32) / 255,
                            (0, 0), max(0.7, size / 400))[:, :, None]


def composite(layer, background, alpha):
    return np.clip(layer.astype(np.float32) * alpha +
                   background.astype(np.float32) * (1 - alpha), 0, 255).astype(np.uint8)


def light_overlay(img, mask, amount):
    size = img.shape[0]
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                       (2 * max(1, size // 220) + 1,) * 2)
    edge = cv2.subtract(cv2.dilate(mask, kernel), cv2.erode(mask, kernel))
    glow = cv2.GaussianBlur(edge.astype(np.float32) / 255, (0, 0), size / 65)
    yy, xx = np.mgrid[:size, :size]
    side = xx.astype(np.float32) / max(1, size - 1)
    color = np.stack((np.full_like(side, 255), 220 * (1 - side) + 30 * side,
                      30 * (1 - side) + 235 * side), axis=2)
    bloom = glow[:, :, None] * color * 2.8
    # 扫描光限定在人物掩模内部。
    scans = np.zeros_like(img)
    for row in range(0, size, max(5, size // 100)):
        scans[row, :] = (45, 24, 10)
    scans = cv2.bitwise_and(scans, scans, mask=mask)
    light = np.clip(bloom + scans.astype(np.float32), 0, 255).astype(np.uint8)
    return cv2.addWeighted(img, 1, light, amount, 0)


def blend_all(foreground, background, mask, strength, glow):
    alpha = feather(mask, foreground.shape[0])
    # 硬掩模 + 位运算基线，展示按人物区域合成。
    person = cv2.bitwise_and(foreground, foreground, mask=mask)
    back = cv2.bitwise_and(background, background, mask=cv2.bitwise_not(mask))
    hard = cv2.bitwise_or(person, back)
    f, b = foreground.astype(np.float32) / 255, background.astype(np.float32) / 255
    weighted = cv2.addWeighted(foreground, 1 - strength, background, strength, 0)
    additive = cv2.add(foreground, np.clip(b * strength * 255, 0, 255).astype(np.uint8))
    screen = np.clip((1 - (1 - f) * (1 - strength * b)) * 255, 0, 255).astype(np.uint8)
    outputs = {}
    for name, layer in [("weighted", weighted), ("additive", additive), ("screen", screen)]:
        outputs[name] = light_overlay(composite(layer, background, alpha), mask, glow)
    # 克隆中心必须与掩模包围盒中心一致，避免人物意外偏移。
    x, y, w, h = cv2.boundingRect(mask)
    center = (x + w // 2, y + h // 2)
    # 某些 OpenCV 版本会在内部修改传入掩模，传副本保持四种方法条件一致。
    cloned = cv2.seamlessClone(foreground, background, mask.copy(), center, cv2.NORMAL_CLONE)
    outputs["poisson"] = light_overlay(composite(cloned, background, alpha), mask, glow)
    return outputs, hard, alpha


def comparison_grid(source, mask, results):
    tiles = [("Original ROI", source), ("Foreground mask", cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR))]
    tiles.extend([(name.title(), img) for name, img in results.items()])
    tile_size, label_height = 384, 42
    rows = []
    for row in range(2):
        cells = []
        for title, img in tiles[row * 3:row * 3 + 3]:
            cell = np.full((tile_size + label_height, tile_size, 3), (22, 16, 14), np.uint8)
            cell[:tile_size] = cv2.resize(img, (tile_size, tile_size), interpolation=cv2.INTER_AREA)
            cv2.putText(cell, title, (15, tile_size + 28), cv2.FONT_HERSHEY_SIMPLEX,
                        0.65, (245, 220, 180), 1, cv2.LINE_AA)
            cells.append(cell)
        rows.append(np.hstack(cells))
    return np.vstack(rows)


def generate(args):
    original = read_image(args.input)
    # 限制 GrabCut 工作分辨率；原始输入坐标按同一比例映射。
    ratio = min(1.0, 1100 / max(original.shape[:2]))
    img = cv2.resize(original, (round(original.shape[1] * ratio), round(original.shape[0] * ratio)),
                     interpolation=cv2.INTER_AREA) if ratio < 1 else original.copy()
    if min(img.shape[:2]) < 32:
        raise ValueError("照片尺寸太小，短边至少需要 32 像素。")
    if args.mask:
        raw_mask = read_image(args.mask, cv2.IMREAD_GRAYSCALE)
        if raw_mask.shape != original.shape[:2]:
            raise ValueError("外部掩模必须与原照片宽高一致；白色为人物、黑色为背景。")
        mask = cv2.resize(raw_mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        mask = np.where(mask >= 128, 255, 0).astype(np.uint8)
        rect = None
    else:
        if args.rect:
            rect = validate_rect(args.rect, original.shape)
            x, y, w, h = rect
            left, top = round(x * ratio), round(y * ratio)
            right, bottom = min(img.shape[1], round((x + w) * ratio)), min(img.shape[0], round((y + h) * ratio))
            rect = validate_rect((left, top, right - left, bottom - top), img.shape)
        else:
            rect = select_rect(img)
        mask = grabcut(img, rect, args.interactive)
    source, square_mask, roi, bbox = prepare_portrait(img, mask, args.size)
    tuned = adjust_color(source, args.brightness, args.contrast, args.cyan)
    background = cyber_background(args.size, args.seed)
    results, hard, alpha = blend_all(tuned, background, square_mask, args.blend_strength, args.glow)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    for name, result in results.items():
        save_image(output / f"avatar_{name}.png", result)
    save_image(output / "comparison.png", comparison_grid(source, square_mask, results))
    save_image(output / "mask_original.png", cv2.resize(mask, (original.shape[1], original.shape[0]), interpolation=cv2.INTER_NEAREST))
    save_image(output / "mask_square.png", square_mask)
    save_image(output / "mask_feather.png", np.round(alpha[:, :, 0] * 255).astype(np.uint8))
    save_image(output / "person_roi.png", roi)
    save_image(output / "background.png", background)
    save_image(output / "bitwise_baseline.png", hard)
    rgba = cv2.cvtColor(tuned, cv2.COLOR_BGR2BGRA)
    rgba[:, :, 3] = square_mask
    save_image(output / "person_transparent.png", rgba)
    metrics = []
    inside = square_mask > 0
    for name, result in results.items():
        gray = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)
        metrics.append({"method": name, "foreground_mean_gray": round(float(gray[inside].mean()), 3),
                        "foreground_any_channel_255_percent": round(float(np.any(result[inside] == 255, axis=1).mean() * 100), 3)})
    with (output / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config.update({"opencv_version": cv2.__version__, "original_shape": list(original.shape),
                   "working_scale": ratio, "working_rect": rect, "working_roi": bbox})
    (output / "parameters.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    report = ["# 本人照片科幻头像：融合对比记录", "", "请确认输入照片属于本人。程序无法验证照片归属。", "",
              "四种结果使用同一人物掩模、色彩调整、背景与光效参数。", "",
              "| 方法 | 人物区域平均灰度 | 人物区域任一通道达到255的像素比例 |", "|---|---:|---:|"]
    report += [f"| {m['method']} | {m['foreground_mean_gray']} | {m['foreground_any_channel_255_percent']}% |" for m in metrics]
    report += ["", "上述数值是本次运行实测，只用于辅助比较亮度与通道饱和情况，不代表审美评分，也不能直接等同于过曝。", "",
               "![融合对比](comparison.png)", "", "## 观察时填写", "",
               "- 加权融合：脸部辨识度、背景透入程度：______", "- 加法融合：霓虹亮度、高光细节损失：______",
               "- 滤色融合：暗部提升、肤色变化：______", "- 泊松融合：边缘自然程度、色偏与面部对比度：______",
               "- 最终选择及理由：______", "", "泊松融合根据背景边界条件重建颜色，blend_strength 仅作用于另外三种算术融合。"]
    (output / "comparison_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"已生成：{output.resolve()}\n查看 comparison.png 对比四种融合效果。")
    return results


def main():
    parser = argparse.ArgumentParser(description="用本人照片生成科幻头像，并比较四种融合效果。")
    parser.add_argument("-i", "--input", type=Path, help="本人头像照片路径；省略时弹出选择框")
    parser.add_argument("-o", "--output", type=Path, default=Path(__file__).resolve().parent / "avatar_results")
    parser.add_argument("--rect", type=int, nargs=4, metavar=("X", "Y", "W", "H"), help="原始照片坐标系的人物矩形")
    parser.add_argument("--mask", type=Path, help="与原照片同大小的黑白掩模，白色为人物")
    parser.add_argument("--interactive", action="store_true", help="开启 GrabCut 画笔修正")
    parser.add_argument("--size", type=int, default=768)
    parser.add_argument("--brightness", type=int, default=12)
    parser.add_argument("--contrast", type=float, default=1.08)
    parser.add_argument("--cyan", type=float, default=0.16)
    parser.add_argument("--blend-strength", type=float, default=0.22)
    parser.add_argument("--glow", type=float, default=0.65)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not 256 <= args.size <= 2048:
        parser.error("size 必须在 256–2048 之间")
    if not -100 <= args.brightness <= 100 or not 0.1 <= args.contrast <= 3:
        parser.error("brightness 必须在 -100–100，contrast 必须在 0.1–3")
    if not 0 <= args.cyan <= 1 or not 0 <= args.blend_strength <= 1 or not 0 <= args.glow <= 2:
        parser.error("cyan、blend-strength 必须在 0–1；glow 必须在 0–2")
    if args.rect and args.mask:
        parser.error("rect 和 mask 不能同时使用")
    if not args.input:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        selected = filedialog.askopenfilename(title="请选择本人的头像照片", filetypes=[("照片", "*.jpg *.jpeg *.png *.bmp *.webp"), ("全部文件", "*.*")])
        root.destroy()
        if not selected:
            print("未选择照片，已退出。")
            return
        args.input = Path(selected)
        args.interactive = True
    try:
        generate(args)
    except InterruptedError as exc:
        print(exc)
    except (ValueError, OSError, cv2.error) as exc:
        parser.exit(1, f"生成失败：{exc}\n")
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
