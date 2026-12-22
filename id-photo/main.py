"""使用统一 RGB/HSV 阈值分割六张蓝底证件照，并完成背景替换。"""

from pathlib import Path
import csv

import cv2
import matplotlib.pyplot as plt
import numpy as np


# 所有路径都相对于 main.py，复制项目后仍可直接运行。
ROOT = Path(__file__).parent
INPUT_DIR = ROOT / "input"
OUTPUT_DIR = ROOT / "output"

# 六张照片统一使用同一组阈值，不针对单张照片调参。
# RGB 背景样本的 5%~95% 总体约为 R=0~126、G=39~199、B=89~254，
# 留出少量余量后得到下面的范围。
RGB_LOWER = np.array([0, 35, 80], np.uint8)
RGB_UPPER = np.array([140, 205, 255], np.uint8)

# OpenCV 中 H 为 0~179，S/V 为 0~255。
# 实测背景 H 主要集中在 100~108，而 V 中位数为 99~253，
# 所以严格限制蓝色色相 H，同时放宽亮度 V。
HSV_LOWER = np.array([98, 105, 60], np.uint8)
HSV_UPPER = np.array([115, 255, 255], np.uint8)

# OpenCV 使用 BGR 顺序。
COLORS = [
    ("red", (0, 0, 255)),
    ("white", (255, 255, 255)),
    ("light_gray", (220, 220, 220)),
    ("pink", (203, 192, 255)),
    ("green", (80, 180, 80)),
    ("purple", (180, 100, 180)),
]


def clean_mask(mask):
    """去除小噪点并填补小孔洞。"""
    mask = cv2.medianBlur(mask, 5)
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def get_regions(height, width):
    """生成背景边缘区和中央人像区，用于采样与辅助评价。"""
    edge = np.zeros((height, width), bool)
    edge[: round(height * 0.08), :] = True
    edge[: round(height * 0.78), : round(width * 0.06)] = True
    edge[: round(height * 0.78), -round(width * 0.06) :] = True

    center = np.zeros((height, width), bool)
    center[
        round(height * 0.20) : round(height * 0.65),
        round(width * 0.35) : round(width * 0.65),
    ] = True
    return edge, center


def analyze_background(name, rgb, hsv, edge):
    """统计边缘蓝色背景的 min、5%、中位数、95%、max。"""
    rgb_pixels = rgb[edge]
    hsv_pixels = hsv[edge]

    # 宽松蓝色条件仅用于清除采样区中可能混入的人物像素。
    blue = (
        (hsv_pixels[:, 0] >= 85)
        & (hsv_pixels[:, 0] <= 125)
        & (hsv_pixels[:, 1] >= 55)
    )
    rgb_stats = np.percentile(rgb_pixels[blue], [0, 5, 50, 95, 100], axis=0).astype(int)
    hsv_stats = np.percentile(hsv_pixels[blue], [0, 5, 50, 95, 100], axis=0).astype(int)

    print(f"Image: {name}")
    print("RGB min/P05/median/P95/max:", rgb_stats.tolist())
    print("HSV min/P05/median/P95/max:", hsv_stats.tolist())
    return rgb_stats, hsv_stats


def replace_background(image, mask, color):
    """羽化背景掩膜后，用 alpha 混合替换背景。"""
    # mask 白色代表背景：alpha=1 使用新背景，alpha=0 保留人物。
    alpha = cv2.GaussianBlur(mask, (5, 5), 0).astype(np.float32) / 255
    alpha = alpha[:, :, None]
    background = np.full_like(image, color)
    result = image * (1 - alpha) + background * alpha
    return np.clip(result, 0, 255).astype(np.uint8)


def save_comparison(rows, path):
    """保存“原图、两种 Mask、两种分割结果”对比图。"""
    titles = ["Original", "RGB Mask", "HSV Mask", "RGB Result", "HSV Result"]
    fig, axes = plt.subplots(len(rows), 5, figsize=(15, 4 * len(rows)), squeeze=False)

    for row_index, (name, images) in enumerate(rows):
        for col_index, image in enumerate(images):
            axis = axes[row_index, col_index]
            if image.ndim == 2:
                axis.imshow(image, cmap="gray", vmin=0, vmax=255)
            else:
                axis.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            if row_index == 0:
                axis.set_title(titles[col_index])
            if col_index == 0:
                axis.set_ylabel(name)
            axis.set_xticks([])
            axis.set_yticks([])

    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    # 1. 自动查找输入图片并创建输出目录。
    extensions = {".jpg", ".jpeg", ".png", ".bmp"}
    image_paths = sorted(
        [p for p in INPUT_DIR.iterdir() if p.suffix.lower() in extensions],
        key=lambda p: int(p.stem) if p.stem.isdigit() else p.name,
    )
    if not image_paths:
        raise FileNotFoundError("input 目录中没有图片")

    folders = [
        "rgb_mask", "hsv_mask", "rgb_segmented", "hsv_segmented",
        "replaced", "comparison", "statistics",
    ]
    for folder in folders:
        (OUTPUT_DIR / folder).mkdir(parents=True, exist_ok=True)

    print("===== Background Color Analysis =====")
    print("Unified RGB:", RGB_LOWER.tolist(), "~", RGB_UPPER.tolist())
    print("Unified HSV:", HSV_LOWER.tolist(), "~", HSV_UPPER.tolist())

    all_rows = []
    replaced_images = []
    statistic_rows = []
    metric_rows = []

    # 2. 六张图循环执行相同处理。
    for index, path in enumerate(image_paths):
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"无法读取图片：{path}")

        height, width = image.shape[:2]
        edge, center = get_regions(height, width)
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

        # 先统计背景颜色，再使用统一阈值分割。
        rgb_stats, hsv_stats = analyze_background(path.name, rgb, hsv, edge)
        statistic_rows.append([path.name, "RGB", *rgb_stats.flatten().tolist()])
        statistic_rows.append([path.name, "HSV", *hsv_stats.flatten().tolist()])

        # inRange 范围内为 255（白色背景），范围外为 0（黑色人物）。
        rgb_mask = clean_mask(cv2.inRange(rgb, RGB_LOWER, RGB_UPPER))
        hsv_mask = clean_mask(cv2.inRange(hsv, HSV_LOWER, HSV_UPPER))

        # 掩膜取反后，使用 bitwise_and 保留人物、背景置黑。
        rgb_result = cv2.bitwise_and(image, image, mask=cv2.bitwise_not(rgb_mask))
        hsv_result = cv2.bitwise_and(image, image, mask=cv2.bitwise_not(hsv_mask))

        stem = path.stem
        cv2.imwrite(str(OUTPUT_DIR / "rgb_mask" / f"{stem}_rgb_mask.png"), rgb_mask)
        cv2.imwrite(str(OUTPUT_DIR / "hsv_mask" / f"{stem}_hsv_mask.png"), hsv_mask)
        cv2.imwrite(str(OUTPUT_DIR / "rgb_segmented" / f"{stem}_rgb_segmented.png"), rgb_result)
        cv2.imwrite(str(OUTPUT_DIR / "hsv_segmented" / f"{stem}_hsv_segmented.png"), hsv_result)

        # 实际比较表明 HSV 更稳定，因此换背景采用 HSV mask。
        color_name, color = COLORS[index % len(COLORS)]
        replaced = replace_background(image, hsv_mask, color)
        cv2.imwrite(str(OUTPUT_DIR / "replaced" / f"{stem}_replaced_{color_name}.png"), replaced)

        # 边缘率越高越好；中心误分率越低越好。
        metrics = [
            np.mean(rgb_mask[edge] > 0),
            np.mean(hsv_mask[edge] > 0),
            np.mean(rgb_mask[center] > 0),
            np.mean(hsv_mask[center] > 0),
        ]
        metric_rows.append([path.name, *metrics])
        print("RGB/HSV edge rate:", f"{metrics[0]:.4f}", f"{metrics[1]:.4f}")
        print("RGB/HSV center false-positive:", f"{metrics[2]:.4f}", f"{metrics[3]:.4f}")
        print()

        row = [image, rgb_mask, hsv_mask, rgb_result, hsv_result]
        all_rows.append((path.name, row))
        replaced_images.append((path.name, color_name, replaced))
        save_comparison([(path.name, row)], OUTPUT_DIR / "comparison" / f"{stem}_comparison.jpg")

    # 3. 保存总对比图、换背景汇总图和统计 CSV。
    save_comparison(all_rows, OUTPUT_DIR / "comparison" / "all_comparisons.jpg")

    fig, axes = plt.subplots(2, 3, figsize=(9, 9))
    for axis, (name, color_name, image) in zip(axes.flat, replaced_images):
        axis.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        axis.set_title(f"{name} - {color_name}")
        axis.axis("off")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "comparison" / "replacement_overview.jpg", dpi=150)
    plt.close(fig)

    with (OUTPUT_DIR / "statistics" / "background_statistics.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:
        writer = csv.writer(file)
        writer.writerow(["image", "space", "min_1", "min_2", "min_3",
                         "p05_1", "p05_2", "p05_3", "median_1", "median_2", "median_3",
                         "p95_1", "p95_2", "p95_3", "max_1", "max_2", "max_3"])
        writer.writerows(statistic_rows)

    with (OUTPUT_DIR / "statistics" / "segmentation_metrics.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:
        writer = csv.writer(file)
        writer.writerow(["image", "rgb_edge_rate", "hsv_edge_rate",
                         "rgb_center_false_positive", "hsv_center_false_positive"])
        writer.writerows(metric_rows)

    print("Processing completed. Results saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
