"""科幻头像生成器极简版：启动后自主选择本人的照片。"""
from pathlib import Path
from tkinter import Tk, filedialog
import cv2
import numpy as np

root = Path(__file__).resolve().parent
output = root / "极简版结果"
output.mkdir(exist_ok=True)

# 1. 弹窗选择照片，再读取并等比缩小，支持中文路径。
window = Tk()
window.withdraw()  # 隐藏空白主窗口，只显示选图窗口。
photo = filedialog.askopenfilename(parent=window, title="请选择本人的照片",
    filetypes=[("图片", "*.jpg *.jpeg *.png *.bmp *.webp"), ("所有文件", "*.*")])
window.destroy()
if not photo:
    raise SystemExit("未选择照片，已退出。")
image = cv2.imdecode(np.fromfile(photo, np.uint8), 1)
if image is None or min(image.shape[:2]) < 32:
    raise SystemExit("所选照片无法读取或太小，请换一张照片。")
h, w = image.shape[:2]
scale = min(1, 900 / w, 640 / h)
image = cv2.resize(image, (round(w * scale), round(h * scale)))

# 2. 框选人物并分割：掩模中 255 为人物，0 为背景。
print("请框住完整人物，框外留背景，按 Enter 确认，按 C 取消。")
x, y, w, h = cv2.selectROI("Select person - Enter confirm", image, False, False)
cv2.destroyAllWindows()
if w < 3 or h < 3 or (x, y, w, h) == (0, 0, image.shape[1], image.shape[0]):
    raise SystemExit("已取消，或框选不合适；请框住人物并在框外留下背景。")
labels = np.zeros(image.shape[:2], np.uint8)
bg_model, fg_model = np.zeros((1, 65)), np.zeros((1, 65))
cv2.grabCut(image, labels, (x, y, w, h), bg_model, fg_model, 5, cv2.GC_INIT_WITH_RECT)
mask = np.where((labels == 1) | (labels == 3), 255, 0).astype(np.uint8)
contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
if not contours:
    raise SystemExit("没有分割到人物，请重新运行并框选。")
mask.fill(0)
cv2.drawContours(mask, [max(contours, key=cv2.contourArea)], -1, 255, -1)

# 3. 提取 ROI，补成正方形再缩放，避免人脸拉伸。
roi, mask = image[y:y + h, x:x + w], mask[y:y + h, x:x + w]
side = max(w, h)
py, px = (side - h) // 2, (side - w) // 2
roi = cv2.copyMakeBorder(roi, py, side - h - py, px, side - w - px, cv2.BORDER_CONSTANT)
mask = cv2.copyMakeBorder(mask, py, side - h - py, px, side - w - px, cv2.BORDER_CONSTANT)
roi = cv2.resize(roi, (600, 600))
mask = cv2.resize(mask, (600, 600), interpolation=cv2.INTER_NEAREST)
bright = cv2.add(roi, np.full_like(roi, 15))  # 饱和加法提亮，不会溢出回绕。
cyan = np.full_like(roi, (220, 180, 80))    # OpenCV 使用 BGR 颜色顺序。
person = cv2.addWeighted(bright, 0.85, cyan, 0.15, 0)

# 4. 绘制科幻背景，用与、非、或位运算完成背景替换。
background = np.full_like(roi, (35, 15, 15))
for p in range(0, 600, 40):
    cv2.line(background, (p, 0), (p, 599), (65, 35, 20), 1)
    cv2.line(background, (0, p), (599, p), (65, 35, 20), 1)
cv2.circle(background, (300, 300), 250, (200, 130, 30), 2)
front = cv2.bitwise_and(person, person, mask=mask)
back = cv2.bitwise_and(background, background, mask=cv2.bitwise_not(mask))
baseline = cv2.bitwise_or(front, back)

# 5. 比较加权和加法融合，并统一添加柔和边缘及轮廓光。
layers = {
    "Weighted": cv2.addWeighted(person, 0.8, background, 0.2, 0),
    "Additive": cv2.add(person, (background * 0.2).astype(np.uint8)),
}
alpha = cv2.GaussianBlur(mask, (15, 15), 0)[:, :, None] / 255.0
light = np.zeros_like(roi)
contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
cv2.drawContours(light, contours, -1, (255, 220, 40), 2)
light = cv2.GaussianBlur(light, (0, 0), 4)
results = {}
for name, layer in layers.items():
    mixed = (layer * alpha + background * (1 - alpha)).astype(np.uint8)
    results[name] = cv2.addWeighted(mixed, 1, light, 0.8, 0)

# 6. 保存过程图和两种头像，拼接对比图后显示。
files = {"Original ROI": roi, "Mask": mask, "Background": background,
         "Bitwise": baseline, **results}
for name, picture in files.items():
    cv2.imencode(".png", picture)[1].tofile(str(output / f"{name}.png"))
tiles = []
for name, picture in {"Original ROI": roi, "Mask": cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR), **results}.items():
    tile = cv2.copyMakeBorder(cv2.resize(picture, (300, 300)), 0, 32, 0, 0, cv2.BORDER_CONSTANT)
    cv2.putText(tile, name, (10, 323), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    tiles.append(tile)
comparison = np.vstack((np.hstack(tiles[:2]), np.hstack(tiles[2:])))
cv2.imencode(".png", comparison)[1].tofile(str(output / "comparison.png"))
print(f"结果保存在：{output}，按任意键关闭对比图。")
cv2.imshow("Comparison - press any key", comparison)
cv2.waitKey(0)
cv2.destroyAllWindows()
