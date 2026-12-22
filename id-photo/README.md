# Python + OpenCV 蓝底证件照分割与背景替换

## 项目内容

本项目对 6 张存在不同光照和蓝色背景差异的证件照，分别使用统一的 RGB 阈值与统一的 HSV 阈值进行背景分割，输出二值掩膜、人物分割结果、定量辅助指标、对比图，并采用效果更稳定的 HSV 掩膜替换为 6 种不同背景色。

## 运行环境

- Python 3
- OpenCV (`cv2`)
- NumPy
- Matplotlib

## 安装与运行

在项目根目录执行：

```bash
pip install -r requirements.txt
python main.py
```

程序会自动遍历 `input/` 下的 `.jpg`、`.jpeg`、`.png`、`.bmp` 文件，不需要手工填写图片路径。所有路径均以项目目录为基准，可直接复制到其他电脑运行。

## 统一阈值

六张图片严格共用以下阈值：

```text
RGB Lower = [0, 35, 80]
RGB Upper = [140, 205, 255]
HSV Lower = [98, 105, 60]
HSV Upper = [115, 255, 255]
```

代码在正式分割前会统计各图背景样本的 RGB/HSV 最小值、最大值、中位数及 5%/95% 分位数，并将结果打印到控制台和写入 CSV。

## 目录与输出说明

```text
opencv_id_photo_experiment/
├── input/                         # 6 张原始证件照
├── output/
│   ├── rgb_mask/                  # RGB 二值背景掩膜
│   ├── hsv_mask/                  # HSV 二值背景掩膜
│   ├── rgb_segmented/             # RGB 人物保留、背景置黑结果
│   ├── hsv_segmented/             # HSV 人物保留、背景置黑结果
│   ├── replaced/                  # HSV 掩膜生成的换背景结果
│   ├── comparison/                # 逐图对比、总对比、换背景汇总图
│   └── statistics/                # 背景统计与辅助指标 CSV
├── main.py
├── requirements.txt
├── README.md
└── result_analysis.md             # 已按实际运行结果整理的实验报告
```

重点查看：

- `output/comparison/all_comparisons.jpg`：6 张照片的 RGB/HSV 五栏总对比。
- `output/comparison/replacement_overview.jpg`：6 种换背景结果汇总。
- `result_analysis.md`：结合实际统计与结果编写的中文实验分析。

## 说明

中心误分率与边缘背景识别率仅用于观察统一阈值的误分趋势，并非基于人工标注的像素级准确率。项目没有 Ground Truth，因此不伪造 IoU、Dice 或 Precision。
