# 树莓派视觉识别 · Raspberry Pi Vision

在树莓派 4B 上运行的本地视觉应用。CSI 摄像头持续采集画面，浏览器显示带标注的实时预览。点击按钮即可在人脸检测、表情分类、手写英文字母识别和纯预览之间切换。所有模式共用一个摄像头会话，模型在首次使用时加载。

| 功能 | 画面与结果 |
| --- | --- |
| 人脸检测 | YuNet 标出每张人脸的位置、检测分数及当前帧人脸数。 |
| 表情分类 | 对面积最大的三张人脸分别预测七类可见表情，模型分数低于 0.45 时显示“不确定”。 |
| 手写字母 | 将白纸上的单个深色字母放入绿色框。HOG 与线性 SVM 输出 A–Z 候选，详细结果显示前三名。 |
| 纯预览 | 查看摄像头画面，调整镜头方向、距离和光线。 |

## 安装与启动

已验证的设备为树莓派 4B 和 OV5647 CSI 摄像头，运行环境为 64 位 Debian 13、Python 3.13、OpenCV 4.12 和系统 Picamera2。三个推理模型已随仓库提供。以下命令适用于已安装 Picamera2 和 Python venv 的树莓派系统。

```bash
cd ~
git clone https://github.com/XZJ262624/raspberry-pi-vision.git
cd raspberry-pi-vision
python3 -m venv --system-site-packages .venv
.venv/bin/python -m pip install opencv-python-headless==4.12.0.88
bash run.sh
```

程序默认进入纯预览。在电脑的另一个终端建立 SSH 隧道，将 `rpi4b` 替换为树莓派的 SSH 别名或 `用户名@地址`。

```bash
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:18080:127.0.0.1:8080 rpi4b
```

保持两个终端开启，在浏览器访问 [实时预览](http://127.0.0.1:18080)。在运行程序的终端按 `Ctrl+C` 即可释放摄像头。

## 使用图片验证

```bash
bash run.sh face --image data/opencv_expression_example.jpg --port 0
bash run.sh letters --image letter_samples/A.png --port 0
.venv/bin/python verify.py
```

图片输入处理一帧后退出。结果保存在 `output/run_*/` 内，包含标注画面 `latest.jpg`、最后一帧结果 `latest.json` 和逐帧记录 `events.jsonl`。视频输入、画面旋转、运行时长等选项见[使用指南](docs/usage.txt)。

## 模型与验证记录

人脸检测和表情分类使用 OpenCV Zoo 的预训练模型。字母识别使用 EMNIST Letters 的 62,400 张图像训练，在 20,800 张独立测试图像上取得 90.29% 的首选准确率和 98.24% 的前三候选命中率。这里的准确率仅适用于该数据集。[评估与混淆矩阵](output/letters_metrics.json)

历史验证覆盖 OV5647 的 640×480 采集、公开样本中的 5 张人脸、字母 A、空白纸过滤和同一进程内 8 次模式切换。[模式切换记录](verification/mode_deployment_check.json) · [浏览器布局检查](verification/color_update_browser_check.json)

重训字母模型时，在安装了 OpenCV、NumPy 和 scikit-learn 的电脑上运行 `python download_assets.py` 获取训练数据，然后运行 `python train_letters.py`。数据和预训练模型的来源见[资源清单](assets_manifest.json)，第三方许可与上游说明保存在 [models](models/) 目录。
