树莓派第三部分：OpenCV 图像识别实验

部署位置：/home/dav/embedded_lab/lab_ai
环境：Python 3.13 + OpenCV headless 4.12.0 + 系统 NumPy/Picamera2。
一个程序内切换三种识别模式，适用于本机约 1GB 内存。无需 sudo，不使用云端推理。

一、先看摄像头画面
在树莓派 VS Code 终端运行：
  cd /home/dav/embedded_lab/lab_ai
  bash run.sh
默认进入纯预览；浏览器上方可点击“人脸检测”“表情识别”“手写字母”“纯预览”。
切换不需要关闭程序，也不重新打开摄像头。模型首次使用时加载，之后复用。
高亮按钮表示当前已生效的模式；首次加载期间显示“正在切换”。
若模型加载失败，页面显示错误并继续原模式。
在 VS Code “端口/PORTS”面板转发远程 8080 端口，然后打开该端口的本地地址。
也可在 Windows PowerShell 单独保持以下命令运行：
  ssh -o ExitOnForwardFailure=yes -N -L 127.0.0.1:18080:127.0.0.1:8080 rpi4b
然后电脑浏览器打开 http://127.0.0.1:18080 。树莓派端仍使用8080。
画面只在树莓派本地监听，通过 SSH 隧道访问。切换功能直接点击页面按钮。
退出整个程序时才按 Ctrl+C；同一时间仅运行一个摄像头程序。
也可在电脑 PowerShell 用一条命令同时启动程序和隧道：
  ssh -t -o ExitOnForwardFailure=yes -L 127.0.0.1:18080:127.0.0.1:8080 rpi4b "cd /home/dav/embedded_lab/lab_ai && bash run.sh"
保持窗口打开，浏览器访问 http://127.0.0.1:18080 。
以下 face / letters / expression 命令仍可指定启动时的模式，启动后同样支持按钮切换。
画面方向不正时为各命令追加 --rotate 90/180/270，表示顺时针旋转角度。

二、人脸检测（OpenCV YuNet 开源预训练模型）
  bash run.sh face
无需录入本人或建立身份库。画面标出所有检测到的人脸位置、检测分数以及 Faces 数量。
终端和浏览器显示 detected_faces、各人脸 box（x、y、宽、高）及 detection_score。
数量是当前帧检测数，不是累计人数或去重人数；不判断姓名或身份。
采用公开预训练模型直接推理，不声称重新训练了人脸模型。
可以用公开示例离线验证：
  bash run.sh face --image data/opencv_expression_example.jpg --port 0

三、手写英文字母（EMNIST Letters + HOG + 线性 SVM）
  bash run.sh letters
用黑色笔在白纸上写一个正向 A-Z 字母，放入绿色框，保持四周留白、光线均匀、笔画清晰。
模型合并大小写，只输出26个字母类别，不是数字、中文或整词识别。
左上角的小图是送入分类器的归一化笔画；如果小图是纸边或阴影，应调整纸张和光线。
终端/浏览器显示前3个候选，score 是 SVM 分类分数，不是百分比置信度。
空白输入会被过滤，但任意非字母图形仍可能被分类为某个字母。
电脑训练：62,400张训练图；独立测试：20,800张；准确率90.2885%，前三候选命中率98.2404%。
该准确率属于EMNIST测试集，不能当作摄像头现场准确率。摄像头效果必须单独记录。
复现实验：电脑虚拟环境运行 train_letters.py；随机种子2026；模型仅保存权重，无需在Pi安装sklearn。

四、表情分类（YuNet + Progressive Teacher/MobileFaceNet）
  bash run.sh expression
无需身份录入。可面对镜头演示或使用下文的公开示例图片，记录类别及模型分数。
使用开源预训练模型推理，无需采集本人训练数据。
类别：angry、disgust、fearful、happy、neutral、sad、surprised；低分显示uncertain。
这些标签仅描述图像中的表情外观，不代表人的真实情绪、心理状态或健康状况。

五、图片/视频输入及记录
  bash run.sh letters --image letter_samples/A.png --port 0
  bash run.sh expression --image data/opencv_expression_example.jpg --port 0
  bash run.sh expression --video /绝对路径/视频.mp4
每次运行生成独立 output/run_* 目录：
  latest.jpg：最后一张标注画面；latest.json：最后一次结果；events.jsonl：逐帧识别记录。
默认不保存完整视频。--frames 10 或 --duration 10 可限制采集次数或运行秒数。
切换功能后继续写入同一运行目录，events.jsonl 每帧的 mode 记录实际模式，frame 连续递增。
--image 仍为单张图片验证，处理一帧就退出；页面持续切换请使用摄像头或足够长的视频。
日志目录名使用树莓派系统时钟；本次检查发现该时钟与电脑日期不一致，报告日期请据实际填写。

六、已完成与待完成的验证
已验证：OV5647枚举及640x480实际采集、OpenCV/Picamera2兼容、公开样本的人脸检测、
表情模型推理、字母A识别、空白过滤、浏览器预览、资源释放和记录文件。
output/verification.json 为部署后离线功能检查，不代表真实场景准确率。
verify_lab.py 还会在同一个视频进程中往返切换各模式，检查按钮入口、结果字段与连续日志。
尚需人脸检测、纸面字母识别及表情现场演示；这些需要用户摆放镜头与样本。

来源及许可
OpenCV Zoo：https://github.com/opencv/opencv_zoo
YuNet：https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet
表情模型：https://github.com/opencv/opencv_zoo/tree/main/models/facial_expression_recognition
EMNIST：https://www.nist.gov/itl/products-and-services/emnist-dataset
原作者：Cohen, Afshar, Tapson & van Schaik (2017), EMNIST: an extension of MNIST to handwritten letters.
NIST下载地址在本机返回403，因此使用固定版本公开镜像 Heliosoph/EMNIST；镜像说明保存在data中。
模型、数据下载地址与SHA256在 assets_manifest.json；模型许可在models/LICENSE_*。
表情模型上游README声明Apache-2.0，但其目录缺少所链接的LICENSE文件；保留该声明及Apache标准许可文本。
