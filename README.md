# 多模态机器学习实验

[实验一报告（含 50 条纠正记录）](reports/experiment1.pdf)　·　[实验二报告（含运行截图）](reports/experiment2.pdf)　·　[运行演示（MP4，1 分 24 秒）](reports/demo.mp4)

两项实验共用一个 Python 环境，所有命令均在仓库根目录执行。模型下载后可离线推理，无需 API 密钥。演示由实际命令输出和本地结果页剪辑而成，省去了模型加载和建库的等待时间。

| 实验 | 任务 | 结果 |
| --- | --- | --- |
| 一 | 用图文相似度找出标错的图片 | [50 张图片及纠正类别](Experiment1/results/so400m/noisy_labels.json) · [分差明细](Experiment1/results/so400m/disagreements.csv) |
| 二 | 本地论文检索、主题归档和以文搜图 | [论文排名](Experiment2/results/papers_qwen.csv) · [图片排名](Experiment2/results/images.csv) · [归档清单](Experiment2/results/archive.csv) |

## 环境配置

Python 3.11 或 3.12，支持 Windows、Linux 和 macOS。下面以 Windows PowerShell 为例。

```powershell
git clone https://github.com/gardeniay/multimodal-learning-labs.git
cd multimodal-learning-labs
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py --help
```

在 Linux 或 macOS 下用 `python3.12 -m venv .venv` 创建环境并执行 `source .venv/bin/activate`。若 PowerShell 不允许执行激活脚本，可直接用 `.\.venv\Scripts\python.exe` 替换命令开头的 `python`。

本次运行使用 NVIDIA 显卡。新建环境时，若用 CUDA 12.8 版 PyTorch，可将上面的依赖安装命令换成下面两行。程序自动选择设备，也可在各功能命令后加 `--device cpu` 或 `--device cuda`。

```powershell
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

### 模型准备

```powershell
python prepare_models.py
```

这条命令从 ModelScope 下载前三个模型到 `models/`，共约 7.3 GB。文件按远端 SHA-256 校验，重新执行会跳过已校验的文件。只运行一项功能时，可以按下表选用 `python prepare_models.py --only qwen base` 这样的命令。

| 参数 | 模型 | 用途 |
| --- | --- | --- |
| `qwen` | [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) | 论文检索和主题分类 |
| `base` | [SigLIP 2 Base/16](https://huggingface.co/google/siglip2-base-patch16-224) | 以文搜图，实验一对照 |
| `so400m` | [SigLIP 2 So400m/14](https://huggingface.co/google/siglip2-so400m-patch14-384) | 实验一正式结果 |
| `e5` | [Multilingual E5 Small](https://huggingface.co/intfloat/multilingual-e5-small) | 可选的论文检索对照 |

也可以自行下载模型，把配置、分词器、图像预处理配置和 safetensors 权重放入同名子目录。目录名取模型标识的最后一段，如 `models/Qwen3-Embedding-0.6B/`。

## 实验一　噪声标签检测

将课程提供的 441 张图片放在 `Experiment1/Experiment1_Image/`，标注文件放在 `Experiment1/experiment_1_infos.json`。仓库保留了推理结果，未重新分发课程原图。若使用其他目录，可传入 `--images` 和 `--annotations`。

```powershell
python main.py detect_noise
python main.py detect_noise --variant base
```

程序从原始标注中整理出 97 个类别，分别用类别简称和完整名称生成英文提示。对每张图计算与全部类别的余弦相似度，再按“最高相似度减去原标注相似度”排序。默认取前 50 个分歧项，可用 `--count` 修改数量。

- [正式提交清单](Experiment1/results/so400m/noisy_labels.json)使用 `filename` 和 `true_label` 两列，保留课程标注中的同义词。
- [So400m 明细](Experiment1/results/so400m/disagreements.csv)包括 54 条分歧，`selected=1` 表示列入清单。[Base 明细](Experiment1/results/base/disagreements.csv)用于对照。
- 检测程序只用文件名定位图片。生成结果后，可用下面的独立脚本将文件名前缀与 [ImageNet 类别索引](https://storage.googleapis.com/download.tensorflow.org/data/imagenet_class_index.json) 对照。离线时传入 `--index 本地索引文件路径`。

```powershell
python -m Experiment1.verify
python -m Experiment1.verify --predictions Experiment1/results/base/noisy_labels.json
```

两组模型找到了同一批 50 张图片。So400m 的 50 个纠正类别都和索引相符，Base 有一张把电气开关识别成了自动售货机。

## 实验二　文献与图像管理

### 1. 导入资料

可以直接把自己的目录传给索引命令。复现实验时，按 [论文清单](Experiment2/papers.tsv) 和 [COCO128](https://docs.ultralytics.com/datasets/detect/coco128/) 准备数据。

```powershell
python Experiment2/prepare_data.py
python main.py index_papers Experiment2/data/papers
python main.py index_images Experiment2/data/coco128/images/train2017
```

下载脚本支持 `--only papers`、`--only images`，只需试运行时可用 `--limit 3` 取清单前 3 篇。已下载的文件会保留。建库时递归扫描子目录，跳过未变化的文件，清除当前扫描目录内已经失效的路径。遇到损坏的文件会列出原因，其他可读文件仍会入库。

PyMuPDF 按页提取文本，英文片段最长 850 个字符，中文占比较高时缩短到 380 个字符。每篇另存一条由标题和摘要构成的概述。SQLite 保存文件路径、页码、原文和向量，NumPy 做精确检索。没有文字层的扫描件需要先做 OCR。

### 2. 检索论文和图片

```powershell
python main.py search_paper "Transformer 的核心架构是什么？" -k 2 --html Experiment2/demo/transformer.html
python main.py search_paper "怎样利用孪生网络生成可以做语义匹配的句向量？" --files-only -k 3
python main.py search_image "一只叼着紫色飞盘的白狗" -k 3 --html Experiment2/demo/frisbee.html
python main.py search_image "雪地里滑雪的人" -k 3 --json
```

检索论文时，每篇只返回得分最高的片段和对应的 PDF 页码。片段分数考虑语义相似度、英文术语覆盖率和参考文献等干扰，篇级得分由最佳片段与概述按 7∶3 加权。图片按文字向量与图像向量的余弦相似度排序，建库和查询都不读取类别标注。

| 参数 | 含义 |
| --- | --- |
| `-k 3` 或 `--top-k 3` | 返回前 3 项，默认 5 项 |
| `--files-only` | 只列出文件路径，可与 `--json` 合用 |
| `--html 路径` | 导出本地结果页。点击标题打开 PDF 对应页，点击文件名查看原图 |
| `--json` | 将查询、索引或归档结果输出为 JSON |
| `--db 路径` | 指定独立的 SQLite 文件，默认使用 `.library/index.sqlite3` |

### 3. 单篇添加与批量整理

下面的演示先复制 6 篇论文，使用单独的索引。添加单篇论文后预览其余文件的分类，最后一条命令执行移动。

```powershell
python Experiment2/make_demo.py
python main.py add_paper Experiment2/demo/inbox/1706.03762.pdf --topics "CV,NLP,RL" --db .library/demo.sqlite3
python main.py organize_papers Experiment2/demo/inbox --topics "CV,NLP,RL" --db .library/demo.sqlite3 --dry-run
python main.py organize_papers Experiment2/demo/inbox --topics "CV,NLP,RL" --db .library/demo.sqlite3 --html Experiment2/demo/archive.html
```

分类时把主题与标题、摘要做向量匹配。常用缩写会展开成主题描述，也可以直接写中文或英文主题。每篇选择一个最相近的主题。默认在原目录下建立子文件夹，`--dest` 可改归档位置，`--copy` 保留源文件。目标位置有同名文件时自动加序号，已经位于主题目录的论文不会重复移动，若本次使用的是空数据库，仍会为这些论文建立索引。演示目录非空时，可用 `make_demo.py --out 新目录` 另建副本。

### 4. 复核结果

在只包含上述 50 篇论文和 128 张图片的默认索引上运行。对照实验另建 E5 索引，未下载 E5 时可省略 `--compare-e5`。

```powershell
python prepare_models.py --only e5
python -m Experiment2.evaluate --compare-e5
```

| 检索任务 | 查询数 | 首位命中 | 前 3 名命中 | 前 5 名命中 |
| --- | ---: | ---: | ---: | ---: |
| 论文 · Qwen3 | 20 | 18 | 20 | 20 |
| 论文 · E5 | 20 | 16 | 18 | 18 |
| 图片 · 中文类别名 | 71 | 48 | 63 | 66 |
| 图片 · 英文类别名 | 71 | 62 | 69 | 70 |

[论文问题](Experiment2/questions.tsv)由 15 条中文问题和 5 条英文问题组成，每条预先指定一篇目标论文。图片测试采用能和图像对应上的 71 个类别，前 k 张图中有一张标注包含目标类别即计为命中。压缩包内编号 250、508 的图片缺少同名标注，编号 656、659 的标注没有对应图片。图片库保留全部 128 张，缺标图不计为命中。

批量归档的完整检查使用独立副本。脚本逐个比较原件和归档文件的 SHA-256，并核对索引中的路径。

```powershell
python Experiment2/make_demo.py --all --out Experiment2/demo/full
python main.py organize_papers Experiment2/demo/full --topics "CV,NLP,Multimodal,Generative,RL,Robotics" --db .library/full.sqlite3
python -m Experiment2.check_archive
```

## 本地测试

```powershell
python -m pip install pytest
python -m pytest -q
```

测试使用临时 PDF、图片及小型向量样本，无需下载模型。完整数据下的检索结果见 [Qwen3](Experiment2/results/papers_qwen.csv)、[E5](Experiment2/results/papers_e5.csv) 与 [中英文搜图](Experiment2/results/images.csv)。
