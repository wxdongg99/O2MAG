# 256 张工程对照与环境安装

要核对论文和发布实现，请先看[原版运行与核验](AUTHOR_PROTOCOL_zh.md)。本页单独记录低显存、分组和评测接口的工程调整。

这套命令基于 [O2MAG 论文](https://arxiv.org/html/2603.18093v2) 和[作者代码](https://github.com/echrao/O2MAG)，从正常图、一张同类真实参考图及两个掩膜生成缺陷图。主实验使用本机已有的 AnomalyDiffusion 目标掩膜。掩膜生成、SD 预训练以及作者发布的成品合成集均不属于本次实验。

## 先出一张图

在仓库根目录运行。配置好 `paths.local.json` 的 `model` 后，单图不需要 MVTec 数据集或另一个掩膜库。

```bash
conda activate O2MAG
tools/reproduce doctor --demo-only
tools/reproduce demo
```

命令会打印新目录。打开 `image.png`，旁边有底图、参考图、两张掩膜和 `receipt.json`。榛子裂纹示例使用库内 `embed_bank/mvtec/hazelnut/crack/000.pt`，只检查推理。下面的 `ago` 会从头优化独立向量，正式实验不读取该示例。

自动选卡优先选空闲显存较多的卡，无合适设备时回落 CPU。可显式指定 `--device cpu` 或 `CUDA_VISIBLE_DEVICES=1 tools/reproduce demo --device cuda:0`。后者用进程可见的第一张卡。GPU 连续占用时请先检查空闲显存。

## 在新机器上部署

从源码运行。下列版本在 Linux x86-64、Python 3.10 和 CUDA 12.1 版 PyTorch 上验证过。没有自动下载大模型或数据集的步骤。

```bash
conda create -n O2MAG python=3.10.18 pip
conda activate O2MAG
python -m pip install -r requirements-repro.txt -c repro/constraints-linux-py310.txt
python -m pip check
CUDA_VISIBLE_DEVICES="" python -B -m unittest discover -s tests
cp paths.example.json paths.local.json
```

- 运行入口会选择当前激活的 O2MAG 环境，也可设 `O2MAG_PYTHON=/path/to/python`。基础依赖和 Linux 实测约束分开存放。原 `environment.yml` 的 Gradio 5.40.0 需要 huggingface-hub ≥0.33.5，但该文件又固定 0.23.4。本入口保留模型栈和 hub 版本，独立于 Gradio，补齐 imgaug 和 LPIPS。离线画廊无需 Web 服务。
- 编辑 `paths.local.json`，相对路径以该 JSON 所在目录为准。命令行 `--model`、`--mvtec`、`--masks`、`--run` 优先。也支持 `O2MAG_MODEL`、`O2MAG_MVTEC`、`O2MAG_MASKS`、`O2MAG_OUTPUT`。把本机路径和所有生成物放在 Git 之外。
- `model` 需要 Diffusers 目录，包括 `model_index.json`、`feature_extractor`、`scheduler`、`tokenizer`、`text_encoder`、`unet`、`vae` 和模型索引要求的安全检查器。使用未加 `fp16` 或 `non_ema` 后缀的 FP32 safetensors。请遵守各自的模型和数据许可。
- `mvtec` 下直接是 `bottle`、`grid` 等目录，各自包含 `train/good`、`test/good`、`test/<defect>` 和 `ground_truth/<defect>`，保留原始连续三位 PNG 编号。`masks` 下是 `<product>/<defect>/<整数>.jpg`。
- 完整流程需要 `$TORCH_HOME/hub/checkpoints` 下已有 `resnet34-b627a593.pth`、`inception_v3_google-0cc3c7bd.pth` 和 `vgg16-397923af.pth`。Torch 默认目录为 `~/.cache/torch`。`doctor` 会验证文件指纹。

## 两个产品的缩小实验

```bash
tools/reproduce doctor
tools/reproduce run --products bottle grid --count 32 --seeds 0 1 7
```

默认实验名是输出根下的 `pilot`。再次执行同一命令复用原计划，完成的向量、图片和单种子下游训练会先核验再跳过。换参数或新实验请指定另一条 `--run`。`prepare` 拒绝覆盖已有目录。`run` 仅在已完成的下游种子间恢复，进程在某个种子训练期间退出时重跑该种子。按阶段执行时使用下面的命令。

```bash
tools/reproduce prepare --products bottle grid --count 32 --seed 2025
tools/reproduce verify --stage plan
tools/reproduce ago
tools/reproduce verify --stage bank
tools/reproduce render
tools/reproduce verify
tools/reproduce quality
tools/reproduce eval --task classification --seeds 0 1 7
tools/reproduce eval --task localization --seeds 0 1 7
tools/reproduce report --seeds 0 1 7
```

`ago` 和 `render` 以单个向量或单张图片为锁粒度，可在同一个支持 `flock` 的文件系统用不同显卡并行启动。`render --ready-only` 只处理当时已就绪的向量。全部优化完成后还须运行 `render` 和 `verify`。`eval --product grid --task classification --seeds 7` 可单独运行一个下游任务。不要同时让两个机器写同一份实验目录。先核验输入、代码和 SD 的哈希，再按产品拆分生成或按产品和种子拆分评测。

```bash
tools/reproduce gallery
tools/reproduce render --key bottle/broken_large/000 --variant literal
tools/reproduce render --key bottle/broken_large/000 --variant no-ago
tools/reproduce gallery
```

`gallery` 可预览已完成的图片，`report` 会增加正式指标与逐轮曲线。对照图单独保存在 `controls`，不计入 `generated`。`literal` 沿用作者批处理的下划线匹配，`no-ago` 关闭文本向量优化，其他条件不变。

## 生成和划分

1. 每类真缺陷按编号排序，前 `floor(N / 3)` 张做参考，其他只评测。正常底图来自 `train/good`。计划检查已解码的真实训练图和测试图有无相同像素，并记录原图、标注、底图和目标掩膜哈希。此核验覆盖当前可见数据，已有目标掩膜库的上游训练来源需另行证明。
2. 在现有掩膜编号 0–499 中按产品取所有类别都有效的编号交集，在 256 和 512 下都须非空且非全白，等间距取 32 个编号。同一产品不同缺陷共享逐张正常底图。底图按原 `img_augment.py` 策略构造。参考图由原面积筛选和 SSIM 匹配确定。
3. 对每张被选作参考的真实缺陷图，冻结 SD 1.5，在 512×512 输入上优化正向文本向量 `[1,77,768]`。按原代码在 64×64 潜空间随机抽时间步和噪声，以 CFG 7.5 的噪声预测 MSE 为目标。Adam 学习率 0.003，500 步。只缓存同一冻结 VAE 的后验分布，每次重新采样。`bank` 中有向量和全程损失，按训练样本、权重、实现与种子校验复用。
4. 参考和底图分别 DDIM 反演。三分支共用 50 步、CFG 7.5 的 FP32 采样。沿用 `McaControlReplace` 的早期替换、解码层注意力移植、局部词元增强和 `LocalBlend`，仅保存目标分支。复用反演时每次退出采样都恢复注意力钩子。低显存模式避免构造随后被重算的完整自注意力矩阵，未编辑处按单图计算，交叉注意力仍按原算法处理。
5. 生成回执包含代码和输入指纹、编辑位置、实际去噪步数、设备、输出哈希。图片和掩膜落盘后才写完成标记。核验拒绝缺失、多余、重复编号或与计划不符的产物。

### 与发布脚本的区别

| 环节 | 处理 |
|---|---|
| 参考池 | `mask_select.py` 的向上取整会与评测向下取整的边界相交。主实验统一向下取整，`ceil_would_leak` 仅作旧规则诊断。 |
| 复合类名 | 原批量脚本把 `broken_large` 用于搜索 `broken large`，没有命中。主实验按提示里的单词选取，权重仍为 100。 |
| 分类读取 | 原脚本找 `0.jpg`，生成器实际写 `000_003_triag.png`。直接从清单读取 PNG，按类别名固定标签顺序。 |
| 定位增强 | 先以最近邻将掩膜对齐到图像尺寸，再做发布版的配对裁剪、旋转和平移。原 JPG 掩膜保持字节不变。 |
| 下游复现 | 用显式设备，分类缓存确定性预处理。定位测试分批前向。模型、损失、采样概率、更新轮数与发布脚本一致。按种子保存预测、固定末轮权重和曲线。 |

## 如何读结果

- `report/index.html` 提供本地画廊、标签切换、掩膜叠加及曲线。`report/samples.png` 在完成后固定显示每个类别的第 000 张。`report/summary.md`、`summary.json` 和 `metrics.csv` 保存汇总与逐种子指标。CSV 数值是 0–1 的比例，主表为百分数。
- 分类按产品分别训练 ImageNet ResNet-34，只看合成缺陷，每轮索引重复五次，30 轮。定位沿用发布 U-Net 和 FocalLoss，每轮 500 个样本、200 轮，抽样概率为正常 50%、真实参考缺陷 10%、合成缺陷 40%。二者均用 Adam、批量 8、初始学习率 0.0001，于总轮数 80% 和 90% 时各乘 0.2。
- 主指标固定末轮，三种子报告均值 ± 样本标准差。附表的分类峰值及定位四项之和最高轮直接使用了测试集，可能偏高。定位选轮四项为 AUROC-I、AUROC-P、AP-P、PRO。像素 AP 和 AUROC 沿用原程序的缩放后 uint8 截断，PRO 沿用非零连通域，F1-P 为步长 0.01 的最大值。汇总时重新读取逐样本预测，并用 sklearn 和原版 PRO 复核。
- KID × 1000 用发布脚本的 Inception 特征、三次核和 50 次子采样，同时列出全部真实缺陷和严格留出版本。小样本无偏估计可能为负。IC-LPIPS 参照本地 CRISP 口径，用 VGG 在 256×256 的 **RGB 合成图** 上按最近真实参考分簇，先求簇内成对距离再对有效簇等权平均。单张簇不计，每簇最多 50 张。此口径未被作者的独立 IC-LPIPS 脚本核验。
- 同一生成库上的多个下游种子只能度量下游波动。缩小数据量和修复划分均会影响结果，不能把本实验直接当作论文全量分数。

### 逐类复核

`report/defects.csv` 把每个缺陷的目标面积、真实留出面积、最常用参考图及其使用次数、SSIM、未配准 IoU、KID、IC-LPIPS 和分类召回率放在一行。面积和召回以 0–1 的比例存储。掩膜在 256 像素下最近邻缩放并以 127 为阈值。以下限制影响解释。

- `reference_ssim` 是原选择算法返回的全图分数。`reference_iou` 直接比较当前位置的前景重叠。对于占比很小的缺陷，大片共同背景可使 SSIM 很高。参考与目标的位置允许不同，低重叠本身不能证明迁移失败。
- `identical_holdout_masks` 只在事后对照目标掩膜与同类留出标注，既不影响配对也不用于筛图。检查同尺寸同位置下二值像素是否相同，无法追溯已有掩膜生成器的训练记录。
- 如已生成固定第 000 张的对照，`report/controls.csv` 给出同输入下不同算法在掩膜内外造成的 RGB 差异。这里测量变化幅度，不能据此判断质量优劣。

### 可选的正常底图对照

在 `quality` 完成后运行 `tools/reproduce background --device cpu`，再运行 `report`。这个诊断把本次所有正常输入按原双线性处理到 512，直接计算 KID 和 IC-LPIPS。它使用相同的参考/留出图、相同的底图编号和同一批 KID 子样本。程序还会按原设置复算生成图的 KID，若与已存结果不一致则停止。输出为 `background.json` 和 `report/background.csv`。该对照不经过反演、VAE 和生成器，也不参与下游训练。它适合判断全图指标对局部编辑是否敏感，不能度量单个模块的独立贡献。

`report` 还会在 CPU 上重新加载末轮分类器，复核留出预测，并统计每张合成训练图只看一次时的训练集正确数。该分数反映训练集拟合程度，不能作为测试成绩。

### 复现边界

固定数据划分与种子可以核查样本、标签、配置和输出，但不能保证重新训练产生逐位相同的结果。脚本设置了 Python、NumPy、PyTorch 种子及 cuDNN 确定性选项，仍保留发布版 U-Net 的双线性上采样。固定输入反复执行其 CUDA 反向操作时，本次环境中能观测到小幅梯度差异。需要精确核对已报告数据时，请保留原预测、原权重及回执。

### 查看真实留出样本

`report/index.html` 的“真实留出图复核”按原始相对路径而非加载顺序合并分类与定位结果。每张图可查看输入、人工标注、种子平均热图和各分类器的末轮预测。正常图不参与缺陷分类，显示为不适用。热图固定使用 0–1 色标，仅便于查看，主表仍逐个种子评分。`report/votes.csv` 保留每张真实缺陷图的类别和预测。页面依赖同一实验目录中的本地图片，不要把它连同 MVTec 原图发布到公开仓库。
