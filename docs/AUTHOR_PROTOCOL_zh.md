# O2MAG 原版运行与核验

本页以 [论文 v2](https://arxiv.org/html/2603.18093v2)、[作者仓库的固定版本](https://github.com/echrao/O2MAG/tree/ff4d67827d6a0baf019de0d549b63f5ebf20aa61) 和作者本人在 Issues 中的说明为依据。目标是复现输入、模型、采样、条件注入和下游训练。能生成 PNG、进程退出码为零或某个数字接近论文，都不能单独证明实现正确。

## 两条路径

| 用途 | 命令 | 默认输出 | 解释 |
|---|---|---|---|
| 核对发布实现 | `tools/reproduce author ...` | `outputs/author` | 从 Git 导出作者提交，校验脚本、Notebook、配置、类别与向量，原文件在独立目录执行 |
| 对照低显存、数据边界和多种子 | `tools/reproduce run` | `outputs/pilot` | [工程对照](PILOT_20261230.md)，含主动修正，不能标作原封不动的作者脚本 |

在 2026-12-30 核对时，作者 `echrao/O2MAG` 的 `main` 与本仓库导入时的 HEAD 都为 `ff4d67827d6a0baf019de0d549b63f5ebf20aa61`。原版命令从该提交导出，工作区的低显存优化不参与原版批处理。不要把生成的向量写回源目录。

## 按原版跑一次

先按[环境步骤](REPRODUCE_zh.md#在新机器上部署)创建 O2MAG 环境并填写 `paths.local.json`。Linux、Python 3.10.18、PyTorch 2.1.2、torchvision 0.16.2、diffusers 0.29.2、transformers 4.26.1。使用完整 Git 历史。主实验需要本地 Diffusers 格式的标准 SD 1.5，不加载微调 U-Net。作者在 [#7](https://github.com/echrao/O2MAG/issues/7#issuecomment-4272363590) 和 [#4](https://github.com/echrao/O2MAG/issues/4#issuecomment-4230683594) 说明了权重来源。模型目录通过参数传入，避免照抄作者机器上的绝对路径。

```bash
conda activate O2MAG
tools/reproduce author source
tools/reproduce author augment
tools/reproduce author prepare --products bottle grid --count 12
tools/reproduce author batch --devices cuda:0,
tools/reproduce author verify
tools/reproduce author pack
tools/reproduce author kid
tools/reproduce author classification --products bottle grid
tools/reproduce author localization --products bottle grid
```

这是缩小规模的命令。运行前注意下列条件。

- `augment` 直接运行 `img_augment.py`，默认遍历全部 15 个产品。输入为 `<mvtec>/<产品>/train/good`。查看[作者说明](https://github.com/echrao/O2MAG/issues/6#issuecomment-4272366600)。该脚本的 `SRC_BASE` 是 `./mvtec_data`，输出名是 `data_agument`，入口在隔离目录建立相应链接。按原文件名排序先写原图，再从原图有放回地抽样和增强。全局随机种子 2025 只设一次，各产品按原顺序消耗随机数。每类生成 1,000 张正常底图。注释里的 500 与实际常量不一致。
- [作者 #16](https://github.com/echrao/O2MAG/issues/16#issuecomment-6513547745) 明确以增强脚本为准。Bottle 和 Grid 走默认策略，水平、垂直、双向、不翻转的概率依次为 0.5、0.2、0.1、0.2，随后做 ±15° 内旋转，边界用 `BORDER_REFLECT_101`。Capsule 的注释与实际配置不一致，现版关闭翻转和旋转。不要用定位器的数据增强替代底图增强，见 [#15](https://github.com/echrao/O2MAG/issues/15#issuecomment-6406718131)。
- [原 README](https://github.com/echrao/O2MAG/blob/ff4d67827d6a0baf019de0d549b63f5ebf20aa61/README.md) 指定 MVTec-AD 使用 AnomalyDiffusion 掩膜，VisA 和 Real-IAD 用 SeaS。当前小实验仅覆盖 MVTec。现成库只提供目标掩膜，本实验自行生成图像。不要把作者公开的 500 组图当作论文用量，参见 [#14](https://github.com/echrao/O2MAG/issues/14#issuecomment-4514372500)。附录 C.1 描述生成 1,200 个、过滤全黑后保留 1,000 个有效掩膜。本次没有重训上游掩膜网络，无法反推其训练划分。
- `prepare` 的 12 是本次选定的每缺陷样本数。取 6 个原图编号和 6 个增强编号，从可用编号中均匀找候选。为保持配对一致，同产品各缺陷使用相同正常底图。掩膜在 256 和 512 下均须非空且非整幅覆盖。`--count` 至少 10，原因是原 KID 例程可能无放回抽 10 张。完整规模需要先配齐对应编号的有效掩膜。
- 批量入口按 [#2](https://github.com/echrao/O2MAG/issues/2#issuecomment-4131073694) 使用 `edit_anomaly_moregpu_fewshot.py`。保留原拼写 `--sourece_image_mask`。README 示例在 `--normal_path` 行少了续行符。底图目录用绝对路径，避免脚本再次拼接相对目录。单卡示例按 README 保留尾逗号 `--devices cuda:0,`。多卡可每进程分配一个 `--pair grid+glue`，每个进程只看一张卡。不同进程不要同时写同一份新向量。
- 文件 `000.png` 与目标 `0.jpg` 按整数编号配对。原 `mask_select.py` 先比较白色面积比，下限 0.7，满足条件时取 SSIM 最大者，无候选时回退到参考池内全体。原脚本 `ceil(N/3)` 与评测 `floor(N/3)` 边界不一致。为保持匹配器原样并避免参考照片进入测试，本轮先运行原版匹配器，若某编号在任一缺陷上选中边界测试图，记录该编号并整组跳过。此筛选查看了原匹配器使用的边界标注，没有按生成结果或测试分数筛图。本轮 Bottle 排除 0 个、Grid 排除 72 个候选编号，其中 71 个因 glue，1 个因 thread。这是数据适配，不能声称所有测试标注都从未被匹配器读取。
- 发布版工作进程捕获异常后仍可能更新进度。`verify` 逐项核对真实参考、标注、目标掩膜、正常底图、图像、叠加图、向量与编号，缺件即失败。预期输出为 `raw/<产品>/<缺陷>/<底图编号>_<参考编号>_triag.png`。
- U-Net 训练源码写死 `cuda:6`。不改源码时，需让它看到至少七张卡，并将要用的卡映射至逻辑 6，传 `--gpu_id 6`。测试脚本写死映射到 `cuda:0`，入口测试时仅暴露训练所用的那张卡。本地单卡或双卡可用 `CUDA_VISIBLE_DEVICES=0 tools/reproduce author localization --portable-device`，只在独立目录副本中把训练设备索引改为 0。
- 测试定位会删除当前目录下的 `result`，且 `all` 分支实际只测 Hazelnut。入口按产品新建工作目录，显式传 `--sample_name`，绝不在已有结果目录直接执行。原版命令不修改选轮规则。请保存训练与测试日志以及 `class_order.json`。

## 逐模块对照

| 环节 | 论文意图与源码实际行为 |
|---|---|
| 输入及反演 | 参考缺陷图与其真实掩膜提供外观，正常图提供结构，目标掩膜指定编辑位置。两张图分别用空提示词做 DDIM 反演。SD 1.5 冻结，512×512、FP32、50 次去噪、CFG 7.5。目标初值来自正常图反演，未使用随机初始高斯图替代。 |
| AGO，式 7–8 | 实际实现对参考图采样 VAE 后验，随机取 `t∈[1,999]` 和独立噪声，在 64×64 潜空间计算 CFG 预测噪声与注入噪声的未加权 MSE。源码虽计算 `w(t)`，损失未使用它。只让正向文本隐状态 `[1,77,768]` 接收梯度，Adam 学习率 0.003，500 步。不是微调 SD 或训练 LoRA。论文叙述提到反演噪声，优化实际不复用反演轨迹。 |
| 缓存 | [作者 #13](https://github.com/echrao/O2MAG/issues/13#issuecomment-4505167769) 说明按真实参考图复用。键为产品、缺陷和参考图编号，库内只有 Bottle 大破损 003 和 Hazelnut 裂纹 000 两个向量。批处理先复制发布库，命中直接读，缺失才优化。换底模、提示或同名图片要换工作目录，原库不校验这些字段。 |
| 三分支 | `triag/diffuser_utils.py` 每步按 `[正常, 参考, 目标]` 拼接潜变量，无条件和有条件各一份。批处理文本顺序实际为 `[缺陷, 正常, 缺陷]`，仅最后一个正向嵌入被优化向量替换。可视化脚本是 `[正常, 缺陷, 缺陷]`。保留各入口顺序，不能把字面顺序视为相同。 |
| TriAG，式 3–6 | 早期 0–4（零基）先由 `attn_batch2` 对所有自注意力层做前背景融合。`start_step=4` 处仍由前一分支优先接管。零基 5–49、层 9–15 才在解码段保留目标 Q，前景取参考 K/V，背景取正常 K/V。其他层走常规自注意力。最终按目标掩膜融合。 |
| 自注意力 DAE，式 9 | 参考前景对键的可见区域进行限制，前景温度 0.7，系数 1.1。实现对所有允许的二值前景键加同一常数，softmax 会消去一致的偏置。保留原算式，不把系数单独描述为已证实的增益。 |
| 交叉注意力 DAE，式 10–11 | 零基第 20–39 次，仅正条件目标分支、掩膜内的目标词列乘 100，再按行归一化。批处理把下划线换成空格组成提示词，却用未分词的原类名查找精确单词，`broken_large`、`broken_small`、`metal_contamination` 实际未命中。原版保留此行为，工程对照单独修正。 |
| 局部融合 | 每次去噪后 `LocalBlend` 以最近邻把目标掩膜投影到 64×64。外部按源码取 `normal_history[-1-i]`，内部保留目标。最后一次为 `history[-50]`。这和采样结束后在 RGB 上粘贴底图不同。仅保存第三分支。 |

关键文件可从固定版本直接检查。[三分支采样](https://github.com/echrao/O2MAG/blob/ff4d67827d6a0baf019de0d549b63f5ebf20aa61/triag/diffuser_utils.py#L227-L275) · [自注意力与交叉注意力](https://github.com/echrao/O2MAG/blob/ff4d67827d6a0baf019de0d549b63f5ebf20aa61/triag/mca_p2p.py#L78-L271) · [文本优化](https://github.com/echrao/O2MAG/blob/ff4d67827d6a0baf019de0d549b63f5ebf20aa61/triag/prompt_optimize.py#L95-L139) · [批处理](https://github.com/echrao/O2MAG/blob/ff4d67827d6a0baf019de0d549b63f5ebf20aa61/edit_anomaly_moregpu_fewshot.py#L125-L248)。

## 各入口单独核验

| 入口 | 实际约定 | 本机核验办法 |
|---|---|---|
| Gradio | 原 README 预估约 14 GB。回调不读取 AGO，三分支提示词相同；默认的负面提示词还含图像质量描述。 | 单独环境运行原交互界面，替换模型目录。用本机环回请求第一组示例，取回 512×512 结果后关闭服务。 |
| Notebook | 原 README 预估约 16 GB。以最近邻处理图像，目标掩膜 512 下做半径 3、一次扩张。向量仅命中才加载，未命中时不会执行 500 步。 | `tools/reproduce author notebook` 在新进程依次执行 7 个 Python 单元，只替换模型路径，校验目标嵌入与采样步数。 |
| 批处理 | 原 README 预估约 24 GB。输入图为双线性，掩膜为最近邻后阈值化。导入了 `expand_mask_tensor`，批处理没有调用。 | `tools/reproduce author batch`，按原版处理缓存、掩膜、提示和调度。额外写入的掩膜叠加图不能用作训练图。 |
| 注意力可视化 | README 要求把控制器基类切换到 `AttentionStore`，预估约 32 GB。实际可视化部分在源文件中被注释。 | `tools/reproduce author attention` 只在临时副本切换基类，启用源文件里注释的采样与记录段，调整路径和设备。诊断用的三个单提示预览各取一份反演张量，正式编辑仍为三分支。可视化入口若无缓存仅设 1 步，核验时固定用已发布的榛子缓存。 |

Gradio 5.40.0 与原环境文件固定的 huggingface-hub 0.23.4 不能同时满足。以下安装只对界面使用新的 hub，生成和训练仍留在主环境。

```bash
conda activate O2MAG
python -m venv --system-site-packages outputs/author/ui-env
outputs/author/ui-env/bin/python -m pip install -r repro/requirements-gradio.txt
outputs/author/ui-env/bin/python -m pip check
tools/reproduce author ui --smoke
```

先运行 `tools/reproduce author source`，模型路径从本地配置读取。以后用 `tools/reproduce author ui` 在回环地址打开界面。示例由 Gradio 传输，导出时可能经过界面自身的编码。不同入口的榛子图片不能视为只改变了一个因素。

注意力可视化需要 `data_agument/hazelnut/400.png` 与外部 `generated_mask/hazelnut/crack/1.jpg`。本次在 L20X 上记录 10 个交叉注意力时刻、16 层 Q/V 和三个分支各 16 张自注意力 PCA 图，显存峰值约 36.11 GiB。源码的 `target_step=30` 从 0 计数。交叉注意力时刻为 5、10、…、50，原采样中间图的实际帧号则是 6、11、…、46、50，不要错位比较。条件分支的 `crack` 词元在 32×32 位置图上，掩膜内平均权重在第 20、25、40、45 次去噪分别为 0.00230、0.08384、0.06017、0.00093。数值取自逐步存储的注意力，而非按各图单独拉伸后的显示亮度。

## 仅在独立目录核验作者的掩膜补充说明

- [作者 #10](https://github.com/echrao/O2MAG/issues/10#issuecomment-4313457144) 回答了物体位置变化时的前景相交做法。批处理没有相应分割器或调用点。提供 `<foreground>/<产品>/train/good/<编号>_mask.png` 后，会重放底图的随机变换，逐张比对底图 PNG 哈希，再对齐前景。实际使用的是本地已有前景标注，不能当作作者未发布的分割结果。
- [作者 #11](https://github.com/echrao/O2MAG/issues/11#issuecomment-4365241555) 提到细条瑕疵在注意力网格上可能消失，并回忆使用了半径 3 的扩张。这一做法能在 Notebook 找到。原批处理结果保持不变，附加检查单独执行。
- `tools/reproduce author masks --foreground "$FOREGROUND_ROOT"` 输出原掩膜、交集掩膜与扩张掩膜在 512、64、32、16、8 网格上的前景计数。后四档使用与最近邻采样相同的坐标；特定自注意力路径另有最大池化，不能把所有注意力都等同于最近邻。
- `tools/reproduce author probe` 在原版批处理和 `masks` 完成后执行。用相同底图、参考、原版向量和原版类名查找方式回放，先核对低显存路径与发布版输出，再分别改变前景交集或扩张。若 64×64 时掩膜消失，还会直接解码最后一次局部融合使用的正常潜变量。诊断数据不混入下游。可用 `--pair grid+metal_contamination` 只核验一种缺陷。

## 下游的实际口径

| 项目 | 发布代码的规则 |
|---|---|
| KID | [作者确认](https://github.com/echrao/O2MAG/issues/15#issuecomment-6357067433) 用该缺陷全部真实异常图衡量整体分布。原 `eval/compute-kid.py` 只读类别文件夹直属图像，不能把叠加图、掩膜、隐藏副本或嵌套目录混进去。每类 50 次抽样，按缺陷再按产品取均值。 |
| 分类 | [作者说明](https://github.com/echrao/O2MAG/issues/15#issuecomment-7034976186) 与公开代码均支持仅合成缺陷图微调 ResNet-34。加载器每类最多取 500 个编号，索引重复五次，批量 8，Adam 0.0001，30 轮。原代码按测试准确率最高轮存权重。测试使用相同类别目录顺序。 |
| 定位 | [作者最后复核](https://github.com/echrao/O2MAG/issues/15#issuecomment-7903036212) 确认最终代码用 `length=500`。此前 [#16](https://github.com/echrao/O2MAG/issues/16#issuecomment-7035034264) 的 1,000 和 300 轮建议不作为正式参数。每轮 500 次抽样，概率依次为正常 0.5、真实参考缺陷 0.1、合成缺陷 0.4。即便生成了每类 1,000 张，合成分支按 `idx % len(mask_paths)` 取样，默认 500 的迭代范围也不会遍历后 500 个编号。原版 U-Net 使用 softmax 后的 FocalLoss，批量 8，Adam 0.0001，200 轮，选 AUROC-I、AUROC-P、AP-P、PRO 之和最高轮。 |
| 测试 | 分类和定位都从每类真实缺陷的 `floor(N/3)` 起评测，定位另含全部正常测试图。测试选轮有乐观偏差。原脚本没有提供下游种子参数，不能把其单次成绩标成三种子结果。 |

`pack` 只做文件适配。按生成编号排序，并在清单里保留原始编号和参考号。KID 目录只链接合成 PNG；分类要求 `image/0.jpg`，定位要求 `image/000_003_triag.png`，两者用不同文件名链接同一张 PNG，不重新压缩。定位的 `mask/0.jpg` 链接到生成器实际读取的 512×512 二值掩膜的无损 PNG，避免 512 图和 256 掩膜被同一裁剪框错位裁剪。原始输入 JPEG 另行保留。评测前逐项检查文件与掩膜一致性。

## 查看本地结果

在批处理完成后运行 `tools/reproduce author review`。打开命令输出的 `index.html`，可追踪底图编号、参考图、目标掩膜、第三分支图和原生叠加图。做完 Notebook、UI、注意力或掩膜检查后再运行一次，页面会加上对应区块。画廊只链接本地实验文件，含真实数据的目录不能直接上传。重跑 Notebook 可用 `tools/reproduce author notebook --run outputs/notebook-replay` 指定新目录。

## 不用训练即可检查核心行为

```bash
CUDA_VISIBLE_DEVICES="" python -B -m unittest discover -s tests
root="$PWD"
cd outputs/author
CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PWD/source:$root" python -B -m unittest tests.test_author_contract
```

第二条从原版目录优先导入 `triag`。五项检查分别覆盖三分支顺序与 CFG/LocalBlend、早期和后期自注意力的独立矩阵计算、全部 50 步的目标词编辑范围、AGO 的损失与梯度、Notebook 掩膜扩张。它们用于查实现差异；实际生成另由原始脚本、缓存及输出回执核验。
