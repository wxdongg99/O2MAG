# Bottle 与 Grid 的 O2MAG 配对实验

本轮首先核对两个产品的完整生成链。每种缺陷每组 500 张，Bottle 三种、Grid 五种，共 4,000 对、8,000 张新生成的 512×512 RGB 图。其余 13 个产品尚未纳入。这里只改变外部目标掩膜的来源。两个条件都由 O2MAG 编辑正常图，Qwen 没有参与 RGB 图像的扩散采样。

| 产品 | 缺陷 | 真实参考 | 分类用真实缺陷 | 定位另加正常图 | 每组生成图 |
|---|---|---:|---:|---:|---:|
| Bottle | broken_large、broken_small、contamination | 20 | 43 | 20 | 1,500 |
| Grid | bent、broken、glue、metal_contamination、thread | 17 | 40 | 21 | 2,500 |

[查看本轮实测结果和逐种子表格](../results/paired_500/README.md)。本机离线页面位于本轮输出目录的 `review/results.html` 和 `review/index.html`。

## 对原版的约束

- [论文附录 C.1](https://arxiv.org/html/2603.18093v2#A3.SS1.p1) 描述了 1,200 个候选去空后保留 1,000 个目标。[作者批处理](https://github.com/echrao/O2MAG/blob/ff4d67827d6a0baf019de0d549b63f5ebf20aa61/edit_anomaly_moregpu_fewshot.py) 接收外部掩膜。此处的 500 是本轮基线预算。不能把这两类的指标当作论文全量复现。
- 来源固定在 `ff4d67827d6a0baf019de0d549b63f5ebf20aa61`。参考[作者运行说明与逐项对照](AUTHOR_PROTOCOL_zh.md)，包括作者对底图、训练数量、向量复用和下游指标的澄清。采样使用该版本导出的原始 TriAG、DAE、DDIM、LocalBlend 和标准 SD 1.5。潜空间 64×64，50 步，CFG 7.5，FP32。保留原批处理的三提示词顺序与带下划线的类名匹配行为。`broken_large`、`broken_small`、`metal_contamination` 的交叉注意力词元强化没有命中。Notebook 的扩张和工程试验中的分词修正均未使用。
- 正常图取作者完整增强序列中的 000–499，所有缺陷复用本产品的逐张底图。按产品、缺陷、编号确定编辑种子。初始潜变量来自正常图的空提示 DDIM 反演。两组共用底图、种子和 AGO 库，每一对在同一台机器计算。
- 输入边界单独做了适配。原版参考匹配按 `ceil(N/3)` 截断，下游按 `floor(N/3)` 留出。这里按真实文件编号取前 `floor(N/3)`，只把这些标注放入原版匹配器的临时目录。面积下限 0.7，无候选时回退到支持池全体，再以 SSIM 匹配。目标不同可能改变匹配到的参考和向量。4,000 对中 879 对匹配到同一参考，其中 Bottle 210 对、Grid 669 对。因此这是替换掩膜来源在整条管线的效果。
- 作者原库提供 Bottle 大破损 003 的向量，其余 36 张训练参考各独立优化一次。种子由 2025 和参考键生成。AGO 仅优化正向文本嵌入，Adam、学习率 0.003、500 步，使用原 `train_step`，逐步重新编码和采样。结果按参考键保存，两组只读。
- 为避免每张图重复装载模型，批量脚本缓存冻结管线和反演轨迹，每张编辑后恢复注意力钩子。未改动的 `run_one_task` 在相同输入、相同向量下重跑了两个条件所有缺陷的 000 号。L20X 上 16/16 张的 PNG 字节完全相同，最大通道绝对差为 0。这是抽查范围。每张正式图另有输入、权重、输出校验和与 50 步 × 32 注意力层记录。

## 掩膜来源和补齐

每个来源独立按原次序取样。原 256×256 掩膜与进入 LocalBlend 的 64×64 投影都必须有前景和背景。按原二值像素去重，保留原图编号，先用同源剩余候选补缺。只要 64 网格上有前景就允许保留，包括单格。两个不同目标在 64 网格上可能投影成同一形状，统计此现象，不按投影的重复或生图观感再筛选。没有扩张、平移、裁掉掩膜或按输出选图。PNG/JPEG 均按原字节保存。

| 目标库 | 本轮来源 |
|---|---|
| `ad` | AnomalyDiffusion 原始 `generated_mask.zip`，SHA-256 为 `f7347ca54bc0db1a8954543901313bf6900a5414a3e4d5b6ee391a0a7e0b1fb3`。排除本机后处理目录。3,926 张来自压缩包，Grid 金属污染、断裂、胶渍分别用同模型补入 69、3、2 张。原始金属污染 504 张中 71 张投影消失，另有 2 张二值像素重复。外部归档与论文作者当年的文件是否逐字节相同、历史训练实际读取过哪些文件无法由本轮证明。 |
| `qwen` | 每个产品一个共享 T2I LoRA，使用 Texture-Fix VAE 和 0.99 EMA。按训练支持掩膜的去重张数 N 乘 50，再四舍五入到百步。Grid 复用之前 N=17、900 步的两份模型与候选，Bottle 没有旧权重，按同一规则用 N=20 重新训练至 1,000 步。每种缺陷交替使用模型种子 73 和 101，各 250 张。Bottle 的形状描述来自训练支持图，见[提示词](../configs/bottle_mask_prompts.json)。 |

AnomalyDiffusion 补采使用 `b85297f333ebfc59b3863338445b81363efb9761` 对应源树的 `generate_mask.py` 与该缺陷的 `embeddings.pt`。在外部环境内准备 `$AD_WORK/source`，包含 `ldm`、`configs`、`utils.py`、`generate_mask.py`、模型目录 `models/ldm/text2img-large/model.ckpt` 和 `logs/mask-checkpoints/grid-*/checkpoints/embeddings.pt`。将原提交号写入 `$AD_WORK/commit`。本轮副本只去掉未用的 PSP 导入，并把不兼容的 `PIL.Image.LINEAR` 改为 `BILINEAR`。`tools/refill_ad_masks.py` 整理了此次补采的调用方式，按固定顺序和种子产生带来源记录的额外候选。使用原始 batch 8、100 步 DDIM、通道均值大于 0.8 和原 `check_mask`。运行时传 `--work "$AD_WORK" --mvtec "$MVTEC"`。复用已有来源时无需再次生成。

Qwen 代码使用 `77db0b56d347b355a3d00a0d6512ba34c9b9bc46`。在 crisp-qwen 环境运行下面的 Bottle 步骤。`O2MAG` 指本仓库绝对路径，`QWEN_INPUT` 指私有的输入归档目录。原始路径和模型均需在本地配置。

```bash
python scripts/t2i_mask_data.py --root "$MVTEC" --categories bottle \
  --out "$QWEN_INPUT/bottle" --descriptions "$O2MAG/configs/bottle_mask_prompts.json" --seed 23
for seed in 73 101; do
  python scripts/train_t2i_mask.py --panel "$QWEN_INPUT/bottle" --out "$QWEN_INPUT/$seed/lora" \
    --arm repeat --shared --strategy ema50n --seed "$seed" --validation-steps 0
  python scripts/t2i_mask_render.py --manifest "$QWEN_INPUT/bottle/manifest.json" \
    --lora "$QWEN_INPUT/$seed/lora" --out "$QWEN_INPUT/$seed/render" \
    --count 352 --seed $((710001 + (seed == 101) * 1000000)) --batch 16 --steps 40 --cfg 1
done
```

## 从归档复算

在本仓库根目录运行。`tools/reproduce paired --help` 列出子命令。指定 O2MAG 环境的 Python，在新输出目录工作。保留所有输入文件和权重。所有命令都使用本地已有数据，不下载模型。

- `AUTHOR` 指 `tools/reproduce author source` 和 `author augment` 产生的目录。需保留 `source/` 与 `aug/data_agument/`；`SD` 是本地标准 SD 1.5，`MVTEC` 是 MVTec AD 根目录。`RUN` 是本轮私有目录。不要把旧小实验的图片混入。
- `AD_ZIP`、`AD_WORK` 和 `QWEN_INPUT` 对应上文的来源。`GRID_MODELS` 要含 `grid/{73,101}/inputs/manifest.json` 及同级的 `lora/`。`GRID_TRIALS` 为共享 EMA 50N 的 `trials/S`，含 `ema50-<seed>-*/job.json`、`masks/chosen.json` 及候选图。严格复算依赖私有的历史归档。缺文件时不自动切换到别的模型。
- `FOREGROUND` 为本机额外准备的 `<产品>/train/good/NNN_mask.png`，只作事后检查。没有该库可以省去 `--foreground`。不对目标做交集。

```bash
mkdir -p "$RUN"
common=(--run "$RUN" --upstream "$AUTHOR" --mvtec "$MVTEC")
banks=(--ad-archive "$AD_ZIP" --extra "$AD_WORK/extra" \
       --grid-models "$GRID_MODELS" --grid-trials "$GRID_TRIALS" --qwen "$QWEN_INPUT")
tools/reproduce paired sources --run "$RUN" --upstream "$AUTHOR"
tools/reproduce paired inputs "${common[@]}" "${banks[@]}" --workers 12
tools/reproduce paired sources "${common[@]}" "${banks[@]}" --verify
tools/reproduce paired bank "${common[@]}" --model "$SD"
tools/reproduce paired audit inputs "${common[@]}" --model "$SD"
tools/reproduce paired masks "${common[@]}" --foreground "$FOREGROUND"
tools/reproduce paired render "${common[@]}" --model "$SD" --host local
tools/reproduce paired audit seal --run "$RUN"
tools/reproduce paired replay draw "${common[@]}" --model "$SD" --index 0
tools/reproduce paired replay compare --run "$RUN" --index 0
tools/reproduce paired quality "${common[@]}"
tools/reproduce paired gallery --run "$RUN" --mvtec "$MVTEC"
```

单机多卡可以通过 `CUDA_VISIBLE_DEVICES` 给每个进程指定一张卡。`bank` 和 `render` 用文件锁协调。单机重复启动同样的命令可以补缺。跨机器需按 `--buckets` 分配互斥的 `编号 % 100`，每一对都在同一机器完成。合并时先检查文件哈希和来源。输入齐全后再执行 `audit seal`，它会拒绝缺图、错配、变更过的回执、同类重复 RGB、意外文件和错误的训练参考。重放时选择与正式编号相同的 GPU 型号，原作者入口单独预留至少 27,000 MiB 空闲显存。

## 下游与结果目录

```bash
product=bottle
kit="$RUN/kits/$product"
tools/reproduce paired eval pack --run "$RUN" --product "$product" --kit "$kit"
export CUDA_VISIBLE_DEVICES=$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)
for task in classification localization; do
  for seed in 0 1 7; do
    for arm in ad qwen; do
      tools/reproduce paired eval run --kit "$kit" --mvtec "$MVTEC" --upstream "$AUTHOR" \
        --arm "$arm" --task "$task" --seed "$seed" \
        --out "$RUN/evaluation/$product/$task/$arm/$seed"
    done
  done
done
```

对 Grid 重复同样步骤。`eval pack` 使用硬链接，`kit` 与本轮输出需在同一文件系统上。之后可整体复制到评测机，保留相对软链接。依赖本地已校验的 ResNet-34、Inception 和 VGG 权重。分类与定位脚本使用作者原始入口，外层控制随机种子、目录顺序与工作目录。定位训练有写死的 `cuda:6`，需要能看到至少七张 GPU 的主机，封装将选中的物理卡映射到逻辑 6，测试时映射到 0。每次启动必须使用新输出目录。临时目录要支持 Unix socket，以便 PyTorch 使用多进程数据加载。

- `dataset/{ad,qwen}/产品/缺陷/{image,mask,ori}/NNN.png` 为验收通过的配套视图。`ad` 是本轮 O2MAG 基线。`ori` 为按原函数缩放后取整供查看的底图。模型读取 `normal/` 下的原始分辨率 PNG。`generated/`、`binary/`、`normal512/` 是视图所指的真实文件，搬迁时一起保留或解引用复制。
- `review/index.html` 可直接离线打开，只展示已核验的完整对。内外改变量与最后一次 LocalBlend 使用的正常反演潜变量单独解码相比。局部视图取最大连通域周围，完整图仍保留其他区域。可勾选“显示 64×64 融合网格”对照 LocalBlend 实际取到的格子。网格覆盖率为前景格映射回原图后，覆盖的原目标前景像素比例，分母是原目标面积。
- 分类用每种 500 张合成图，按原脚本索引重复 5 倍，ResNet-34 训练 30 轮。定位每轮 500 次抽样，正常、训练参考与合成的概率依次为 50%、10%、40%，U-Net 训练 200 轮。两者批量均为 8，Adam 学习率 0.0001。分类按测试准确率最高轮，定位按 AUROC-I、AUROC-P、AP-P、PRO 之和最高轮。三种子均值和样本标准差表示下游训练波动。**同一测试集参与选轮，峰值存在乐观偏差**，同时记录末轮和逐轮曲线。固定权重经原测试脚本和独立预测回放双重核验。
- KID 使用作者 Inception 和 50 次子采样，另算全组合无偏估计。主口径使用全体真实缺陷图，留出真图单列。无偏估计可能略小于零。IC-LPIPS 在生成的 RGB 图上计算，使用 VGG，将图片分到最近训练参考簇，每簇最多抽 50 张，最后对非单例簇等权平均。与原论文未发布的计算程序无法逐行核对。额外给出未编辑正常底图对照和全簇成对均值。为保证矩阵法和直接 LPIPS 计算一致，仅 VGG 关闭 TF32。
- 掩膜面积距离是两组面积百分比分布的一维 Wasserstein 距离。形状诊断去掉外部空白，将长边归一到 256，保持朝向、比例，居中后计算与同类真实留出掩膜的最大 IoU。仅用于事后统计，不回写采样或选择。

## 汇总和阅读

两个产品的 24 项训练、原脚本测试和独立回放全部结束后，在主机按相同目录结构合并 `kits/`、`evaluation/` 和 `quality/`。若使用跨机训练，须保留 `selected.npz`、脚本日志、定位测试输出、所选权重和 `verified.json`。

```bash
tools/reproduce paired report --run "$RUN" --mvtec "$MVTEC"
```

`review/results.html` 在本机打开即可。总分先在每个种子内对产品等权平均，再报告三个种子的均值和样本标准差。配对差也是先求各自同种子差值。`review/index.html` 保留所有已通过检查的图对。真实图页可按相同测试编号查看两个来源的逐种子分类预测和定位热图。均值热图使用固定的 0–1 色阶，评测仍对每个模型单独进行。

| 输出 | 内容 |
|---|---|
| `per-seed.csv` | 12 行产品、来源和种子组合，含两项任务的选轮、峰值和末轮 |
| `per-label-per-seed.csv` | 逐缺陷分类召回率和分组定位指标，定位分组中加入该产品全部正常测试图 |
| `generated.csv` | 8,000 张图的相对路径、图对编号、编辑种子和局部改动 |
| `confusion.csv` | 每个种子的缺陷类别混淆矩阵，行是真实类别，列是预测类别 |
| `holdout.csv` | 124 张真实测试图的下游预测，正常图不参加缺陷分类 |
| `summary.json` | 通过回放核验的汇总和输入来源校验信息 |

真实样本、模型文件、包含本地路径的训练回执和逐图输出应保留在私有实验目录。请在仓库根目录执行下面的 CPU 回归。

```bash
CUDA_VISIBLE_DEVICES="" python -BO -m unittest discover -s tests
```
