# O2MAG 两种掩膜的全 MVTec AD 复现实验

本轮在[两产品实验](PAIRED_500_zh.md)的基础上扩展剩余 13 个产品。每个缺陷、每个来源各保留 500 张。Bottle 和 Grid 沿用原生运行的产物与回执，其他 65 类另行生成 65,000 张图。既有结果只读。两组均由 O2MAG 编辑，Qwen 仅负责生成目标掩膜。

## 固定协议

- 正常输入为原版 `img_augment.py` 连续随机流的 000–499。先用固定的作者提交在全部 15 个产品上重放 1,000 张并核对哈希。其他主机可用 `tools/replay_paired_normals.py` 逐产品生成，必须与整批完全相同。Capsule、Pill、Toothbrush 按原版会有相同底图，允许正常图重复。
- 按文件编号排序，参考池和掩膜训练只用每个缺陷的前 `floor(n/3)` 张。真实参考、真实标注、输入权重和候选文件均记录校验和。每对共享底图、编辑种子、主机和参考候选池。面积门槛 0.7 及 SSIM 选择函数按原版运行，因此两种掩膜仍可能选中不同参考照片。真实测试标注只用于检查是否有直接复制和事后评测，不参与打分选掩膜。
- AD 组优先使用本机原始压缩包和本机已有的 256 像素 AnomalyDiffusion 图库。检查 [O2MAG 公开目标库](https://huggingface.co/datasets/ECHRAO/O2MAG/tree/08baaca97b7ab63aa5200ebb39c197454867f9ed/mvtec-generated-mask) 时发现一些大尺寸文件与留出标注相同，且反复出现。禁止直接使用这些文件。缺口可使用代码中列出的该库 256 像素候选，或同源模型补采。公开库与本机既有库的历史训练日志未全部发布，不能证明其历史训练与作者一模一样。
- 两组原始二值像素去重，去掉原分辨率或 64×64 投影退化的目标。保留所有通过输入规则的弱编辑。不扩张、平移或用后处理提高显著程度。筛选及补位不使用分类、定位或生成质量结果。
- 旧检查点可用时直接补采。缺少足量候选和可用检查点的 Screw 三类与 Transistor 弯脚使用 `tools/refit_ad_source.py`。按 AnomalyDiffusion `b85297f` 的 MVTec 入口，初始化词 crack，种子 23，学习率 0.02，批量 4，30,001 步，仅更新 16 个占位词向量。复用固定图像对应的 VAE 后验分布，每次访问重采样，不固定训练噪声和提示模板。与原训练器的执行差异包括取消激活重算、显式保存洗牌游标和随机状态，以及跳过未用于训练的日志图。
- Qwen 训练、采样配置沿用前两产品。对 Capsule、Carpet、Leather、Tile 复用已存在的共享 EMA 50N 权重、已选候选与备用池，必要时在同一权重下继续采样。其他产品使用[训练参考形状描述](../configs/mvtec_extra_mask_prompts.json)，两个模型种子 73、101 逐类各取 250 张。使用 `repeat` 训练，不使用几何增强目录。Wood 的长划痕无法产生要求数目的无损几何变体，准备输入时只生成重复视图。VAE 可逐张解码以限制峰值显存。

## 加速与复核

默认入口仍为 `native`。新增 `--engine sdpa-fp16`，用一个批次处理一对图，编辑 U-Net 用半精度与融合注意力，CLIP、AGO 权重、DDIM 反演和更新、VAE 编解码仍用 FP32。冻结的 U-Net 不更新。自注意力的前景温度和背景约束、三分支顺序、交叉注意力层内重加权、50 个采样步、CFG 7.5 和最终局部融合均保留。各类提示词仍按上游完整标签进行字面词元查找。

在扩展运行前，先在同类 GPU 上对原先 16 张固定输入独立回放。加速版对原生版本的全图平均绝对差为 0.0076，掩膜内 0.1106，最大单通道绝对差 6，尺度均为 0–255。此处给出的是先导检查。新增产品仍逐缺陷、逐来源复核编号 000。正式回放对单张全图、掩膜内平均绝对误差的容许上限分别为 0.5 和 3，绝对差第 99 百分位不超过 3。默认回放要求像素相同，只有 `paired replay compare --allow-roundoff` 才对加速结果启用误差核验。对超过界限的情况单独调查和记录。

## 评测范围

沿用作者分类 30 轮、定位 200 轮及原版测试集选轮。保存每轮日志和选中模型，在固定 ID 上重载并核对所有预测。种子 0、1、7，报告均值与样本标准差，附末轮和分类最后十轮。Toothbrush 只有一个缺陷标签，按原分类入口会得到恒为 100% 的结果，另行报告 14 个多类产品的平均分类性能。主表按产品等权、先配对后汇总，AP-P 和 PRO 保留作者不同的二值化约定。

## 全产品运行方式

环境变量约定沿用[第一轮说明](PAIRED_500_zh.md)。另设 `PILOT` 指向完整且通过核验的 Bottle 与 Grid 目录，`AD_LOCAL` 和 `AD_PUBLIC` 分别是两个已有掩膜库的根路径。每个库的相对路径为产品名、缺陷名、以数字命名的文件。必须保留归档版本及其原始索引。先准备共享掩膜模型或读取其既有存档。每套新产品的 `panel/` 来自同产品的训练掩膜，`73/` 与 `101/` 子目录分别含 `lora/`、`render/`。后续同源补采使用另一个 `render*` 子目录和新种子，不能覆盖已选候选。

在 crisp-qwen 仓库使用共享训练器。以下命令中的 `P` 为已准备好重复视图的新产品，`QWEN_INPUT` 的路径可跨机同步。对应模型是本地 Texture-Fix VAE 及 Qwen-Image-2.1。

```bash
dir="$QWEN_INPUT/$P"
for seed in 73 101; do
  python scripts/train_t2i_mask.py --panel "$dir/panel" --out "$dir/$seed/lora" \
    --arm repeat --shared --strategy ema50n --seed "$seed" --validation-steps 0
  python scripts/t2i_mask_render.py --manifest "$dir/panel/manifest.json" \
    --lora "$dir/$seed/lora" --out "$dir/$seed/render" --batch 16 --steps 40 --cfg 1 \
    --count 320 --seed $((710001 + (seed == 101) * 1000000))
done
```

在 O2MAG 仓库使用独立的 `RUN`。下列示例演示单机复算。多机时，在分发前冻结每个产品的脚本版本、输入及权重。用 `--buckets` 按底图编号模 100 分区，确保一个图对不跨主机。多个进程只能在支持文件锁的同一目录中共享相同分区。正式的旧结果不能与其他引擎续写到同一产品目录。

```bash
new=(cable capsule carpet hazelnut leather metal_nut pill screw tile toothbrush transistor wood zipper)
common=(--run "$RUN" --upstream "$AUTHOR" --mvtec "$MVTEC")
banks=(--ad-archive "$AD_ZIP" --ad-local "$AD_LOCAL" --ad-public "$AD_PUBLIC" \
       --extra "$AD_WORK/extra" --grid-models "$GRID_MODELS" \
       --grid-trials "$GRID_TRIALS" --qwen "$QWEN_INPUT")
tools/reproduce paired sources --run "$RUN" --upstream "$AUTHOR" --all-products
tools/reproduce paired study --run "$RUN" --previous "$PILOT"
tools/reproduce paired inputs "${common[@]}" "${banks[@]}" --products "${new[@]}"
tools/reproduce paired sources "${common[@]}" "${banks[@]}" --verify
tools/reproduce paired bank "${common[@]}" --model "$SD" --products "${new[@]}"
for p in "${new[@]}"; do
  args=("${common[@]}" --model "$SD" --products "$p")
  tools/reproduce paired audit inputs "${args[@]}" --engine "$ENGINE"
  tools/reproduce paired render "${args[@]}" --engine "$ENGINE" --host local
  tools/reproduce paired replay draw "${args[@]}" --index 0
  tools/reproduce paired replay compare --run "$RUN" --products "$p" --index 0 --allow-roundoff
  tools/reproduce paired audit seal --run "$RUN" --products "$p"
  tools/reproduce paired eval pack --run "$RUN" --product "$p" --kit "$RUN/kits/$p"
  tools/reproduce paired quality "${common[@]}" --products "$p"
done
tools/reproduce paired masks "${common[@]}" --foreground "$FOREGROUND"
tools/reproduce paired gallery --run "$RUN" --mvtec "$MVTEC"
```

先设置 `ENGINE`。可用 `native` 逐张复现，或先用配对输入验证 `sdpa-fp16` 与 `cache-fp16`。后者按参考照片、标注和提示分别缓存特征。作者的采样器在每一步覆盖参考隐变量，参考分支本身与当前目标无关。前五步复用参考前景注意力输出，之后只在需要注入参考的层缓存前景键和值。两种目标仍有独立的掩膜、AGO 条件和编辑轨迹。保留原生 FP32 双分支反演。主存缓存按进程限制，`O2_REFERENCE_GIB` 默认为 10。缓存未命中时重新计算，不能替换参考图。CUDA 图按阶段复用显存，约束引擎和实现文件哈希。

每个新增产品须完成 12 个独立拟合。按[第一轮的训练命令](PAIRED_500_zh.md)分别执行 `paired eval run`，同一产品的两个条件和三个种子复用相同的测试清单。原脚本固定逻辑卡 6，定位训练机需要可枚举至少七张卡，使用分配的单个 GPU UUID 做映射。真实输入、PNG 训练图和掩膜均按哈希逐项检查，测试和独立回放同样在选中权重上完成。所有结果齐全后执行 `tools/reproduce paired report --run "$RUN" --mvtec "$MVTEC"`，查看 `review/results.html` 和 `review/replay-errors.csv`。实验中可独立更新生成图检查页。

在 `review/overview.html` 可以同时浏览所有缺陷的同一编号。默认 000，不按效果挑图。勾选局部时，两个来源分别围绕各自的目标裁取显示区域；原始输出始终保持 512×512。点击图对跳转至 `index.html`，检查真实参考、目标投影和 000 号的原版回放。

### Zipper 的区域诊断

现有外部前景图可能只覆盖链齿。对于布边和布面缺陷，未与该区域相交不等于生成到了背景。可以对已锁定的 500 张正常输入做一个辅助检查。以 512 像素正常底图上灰度低于 180、210、240 的区域近似深色链齿和布带。分别统计目标完全未相交的数量、交叠像素不足目标一半的数量和每张目标的平均覆盖比例。灰度阈值仅适用于这批白底样本，不能把这些数量解释为生成失败数。本项不修改掩膜或控制评测样本。

```bash
PYTHONPATH=. python tools/zipper_placement.py --run "$RUN"
```
