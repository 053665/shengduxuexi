# 基于卷积神经网络的水果图像分类系统

本仓库是《深度学习》课程设计（三人小组）的完整实现，包含数据采集与清洗、6:2:2 划分、预处理与数据增强、两种卷积神经网络（自建小型 CNN 与手写 ResNet18）、训练与对比实验、指标评估与误差分析、可视化、推理程序与课程设计报告生成。

- 任务：15 类水果图像分类
- 数据：2006 张有效图像（15 类，每类 120~138 张）
- 划分：训练 1201 / 验证 404 / 测试 401（6:2:2）
- 最优模型：ResNet18（ImageNet 预训练微调），**测试集准确率 88.28%，Macro-F1 0.8840**
- 运行环境：Windows 10 + Python 3.11.9 + PyTorch 2.16.0（CPU，ResNet18 单张推理 8.2 ms）
- GitHub 仓库地址：`https://github.com/<你的账号>/fruit-cnn`（提交前替换为真实地址）

---

## 1. 数据集

| 项目 | 内容 |
| --- | --- |
| 来源 | Hugging Face Datasets：`Ve11ichor/fruit30`（30 类水果图像集合） |
| 许可 | Apache-2.0（仅用于课程学习，转载需注明来源） |
| 使用类别数 | 15 类（从 30 类中选取，含易混柑橘类、苹果红绿两类等） |
| 原始文件数 | 2029 张（下载后按类别存放到 `data/raw/<类别名>/`） |
| 有效样本 | 2006 张（剔除 23 张完全重复图像，0 张损坏，0 张尺寸异常） |
| 类别清单 | apple - green、apple - red、banana、cherry、grapefruit、kiwi fruit、lemon、mango、navel orange、pear、red grape、strawberry、sugar mandarin、watermelon、white grape |

数据获取与清洗流程（详见报告第 2 章）：

1. `scripts/download_data.py` 按类下载原图，文件名保留 `原划分__原文件名` 形式，并写 `data/raw/_download_manifest.json`；
2. `scripts/prepare_data.py` 做完整性校验、SHA256 完全去重、感知哈希（pHash，汉明距离 ≤ 6）近似去重分组，按**组**做分层 6:2:2 划分，保证同一原图及其增强副本不会跨集合，最后校验泄漏并写出类别映射；
3. `scripts/analyze_data.py` 输出类别分布、尺寸分布等统计与图表。

> 数据不随仓库提交（见 `.gitignore`），按下面步骤可完整复现。

### 数据可追溯与测试集隔离

| 要求 | 落地文件 / 机制 | 复核命令 |
| --- | --- | --- |
| 图像来源可追溯 | `data/provenance.json` 逐文件记录原始 URL、来源划分、原始文件名、字节数、SHA256、同源组号与所属集合（2006 条）；`data/DATA_CARD.md` 为可读数据卡 | `python scripts/make_provenance.py` |
| 标注方式可追溯 | 目录式弱标注（文件夹名即类别）；`data/class_map.json` 固定类别→索引；数据卡记录人工抽查方式与已知标注噪声 | 对照数据卡第 2 节 |
| 数据划分可追溯 | `data/splits.csv` + 其 SHA256（当前 `31dcf573…710442`）+ 随机种子 42 + pHash 分组算法说明 | 同种子重跑 `scripts/prepare_data.py` 后比对 SHA256 |
| 测试集不参与训练与调参 | `build_dataloaders(..., splits)` 只构建被请求的集合：训练传 `("train","val")`，评估传 `("test",)`；选模只看验证集；`history.csv` 不含测试指标 | `python scripts/audit_isolation.py` → `outputs/isolation_report.json` |

隔离审计的 4 项检查（路径不重叠、同源组不跨集合、训练入口不接触测试集、选模仅依验证集）全部通过，详见报告 2.6 与 5.5 节。

## 2. 目录结构

```
fruit-cnn/
├── configs/                     # 配置文件（YAML，参数不硬编码）
│   ├── base.yaml                # 基础配置：数据、模型、训练超参
│   ├── exp_baseline_cnn.yaml    # 实验 E0：小型 CNN 基线
│   ├── exp_resnet18_pretrained.yaml  # 实验 E1：ResNet18 + ImageNet 预训练
│   ├── exp_resnet18_lr1e-3.yaml      # 实验 E2：学习率 1e-3
│   ├── exp_resnet18_scratch.yaml     # 实验 E3：ResNet18 从头训练
│   └── exp_resnet18_noaug.yaml       # 实验 E4：关闭数据增强
├── src/fruitcls/                # 可复用代码包
│   ├── config.py                # 配置加载（支持 extends 继承与命令行覆盖）
│   ├── common.py                # 随机种子、设备选择、日志、环境信息
│   ├── measure.py               # 参数量 / MACs / FLOPs 统计
│   ├── plotting.py              # 绘图风格（中文字体、统一保存）
│   ├── data/                    # clean（清洗去重）、split（划分）、transforms、dataset
│   ├── models/                  # small_cnn、resnet（手写残差网络）
│   └── engine/                  # trainer（训练）、metrics（评估指标与延迟）
├── scripts/                     # 命令行入口
│   ├── download_data.py         # 下载数据
│   ├── prepare_data.py          # 清洗 + 去重 + 划分 + 类别映射
│   ├── make_provenance.py       # 生成逐文件溯源信息与数据卡
│   ├── audit_isolation.py       # 测试集隔离审计（4 项检查）
│   ├── analyze_data.py          # 数据统计与分布图
│   ├── model_summary.py         # 逐层输出尺寸 / 参数量 / 计算量表
│   ├── train.py                 # 训练（记录日志、保存最优权重）
│   ├── evaluate.py              # 测试集评估、混淆矩阵、误差分析
│   ├── visualize.py             # 训练曲线、混淆矩阵、错误样本、置信度等图表
│   ├── compare.py               # 多实验对比表
│   ├── predict.py               # 单张/文件夹推理，Top-3 + CSV
│   ├── get_pretrained.py        # 下载 ImageNet 预训练权重
│   └── make_report.py           # Markdown 报告转 docx
├── report/                      # 课程设计报告（Markdown 与 docx）
├── requirements.txt
└── README.md
```

## 3. 环境安装

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows；Linux/macOS 用 source .venv/bin/activate
pip install -r requirements.txt
```

CUDA 环境请先按官方命令安装对应版本（例如 `pip install torch --index-url https://download.pytorch.org/whl/cu121`），程序会自动检测并使用 GPU；无 GPU 时自动回退 CPU，无需改代码。

本次实验记录的环境：

| 项目 | 版本 |
| --- | --- |
| Python | 3.11.9 |
| PyTorch | 2.16.0+cpu |
| torchvision | 0.29.2+cpu |
| CUDA | 无（`torch.cuda.is_available() == False`） |
| CPU | Intel i7-13620H（16 逻辑核） |
| 操作系统 | Windows 10 |

## 4. 复现步骤

```bash
# 1) 下载 15 类原图（约 2000 张，网络较慢时可减小 --workers）
python scripts/download_data.py

# 2) 清洗、去重、6:2:2 分组分层划分，生成 data/splits.csv 与 data/class_map.json
python scripts/prepare_data.py

# 2.1) 生成数据溯源文件（逐文件 URL/SHA256/同源组/划分）与数据卡
python scripts/make_provenance.py

# 3) 数据分析与分布图（输出 outputs/figures/fig01~fig03）
python scripts/analyze_data.py

# 4) 下载 ImageNet 预训练权重（跳过则 E1/E2/E4 无法复现）
python scripts/get_pretrained.py

# 5) 训练（5 组实验，CPU 上合计约 32 分钟）
python scripts/train.py --config configs/exp_baseline_cnn.yaml
python scripts/train.py --config configs/exp_resnet18_pretrained.yaml
python scripts/train.py --config configs/exp_resnet18_lr1e-3.yaml
python scripts/train.py --config configs/exp_resnet18_scratch.yaml
python scripts/train.py --config configs/exp_resnet18_noaug.yaml

# 6) 测试集评估（分类报告、混淆矩阵、误差分析、推理延迟）
python scripts/evaluate.py --exp-dir outputs/experiments/resnet18_noaug

# 7) 生成图表与对比表
python scripts/visualize.py --best resnet18_noaug
python scripts/compare.py
python scripts/model_summary.py --config configs/base.yaml

# 7.1) 测试集隔离审计（4 项检查，任一失败退出码非 0）
python scripts/audit_isolation.py

# 8) 推理演示
python scripts/predict.py --input data/raw/watermelon/train__1.jpg --topk 3
python scripts/predict.py --input data/raw/strawberry --output outputs/predict_strawberry.csv

# 9) 生成课程设计报告 docx
python scripts/make_report.py --input report/课程设计报告.md --output report/课程设计报告.docx
```

常用可选参数：

- `python scripts/train.py --config configs/base.yaml --override train.lr=5e-4 train.batch_size=64 --exp-name my_exp`
- `--device cpu|cuda|auto`：强制指定设备（默认 `auto` 自动探测）
- `python scripts/predict.py --checkpoint outputs/experiments/resnet18_pretrained/best.pt --input <图片或目录> --output result.csv --topk 3`

## 5. 实验结果

训练配置：输入 160×160，批大小 32，交叉熵损失，AdamW（权重衰减 1e-4），ReduceLROnPlateau（factor 0.3，patience 2），早停 patience 4，随机种子 42。

| 实验 | 模型 | 预训练 | 学习率 | 轮数(实际/上限) | 最优轮次 | 验证准确率 | 测试准确率 | Macro-F1 | 参数量 | MACs | 训练耗时 |
| --- | --- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | ---: | ---: | ---: |
| E4 resnet18_noaug | ResNet18 | 是 | 1e-4 | 11/12 | 7 | 90.10% | **88.28%** | **0.8840** | 11.18 M | 925.3 M | 396.6 s |
| E1 resnet18_pretrained | ResNet18 | 是 | 1e-4 | 12/12 | 11 | 88.86% | 88.28% | 0.8821 | 11.18 M | 925.3 M | 406.7 s |
| E2 resnet18_lr1e-3 | ResNet18 | 是 | 1e-3 | 12/12 | 11 | 84.16% | 83.54% | 0.8352 | 11.18 M | 925.3 M | 414.4 s |
| E0 baseline_cnn | 小型 CNN | 否 | 1e-3 | 25/25 | 25 | 57.92% | 57.61% | 0.5666 | 0.095 M | 258.1 M | 484.5 s |
| E3 resnet18_scratch | ResNet18 | 否 | 1e-3 | 12/12 | 11 | 50.99% | 50.87% | 0.4891 | 11.18 M | 925.3 M | 449.0 s |

结论要点：

1. 迁移学习是本次任务的决定性因素：同为 ResNet18，ImageNet 预训练比从头训练高 **37.4 个百分点**（88.28% vs 50.87%）。
2. 学习率需要匹配预训练权重：1e-3 相对 1e-4 下降 4.7 个百分点（83.54% vs 88.28%）。
3. 小样本 + 短训练预算下，关闭数据增强反而略好：测试准确率两者同为 88.28%，验证准确率 90.10% vs 88.86%，Macro-F1 0.8840 vs 0.8821。原因是所选数据本身已包含大量真实光照/背景变化，±15° 旋转、较强颜色抖动与随机裁剪叠加后收敛更慢，12 轮内未完全发挥增强的正则化作用。
4. 小模型（0.095 M 参数）在 CPU 上更快（批 32 吞吐 314.6 张/秒 vs 190.9 张/秒），但准确率低 30.7 个百分点；ResNet18 是精度与速度的折中。

各实验的分类报告、混淆矩阵、误差分析与训练日志位于 `outputs/experiments/<实验名>/`，图表位于 `outputs/figures/`，对比表为 `outputs/comparison.md`。

## 6. 推理程序

```bash
# 单张
python scripts/predict.py --input data/raw/watermelon/train__1.jpg
# train__1.jpg: watermelon（99.30%）| Top3: watermelon 99.30%，strawberry 0.34%，grapefruit 0.08%

# 整个文件夹，结果保存 CSV
python scripts/predict.py --input data/raw/strawberry --output outputs/predict_strawberry.csv
# 共 138 张，成功 138 张，失败 0 张，平均单张推理耗时 12.62 ms
```

CSV 字段：`image_path, status, predicted_class, confidence, top1_class, top1_prob, top2_class, top2_prob, top3_class, top3_prob, latency_ms, error`。

异常处理（均给出提示且不崩溃）：图像损坏（`status=failed` 并继续处理下一张）、权重文件不存在（提示检查 `--checkpoint`）、输入路径不存在、类别目录缺失（训练前显式报错）、显存不足（自动回退 CPU 或提示减小批大小）。

## 7. 提交物说明

| 提交物 | 位置 | 说明 |
| --- | --- | --- |
| 源代码 | `src/`、`scripts/`、`configs/` | 模块化组织，关键函数含类型标注与文档字符串 |
| README | `README.md` | 环境、复现命令、结果汇总 |
| 环境依赖 | `requirements.txt` | 已固定实测可用版本 |
| 最优权重 | `outputs/experiments/resnet18_noaug/best.pt`（约 43 MB） | 体积超过仓库建议限制，`.gitignore` 中排除；上传 GitHub 时请放入 **Releases** 附件，或按第 4 节命令重新训练得到 |
| 训练日志与指标 | `outputs/experiments/<实验名>/`（`train.log`、`history.csv`、`summary.json`、`classification_report.txt`、`confusion_matrix.csv`、`error_analysis.json`、`eval_summary.json`） | 逐轮损失/准确率、测试集指标与误差分析 |
| 图表 | `outputs/figures/fig01~fig10` | 10 幅图，含图题、坐标轴、图例 |
| 对比表 | `outputs/comparison.md`、`outputs/model_summary.md` | 5 组实验对比、两模型逐层维度与计算量 |
| 数据溯源 | `data/provenance.json`、`data/DATA_CARD.md` | 逐文件来源 URL 与 SHA256、标注方式说明、划分算法与种子、划分文件 SHA256 |
| 隔离审计 | `outputs/isolation_report.json` | 4 项检查全部通过的证据，可随时用 `scripts/audit_isolation.py` 重跑 |
| 课程设计报告 | `report/课程设计报告.docx`（源文件 `report/课程设计报告.md`） | 六章正文 + 参考文献 + 评分表页 |

## 8. 上传到 GitHub

`.gitignore` 已排除原始图像（`data/raw/`）、权重（`best.pt`/`last.pt`）与缓存，本地仓库已初始化并完成首次提交：

```text
commit af586d7  feat: 水果图像分类课程设计（数据可追溯 + 测试集隔离 + 5 组对比实验）
123 files changed，工作区干净，分支 main
```

剩余只需关联远端并推送（先在 GitHub 网页新建空仓库 `fruit-cnn`，Public，不勾选 Add README/.gitignore/license）：

```bash
git remote add origin https://github.com/<你的账号>/fruit-cnn.git
git push -u origin main
```

首次推送会弹出浏览器要求登录 GitHub 授权；若授权失败，可生成具备 `repo` 权限的 Personal access token，把远端写成 `https://<token>@github.com/<账号>/fruit-cnn.git` 再推送（token 属敏感信息，不要写入仓库文件）。

推送完成后，把本文件首部与报告封面表的仓库地址替换为真实链接；`best.pt` 作为 Releases 附件上传并在上面"提交物说明"中补充下载链接。

## 9. 引用与许可

- 数据集：`Ve11ichor/fruit30`，Hugging Face Datasets，Apache-2.0 License。
- ResNet：He K, Zhang X, Ren S, et al. Deep Residual Learning for Image Recognition. CVPR, 2016.
- ImageNet 预训练权重：`https://download.pytorch.org/models/resnet18-f37072fd.pth`（PyTorch 官方发布，BSD-3-Clause）。
- 本项目代码仅用于课程学习，遵守数据集许可，不用于商业用途。
