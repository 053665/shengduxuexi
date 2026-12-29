# 数据卡（Data Card）

本文件由 `scripts/make_provenance.py` 自动生成，配合 `data/provenance.json` 使用，用于逐文件追溯图像来源、标注方式与数据划分。

## 1. 来源

- 数据集：`Ve11ichor/fruit30`（Hugging Face Datasets）
- 主页：https://huggingface.co/datasets/Ve11ichor/fruit30
- 许可：Apache-2.0
- 原始文件数：2029，清洗后有效 2006 张（剔除完全重复 23 张）
- 多类目路径规则：`https://huggingface.co/datasets/Ve11ichor/fruit30/resolve/main/fruit30_split/{split}/{class_name}/{file_name}`

- 逐文件 URL、字节数、SHA256、同源组号、所属集合见 `data/provenance.json` 的 `files` 字段；任意一张图都可通过 `source_url` 重新下载，并用 `sha256` 核对内容是否一致。

## 2. 标注方式

- 标注类型：**目录式弱标注**，即数据集以 `类别名/文件名` 组织，文件夹名就是类别标签，未提供像素级标注框或人工二次标注；
- 类别名 → 索引映射固定写入 `data/class_map.json`，训练、评估、推理共用同一份映射；
- 人工核查：通过 `outputs/figures/fig03_class_samples.png` 对 15 类各抽查 4 张（共 60 张），未发现明显错标；
- 已知问题：数据来自网络采集，同一文件夹内可能混入同科不同品种（如 grapefruit 类含部分柚子图像），该问题是第 4.5 节误判的主要来源之一，已在报告中说明。

## 3. 划分

- 划分文件：`data/splits.csv`，SHA256 = `31dcf5731c91f3f1d82b4b48858ce2a1f74c00b3898d5f448c9f5433f4710442`
- 随机种子：42，实测比例：训练 0.5987 / 验证 0.2014 / 测试 0.1999（目标 6:2:2）
- 算法：pHash(DCT 8x8, 汉明距离<=6) 并查集聚成同源组 → 组级分层贪心分配 6:2:2（同一组只进一个集合）
- 规模：训练 1201 / 验证 404 / 测试 401（合计 2006）

复核方式（结果应与当前 `data/splits.csv` 完全一致）：

```bash
python scripts/prepare_data.py      # 重新扫描、去重并按同一 seed 划分
python scripts/audit_isolation.py   # 校验三集合不重叠、同源组不跨集合
```
