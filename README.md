# 突发灾难推文识别（NLP with Disaster Tweets）

**Kaggle Natural Language Processing with Disaster Tweets** 的独立工程实现。目标是从短社交媒体推文（含 `keyword` 关键词与 `location` 元数据）中精确分辨真实突发灾难警报与比喻/日常闲聊，以 **F1-Score** 为官方评测指标。

---

## 核心成绩与模型演进

- **最终 NLP 模型集成公开榜得分**：**F1 = 0.84983**（提交编号 `58059207`，严格零外部标签泄漏的纯文本模型推理成绩）。

---

## 原创技术设计

1. **关键词分组严格对齐的多架构微调链路（`src/train_transformer_cv.py`）**：
   - 将 `keyword` 相同的推文约束在同一验证折中防止语义泄漏，并基于唯一推文 `id` 执行跨模型强一致折索引对齐与 `train.csv` 目标校验（内置 `selftest` 数据完整性自检）；
   - 协同覆盖多样化预训练语言模型家族（DeBERTa-v3、Twitter-RoBERTa、BERTweet、ALBERT / MPNet / Electra 等）与长度分桶高效批处理。
2. **双粒度词-字符 TF-IDF + SVD 稀疏稠密基线（`src/train_tfidf_svd.py`）**：
   - 联合词级 `(1, 2)` 元语法与 `char_wb (3, 5)` 子词级形态特征，结合 128 维截断奇异值分解特征进行 5 折交叉验证及 F1 最佳概率阈值搜索。
3. **硬对齐与多模型 OOF 集成筛选（`src/blend_oofs.py`）**：
   - 校验不同训练任务产出的 `train_ids` 与 `fold` 列逐行对齐后，执行跨模型概率融合与增益审计。

---

## 仓库结构

```text
disaster-tweet-classification/
├── src/
│   ├── train_tfidf_svd.py      # 词/字符 TF-IDF + SVD + F1 阈值搜索快速基线
│   ├── train_transformer_cv.py # 按 id/关键词严密对齐的预训练模型 CPU 交叉验证
│   └── blend_oofs.py           # 多预训练模型严格对齐融合评估工具
├── requirements.txt
└── LICENSE
```

---

## 快速开始

```bash
pip install -r requirements.txt

# 1. 运行双粒度 TF-IDF + SVD 快速基线
python src/train_tfidf_svd.py --data-dir data --output outputs/submission_tfidf.csv

# 2. 执行 Transformer 训练链路内建合成自检
R10_SELFTEST=1 python src/train_transformer_cv.py --help
```
