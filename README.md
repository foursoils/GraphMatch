# GraphMatch: Graph-Augmented Cross-Attention for Hallucination Detection in Large Language Models

本项目的文件结构如下：

```text
GraphMatch/
├── ablation/                  # 消融实验代码
│   ├── injection/             # Macro-only / Micro-only 训练与推理
│   ├── ft/                    # 纯文本 LoRA 微调
│   ├── check/                 # 消融检查模型 (gnn.py, graphcheck.py)
│   └── kg/                    # 知识图谱消融主脚本
├── appendix/                  # 附录 (token 计数分析等)
├── configs/                   # 配置文件目录
│   ├── ablation.yaml
│   ├── evaluation.yaml
│   ├── graph_gen.yaml
│   ├── graph_match.yaml
│   └── hallu_detect.yaml
├── contrast_experiment/       # 对比实验代码（vLLM / API）
│   ├── detect_main.py
│   └── detect_retry.py
├── data/                      # 数据集目录 (包含各个数据集的 parquet 文件和 embeddings)
├── data_preparation/          # 数据预处理脚本
│   ├── add_id_to_mc.py
│   ├── precompute_embeddings.py
│   └── split_dataset.py
├── evaluation/                # 评估代码
│   └── evaluate.py
├── graph_generate/            # 图谱生成引擎
│   ├── extraction_main.py
│   └── retry_main.py
├── graph_match/               # GraphMatch 训练与推理 (GMN + LLM 双尺度注入)
│   ├── dataset.py
│   ├── evaluate.py
│   ├── model.py
│   └── train.py
├── models/                    # 本地模型目录 (权重文件已通过规则忽略)
├── prompts/                   # System / User 提示词模板
│   ├── ablation/
│   ├── graph_gen/
│   └── hallu_detect/
├── utils/                     # 辅助工具包 (模型调用、路径管理、提示词加载等)
├── LICENSE                    # 开源许可证
├── pip_list.txt               # 环境 pip 列表记录
└── requirements.txt           # 项目 Python 依赖项
```

## 单通路消融实验

在项目根目录执行。两个变体各自训练，再加载各自的最优检查点推理。

```bash
python -m ablation.injection.train --variant macro_only
python -m ablation.injection.evaluate --variant macro_only
python -m ablation.injection.train --variant micro_only
python -m ablation.injection.evaluate --variant micro_only
python evaluation/evaluate.py --config configs/evaluation.yaml
```

默认读取 `configs/ablation.yaml` 的 `ablation.macro_only` 或 `ablation.micro_only`。
各节按字段覆盖 `configs/graph_match.yaml` 中的 `data`、`model`、`gmn`、`lora`、`training` 和 `infer`。
例如可在对应变体的 `infer` 下设置 `gpu_ids`、`batch_size` 和 `test_limit`。
推理支持 `--dataset WiCE` 和 `--ckpt <检查点路径>`，默认加载训练目录内的 `best_model.pt` 和同级 `lora_adapter/`。

| 变体 | 保留的注入通路 | 训练目录 | 日志目录 | 预测文件 |
|---|---|---|---|---|
| macro_only | 自注意力图偏置 | models/macro_only_gemma/ | log/macro_only_gemma/ | gemma_3_4b_macro_only.parquet |
| micro_only | 节点交叉注意力 | models/micro_only_gemma/ | log/micro_only_gemma/ | gemma_3_4b_micro_only.parquet |

两者均保留 GMN、LoRA 和图级辅助损失。预测文件写入 `data/<数据集>/ablation_results/`。
默认数据集与主实验一致，其中 minicheck 使用验证集，汇总评估按 `configs/evaluation.yaml` 选择八个外部数据集。
