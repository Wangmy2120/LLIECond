# LLECond

LLECond 是一个面向**低光图像数据集蒸馏**的可运行原型。当前重点是把真实低光数据集整理成少量、高价值的训练图片对，并支持用离线 LLM/VLM 评审信号增强选样质量。

## 1. 现在这套模型在做什么

当前实现的是一条简洁的蒸馏与训练流水线：

```text
LOLdataset.zip
    ↓
解压与扫描目录
    ↓
low / GT 图像配对
    ↓
提取统计与结构特征
    ↓
按类别聚类
    ↓
规则分数 / LLM 评审分数融合
    ↓
导出蒸馏后的 low / GT 图片对
    ↓
训练一个轻量低光恢复模型
    ↓
在 eval15 上输出 MAE / PSNR 与预测图
```

### 核心模块
- `src/llecond/dataset_scan.py`：扫描 `LOLdataset`，建立 low / high 配对
- `src/llecond/features.py`：提取亮度、清晰度、熵、边缘等特征
- `src/llecond/distill.py`：聚类、打分、选样
- `src/llecond/llm_assessment.py`：加载离线 LLM/VLM 评审缓存
- `src/llecond/training.py`：训练和评估一个轻量 RGB 仿射恢复模型
- `scripts/prepare_real_dataset.py`：准备真实数据特征
- `scripts/run_distill.py`：兼容层，保留完整 CLI
- `scripts/train_lowlight.py`：兼容层，直接从蒸馏图片目录训练
- `main.py`：统一的简化入口

## 2. 推荐的统一入口

以后优先使用 `main.py`，接口已经收敛成 5 个命令：

### 2.1 准备真实数据
```powershell
python .\main.py prepare
```

### 2.2 运行纯规则蒸馏
```powershell
python .\main.py distill
```

### 2.3 运行 LLM 增强蒸馏
```powershell
python .\main.py llm --llm-cache .\path\to\your_llm_assessment.jsonl
```

### 2.4 训练蒸馏后的轻量恢复模型
```powershell
python .\main.py train --mode rule
python .\main.py train --mode llm --llm-cache .\path\to\your_llm_assessment.jsonl
```

### 2.5 运行 demo
```powershell
python .\main.py demo
```

如果想在 demo 上同时启用 LLM 缓存：

```powershell
python .\main.py demo --llm
```

## 3. 环境配置

当前环境定义在 `environment.yml` 中，主要依赖：
- Python 3.10
- numpy
- pillow

### 创建环境
```powershell
conda env create -f .\environment.yml
```

### 激活环境
```powershell
conda activate llecond
```

### 更新环境
```powershell
conda env update -f .\environment.yml --prune
```

## 4. 最常用的实际命令

### 4.1 第一次使用
先准备真实数据：

```powershell
python .\main.py prepare
```

然后直接蒸馏：

```powershell
python .\main.py distill
```

### 4.2 指定输出目录
```powershell
python .\main.py distill --out .\outputs\selected_pairs_real
```

### 4.3 保存可选 JSON
默认只导出图片；如果你需要 JSON，再显式指定：

```powershell
python .\main.py distill --json .\outputs\selection_real.json
```

### 4.4 LLM 增强蒸馏
```powershell
python .\main.py llm --llm-cache .\path\to\your_llm_assessment.jsonl --out .\outputs\selected_pairs_real_llm
```

### 4.5 快速小预算调试
支持常用预算预设：`tiny / small / default / large`

```powershell
python .\main.py distill --budget small
python .\main.py llm --budget tiny --llm-cache .\path\to\your_llm_assessment.jsonl
```

### 4.6 蒸馏后直接训练
纯规则蒸馏训练：

```powershell
python .\main.py train --mode rule
```

LLM 增强蒸馏训练：

```powershell
python .\main.py train --mode llm --llm-cache .\path\to\your_llm_assessment.jsonl
```

Demo 训练：

```powershell
python .\main.py train --preset demo --mode rule --budget tiny
python .\main.py train --preset demo --mode llm --budget tiny
```

## 5. 真实数据和示例数据

### 真实数据结构
当前统一使用：

```text
data/
└─ LOLdataset/
   ├─ eval15/
   │  ├─ low/
   │  └─ high/
   └─ our485/
      ├─ low/
      └─ high/
```

### 示例数据
`examples/mock_manifest.json` 已经对齐到上面的 `LOLdataset` 结构，不再依赖旧占位目录。

## 6. 输出说明

### 默认蒸馏输出
默认只输出图片，不强制保存 JSON。

默认目录：

```text
outputs/selected_pairs/
├─ eval15/
│  ├─ low/
│  └─ high/
└─ our485/
   ├─ low/
   └─ high/
```

### 训练输出
训练命令会额外生成：

```text
outputs/training/
├─ rule/
│  ├─ model.json
│  ├─ metrics.json
│  ├─ summary.json
│  └─ predictions/
└─ llm/
   ├─ model.json
   ├─ metrics.json
   ├─ summary.json
   └─ predictions/
```

其中：
- `model.json`：训练得到的轻量恢复模型参数
- `metrics.json`：在 `eval15` 上的 `MAE / PSNR`
- `summary.json`：训练样本数、评估样本数、输出路径摘要
- `predictions/`：若干预测结果图

## 7. LLM 缓存格式

推荐使用 `JSONL`，按 `sample_id` 对齐：

```json
{"sample_id":"eval15_1","score_raw":0.72,"confidence":0.78,"pair_reliability":0.88,"training_utility":0.74,"semantic_complexity":0.60,"rarity_score":0.35,"semantic_scene":"eval15","degradation_tags":["noise"],"warning_flags":[],"model_name":"mock-vlm","prompt_version":"v1"}
```

当前常用字段：
- `sample_id`
- `score_raw`
- `confidence`
- `pair_reliability`
- `training_utility`
- `semantic_complexity`
- `rarity_score`
- `semantic_scene`
- `degradation_tags`
- `failure_modes`
- `warning_flags`
- `reason_short`
- `model_name`
- `prompt_version`

## 8. 兼容旧命令

如果你已经有旧脚本命令，也还能继续用：

```powershell
python .\scripts\run_distill.py --preset real
python .\scripts\run_distill.py --preset demo --mode llm
python .\scripts\run_distill.py --preset real --mode llm --llm-cache .\path\to\your_llm_assessment.jsonl
python .\scripts\run_distill.py --preset real --output .\outputs\selection_real.json
python .\scripts\train_lowlight.py --train-dir .\outputs\selected_pairs --output-dir .\outputs\training\manual
```

## 9. 测试

运行全部单元测试：

```powershell
python -m unittest discover -s .\tests -p "test_*.py"
```

## 10. 当前边界

当前仓库已经支持：
- 数据准备
- 特征提取
- 纯规则蒸馏
- LLM 增强蒸馏
- 图片导出
- 蒸馏后轻量恢复模型训练
- `eval15` 上的基础评估（MAE / PSNR）
- 单元测试

当前仓库还没有：
- 更强的深度恢复网络训练脚本
- PSNR / SSIM / LPIPS 的完整研究级评测框架
- 在线真实 LLM/VLM 调用与缓存生成脚本
