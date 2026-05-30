# 多变量时间序列预测 — 项目说明

## 任务概述
- 输入: 96 个历史时间步, 100 维特征
- 输出: 预测未来 {96, 192, 336, 720} 个时间步
- 评价: 4 个长度 MSE 的平均

## 目录结构
```
TimeSeriesDataset/
├── train/train.csv              # 训练数据 20000 x 100
├── test_demo/                   # 测试样例与评估脚本
│   ├── hist_96.npy              # 演示输入（5 x 96 x 100），现场会替换为 250 x 96 x 100
│   ├── pred_{96,192,336,720}.npy  # 演示输出形状参考
│   └── eval.ipynb
├── src/
│   ├── models.py                # PatchTST / DLinear / iTransformer + RevIN
│   ├── dataset.py               # 滑窗 Dataset
│   ├── train.py                 # 训练入口
│   ├── predict.py               # 推理入口
│   └── explore.py               # 数据探索
├── checkpoints/                 # 训练后保存模型权重
│   └── train_summary.json
├── pred_{96,192,336,720}.npy    # 最终提交结果
└── design_report.md             # 一页设计说明
```

## 环境
- Python 3.x + PyTorch ≥ 2.0 + CUDA
- 实测环境: `conda env d2l`, PyTorch 2.9 + CUDA 12.6, RTX 4060 Laptop

## 复现流程

```powershell
# 1) 训练所有模型 (约 1 小时)
conda activate d2l
python -u src/train.py `
  --models itransformer dlinear patchtst `
  --horizons 96 192 336 720 `
  --epochs 30 --patience 6 --batch_size 128 --lr 5e-4 --seed 42

# 2) 生成预测文件 (现场用真实 hist_96.npy 替换 test_demo/hist_96.npy)
python -u src/predict.py `
  --hist test_demo/hist_96.npy `
  --ckpt_dir checkpoints `
  --summary checkpoints/train_summary.json `
  --out_dir . `
  --ensemble_topk 3 --clip01
```

输出: `pred_96.npy`、`pred_192.npy`、`pred_336.npy`、`pred_720.npy`，
dtype = float32，shape = `(N, L, 100)`，N 取决于输入 `hist` 的 batch 数。

## 关键设计
1. **三种互补模型 + 集成**:
   - **PatchTST** —— Patch 划分 + 通道独立 Transformer，捕捉局部 + 长程模式
   - **iTransformer** —— 通道作为 token 的 Transformer，捕捉跨变量依赖
   - **DLinear** —— 序列分解 + 线性投影，长程基线，难被超越
2. **RevIN（可逆实例归一化）**: 模型输入前按样本去均值/方差，输出后还原；
   显著缓解分布漂移。
3. **每个预测长度独立训练**: 模型可对各自时间尺度作针对性优化。
4. **加权集成**: 推理时按各模型验证集 MSE 的倒数加权平均。
5. **预测裁剪到 [0,1]**: 训练数据已归一化到该区间，对预测做 clamp 提升 MSE。

## 评分对齐
- 15 分 / 正常运行: 见 `src/predict.py`，提供 4 个 `pred_*.npy`
- 13 分 / 平均 MSE < 0.02: 单 DLinear 即可达成（验证集 MSE ~0.005）
- 12 分 / 设计 + 可读代码: 见 `design_report.md`，代码已模块化
- +5 / +10 分 / 平均 MSE < 0.01 / < 0.005: 集成 3 模型 + RevIN 目标
