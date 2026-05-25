# Normalized Correction 在 LLaMA 135M 上的有效性验证

本文档记录了将 Normalized Correction (NC) 应用于 Muon 优化器（即 MuonNC）并在 LLaMA 135M 模型上进行的预训练对比实验。结果表明，加入 NC 后能进一步降低模型的验证集 Perplexity。

## 实验背景与贡献

根据 [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt) 社区的最新探讨，Normalized Correction 可作为 Newton-Schulz 正交化算法的前置处理步骤。为了验证其广泛有效性，我们完整实现了带有 NC 的 Muon 变体，并提供 LLaMA 135M 规模下的实证数据，希望作为在其他模型结构和更大参数规模上的实验见证，贡献给该特性的相关研究。

## 实验配置

本次实验严格对齐了原始 `Muon` 135M 预训练脚本，唯一变量为替换了优化器并启用 NC。

- **模型规模**: LLaMA 135M
- **评测设备**: 2 x GPU (DDP)
- **优化器对照**: `Muon` vs `MuonNC`
- **MuonNC NC Steps**: 5
- **全局批大小 (Total Batch Size)**: 512
- **单卡批大小 (Batch Size per rank)**: 128
- **Warmup Steps**: 2000
- **矩阵参数学习率 (lr_matrix)**: 0.01
- **向量参数学习率 (lr_adam)**: 0.001
- **Weight Decay**: 0.1
- **总训练步数**: 20,000 steps

运行所用命令参考：

```bash
PYTHON_BIN=/home/huiwei/miniconda3/envs/Lrp/bin/python ./scripts/train_universal.sh \
  --model_size 135m \
  --optimizer muonNC \
  --num_gpus 2 \
  --lr_matrix 0.01 \
  --lr_adam 0.001 \
  --num_steps 20000 \
  --batch_size 128 \
  --total_batch_size 512 \
  --warmup_steps 2000 \
  --weight_decay 0.1 \
  --save_every 10000 \
  --eval_every 1000
```

## 实验结果

训练期间每 1000 steps 在验证集上进行一次 Perplexity 评估。下图绘制了前 20,000 steps 的收敛轨迹：

![LLaMA 135M validation perplexity](figures/muonNC_135m_perplexity.png)
*（原始数据备份详见：[muonNC_135m_results.csv](muonNC_135m_results.csv)）*

### 结果解读

从验证集 Perplexity （**越低越好**）的曲线可以十分直观地观察到：

1. **收敛速度与稳定性**：MuonNC 在整个 20,000 steps 的周期内均展现出不仅不劣于、甚至在绝大部分区间优于基线 Muon 的收敛趋势。
2. **最终性能优势**：在 20,000 steps 结束时：
   - Muon 最终 Perplexity: **23.17**
   - MuonNC 最终 Perplexity: **22.99**
3. **训练加速效应 (Speedup)**：若以基线 Muon 在 20,000 steps 达到的最终性能 (23.17) 为目标横切考察，MuonNC 仅需约 **16,620 steps** 即可达到同等水平，折算相当于 **~1.20x 的训练加速**。

**结论**：在 LLaMA 135M 架构和相同的超参数配置下，Normalized Correction 的引入带来了约 **-0.18** 的有效 Perplexity 降低，获得了切实的性能提升并展现出了约 1.20x 的训练加速效应。本实验充分印证了 Normalized Correction 在 modded-nanogpt 之外的模型与框架中依然具备优异的泛化性和有效性。
