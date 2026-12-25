# PCA K-Means Factor Selection

简体中文 | [English](README.en.md)

`skill-pca-kmeans-selection` 从训练期股票横截面构建日期等权的因子相关矩阵，将每个原始因子表示为 PCA loading embedding，再通过 K-Means 识别冗余因子簇，并选择距离各簇质心最近的原始真实因子。

## 适用边界

- 适合直接拥有股票级宽表因子值、希望根据横截面相关结构进行去冗余的任务。
- 相关矩阵、解释方差、PCA embedding、K-Means 和代表选择全部只允许使用 Train。
- 输出代表必须来自冻结 manifest，不输出主成分或合成质心作为因子。
- 该方法研究的是横截面共变结构，不直接使用未来收益，也不证明样本外有效性。

## 技术流程

```mermaid
flowchart LR
 A[冻结因子 manifest] --> B[读取 Train 股票面板]
 B --> C[逐日完整横截面审计]
 C --> D[逐日 ddof=0 标准化]
 D --> E[日期等权平均相关矩阵]
 E --> F[对称 PSD 特征分解]
 F --> G[达到目标解释方差的 loading embedding]
 G --> H[固定种子 K-Means]
 H --> I[质心最近的原始因子]
 I --> J[ranked-factor-set 与审计产物]
```

## 输入契约

输入为 CSV 或 Parquet 宽表：

| 字段 | 必需 | 含义 |
|---|---:|---|
| `date` | 是 | 训练期观测日期 |
| `ticker` | 是 | 股票或标的 ID |
| manifest 中的因子列 | 是 | 每个标的的横截面因子值 |

另需 JSON manifest，例如：

```json
{"factors": ["value", "momentum", "quality", "volatility"]}
```

约束如下：

- `(date,ticker)` 必须唯一；
- ticker 不能为空；
- manifest 因子 ID 必须唯一，且不能与保留字段冲突；
- 输入必须包含所有 manifest 因子列；
- 只读取闭区间 `[train_start, train_end]`；
- 不使用 Valid、OOS、标签或收益选择主成分数。

## 每日横截面相关矩阵

每个日期只使用所有 manifest 因子均为有限值的共同股票集合。若完整股票数小于 `min_cross_section`，或任一因子在该日为常量，则跳过整个日期并记录原因，不删除单个 manifest 因子。

对有效日期：

```text
Z[t,s,j] = (X[t,s,j] - mean_s X[t,s,j]) / std_s(X[t,s,j], ddof=0)
R_t = Z_t^T Z_t / n_t
R = mean_t R_t
```

所有有效日期等权，因此大横截面日期不会自动获得更高权重。平均相关矩阵必须：

- 所有值有限；
- 对称；
- 对角为 1；
- 在数值容差内半正定。

## PCA loading embedding

设平均相关矩阵的降序特征值和特征向量为 `lambda_k` 与 `v_k`。保留达到目标累计解释方差的最少组件数 D：

```text
sum_{k<=D} lambda_k / sum_k lambda_k >= target_variance
embedding[j,k] = v_k[j] * sqrt(lambda_k)
```

embedding 的每一行对应一个原始因子，而不是一只股票。特征向量符号通过“最大绝对 loading 为正”规则固定，从而提高跨运行数组的一致性；符号固定不改变因子间欧氏几何。

## K-Means 与代表因子

在 loading embedding 上使用：

```text
algorithm = Lloyd
n_init = 20
max_iter = 500
random_state = 用户声明种子
```

每个簇的代表为距离对应 K-Means 质心最近的原始因子。质心、特征向量和主成分仅作为诊断产物，不进入最终代表因子集。

## 关键参数

| 参数 | 含义 |
|---|---|
| `--panel` | 股票级宽表 CSV/Parquet |
| `--manifest` | 必需的冻结因子清单 |
| `--n-clusters` | 目标簇数，可重复传入 |
| `--min-cross-section` | 每日最小完整股票数，默认 20 |
| `--target-variance` | PCA 目标累计解释方差，默认 0.90 |
| `--random-state` | K-Means 复现种子 |
| `--train-start / --train-end` | 闭区间 Train 边界 |
| `--output-dir` | 空输出目录 |

多个 K 会分别输出到 `k_<K>/`，不会利用 Valid/OOS 自动挑选 K。

## 输出产物

| 产物 | 用途 |
|---|---|
| `ranked_factor_set.json` | QuantSkills 标准代表因子结果 |
| `cluster_assignments.csv` | 因子、簇、中心性和代表标记 |
| `daily_correlation.npy` | 日期等权平均相关矩阵 |
| `eigenvalues.npy` | 降序特征值 |
| `eigenvectors.npy` | 符号固定后的特征向量 |
| `cumulative_explained_variance.npy` | 累计解释方差 |
| `train_embedding.npy` | 因子 PCA loading embedding |
| `cluster_centers.npy` | K-Means 质心 |
| `daily_cross_section_audit.csv` | 每日股票数、完整行数和跳过原因 |
| `method_metadata.json` | 目标/实际解释方差、组件数和算法参数 |
| `audit_receipt.json` | 输入输出 SHA256、时间和数量审计 |
| `factor_order.json` | NPY 行列对应的稳定因子顺序 |

## 失败策略

以下情况明确失败：

- manifest 缺失、为空、重复或输入缺列；
- 出现重复 `(date,ticker)` 或空 ticker；
- 因子数或最小横截面小于 2；
- `target_variance` 不在 `(0,1]`；
- 没有任何有效日期；
- 平均相关矩阵非有限、不对称、非单位对角或明显非 PSD；
- K 超出候选数；
- 输出目录非空或位于 Skill 源目录。

## 复杂度与限制

若有效日期数为 T、每日股票数约为 S、因子数为 P：

- 完整行和标准化约为 `O(TSP)`；
- 每日相关矩阵约为 `O(TSP²)`；
- 对 P×P 相关矩阵特征分解约为 `O(P³)`；
- K-Means 成本取决于 P、组件数、K 和迭代次数。

完整行策略简单且可复现，但当多个因子缺失模式不同，可能显著减少每日股票数。日期等权也意味着小横截面日期与大横截面日期具有同等影响。

完整算法见 [算法说明](references/algorithm.md)。

## 研究披露

- 数据来源：仅使用公开、用户提供或已授权的股票因子数据，并记录来源和哈希。
- 假设：披露股票池、时间语义、完整行策略、日期等权和目标解释方差。
- 参数：保存 Train 边界、K、最小横截面、目标方差、种子和 K-Means 设置。
- 限制：披露缺失导致的样本缩减、相关结构样本依赖和未覆盖市场环境。
- 风险边界：所有产物仅用于量化研究与教育，不构成投资建议或收益保证。

## 可运行实现

```bash
python -m pip install -r requirements.txt
python scripts/run_pca_kmeans.py \
  --panel /path/to/train_panel.parquet \
  --manifest /path/to/factors.json \
  --n-clusters 20 \
  --min-cross-section 20 \
  --target-variance 0.90 \
  --output-dir /path/to/output \
  --train-start 2020-01-01 \
  --train-end 2023-12-31 \
  --random-state 7
python -m pytest -q
```

## 入口与状态

- `SKILL.md`：权威 Skill 指令和 QuantSkills frontmatter。
- `references/algorithm.md`：每日相关、PCA loading、代表映射与复杂度。
- `references/protocol.md`：时间边界、输入审计和输出验收。
- Catalog：`02.factor-selection`
- Workflow：`factor-screening`
- Validation：`runnable`
- License：`GPL-3.0-only`

