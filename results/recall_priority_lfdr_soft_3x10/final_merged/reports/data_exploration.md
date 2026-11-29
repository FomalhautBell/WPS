# 数据探索：recall 优先二分类

- 文件：`cosineSimilarity_inputMat_stationery_metabolic.csv`
- 矩阵：1011 个 RNAi 实验 × 9491 个 readout 基因。
- RNAi WBID：968 个唯一条件；重复实验列 43 个。
- 硬阳性：110,643；硬阴性：9,484,758；阳性率 1.153%。
- 数值 9 出现次数：0；据确认规则使用 `value != 0` 作为阳性，而非特别处理不存在的 9。
- 连续训练目标：Y = 1 - pmax(qvalue::lfdr(P_row), qvalue::lfdr(P_col)); P=2*(1-pnorm(abs(Z)))；每个 CV 分区独立重算。
- 分层分桶：{'zero': 604, 'low': 122, 'high': 121, 'mid': 121}；非零条件平均阳性数切点 [27.0, 186.0]。
