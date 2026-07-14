import pandas as pd
import numpy as np
import cupy as cp
import os
from tqdm import tqdm
import re

# ============================================================
# 用户可调参数区
# ============================================================
HUMANNET_FILE = r"D:\Pycharm-2024\Mighty_Dragon\dataset\pathway_humannet\HumanNet-FN.symbol.tsv"
INPUT_GMT = r"D:\Pycharm-2024\Mighty_Dragon\dataset\filter_pathway\f_pathwayDataset.gmt"
OUTPUT_GMT = r"D:\Pycharm-2024\Mighty_Dragon\dataset\expanded_pathway\expanded_pathway.gmt"

# =======  ==========
ALPHA = 0.5        # 随机游走重启概率
LAMBDA_TOP = 50    # 每条通路扩充外部基因数量
CONVERGENCE = 1e-6 # RWR 收敛阈值
NORMALIZE_LLS = True  # 是否执行 LLS
USE_GPU = True     # 是否启用 GPU
# ============================================================


# ============================================================
# Step 1: 读取 HumanNet 网络
# ============================================================
def load_humannet(file_path, normalize=True):
    """读取 HumanNet-FN 并可选归一化 LLS"""
    print("🧩 Step 1: 读取并处理 HumanNet-FN 网络 ...")
    df = pd.read_csv(file_path, sep="\t", header=None)
    df.columns = ["gene1", "gene2", "LLS"]

    if normalize:
        l_min, l_max = df["LLS"].min(), df["LLS"].max()
        df["LLS"] = (df["LLS"] - l_min) / (l_max - l_min)
        print(f"  ➜ LLS 已归一化至 [0,1] 区间 (原范围 {l_min:.3f} ~ {l_max:.3f})")
    else:
        print(f"  ⚠ 未执行 LLS 归一化 (使用原始 HumanNet 分值)")

    # 构建邻接矩阵
    genes = sorted(set(df["gene1"]) | set(df["gene2"]))
    gene_index = {g: i for i, g in enumerate(genes)}
    n = len(genes)

    # 稀疏矩阵（dense构建—>GPU矩阵）
    A = np.zeros((n, n), dtype=np.float64)
    for g1, g2, val in df.itertuples(index=False):
        i, j = gene_index[g1], gene_index[g2]
        A[i, j] = A[j, i] = val

    # 行归一化 (Ā = D^-1 * A)
    row_sum = A.sum(axis=1)
    row_sum[row_sum == 0] = 1
    A_bar = A / row_sum[:, None]
    print(f"  ➜ 网络包含 {n} 个基因, {len(df)} 条功能边.")

    if USE_GPU:
        A_bar = cp.array(A_bar, dtype=cp.float64)
        print("  🚀 矩阵已加载至 GPU (CuPy array, float64)")
    return A_bar, genes, gene_index


# ============================================================
# Step 2: 读取通路文件
# ============================================================

def load_gmt(filepath):
    """读取通路文件并标准化通路ID"""
    pathways = {}
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) < 3:
                continue

            raw_id = parts[0].strip()

            # --- 图1: KEGG ---
            # 例: http://identifiers.org/kegg.pathway/hsa00010  → hsa00010
            if "kegg.pathway" in raw_id:
                pid_match = re.search(r'(hsa\d{5})', raw_id)
                pid = pid_match.group(1) if pid_match else raw_id

            # --- 图2: PANTHER ---
            # 例: http://identifiers.org/panther.pathway/P00001  → P00001
            elif "panther.pathway" in raw_id:
                pid_match = re.search(r'(P\d{5})', raw_id)
                pid = pid_match.group(1) if pid_match else raw_id

            # --- 图3: Reactome ---
            # 例: http://identifiers.org/reactome/R-HSA-1059683  → R-HSA-1059683
            elif "reactome" in raw_id:
                pid_match = re.search(r'(R-HSA-\d+)', raw_id)
                pid = pid_match.group(1) if pid_match else raw_id

            # --- 图4: SMPDB ---
            # 例: http://identifiers.org/smpdb/SMP0000001  → SMP0000001
            elif "smpdb" in raw_id:
                pid_match = re.search(r'(SMP\d+)', raw_id)
                pid = pid_match.group(1) if pid_match else raw_id

            # --- 图5: Pathway Commons ---
            # 例: http://pathwaycommons.org/pc12/Pathway_00002881c0166e88f7672ad745773346 → Pathway_00002881c0166e88f7672ad745773346
            elif "pathwaycommons" in raw_id or "pc12" in raw_id:
                pid_match = re.search(r'(Pathway_[A-Za-z0-9]+)', raw_id)
                pid = pid_match.group(1) if pid_match else raw_id

            # --- 图6: KEGG_名称型 ---
            # 例: KEGG_GLYCOLYSIS_GLUCONEOGENESIS → GLYCOLYSIS_GLUCONEOGENESIS
            elif raw_id.startswith("KEGG_"):
                pid = raw_id.replace("KEGG_", "")

            # --- 其它情况 ---
            else:
                pid = raw_id.strip()

            genes = [x.strip() for x in parts[2:] if x.strip()]
            pathways[pid] = set(genes)

    print(f"🧩 Step 2: 已载入 {len(pathways)} 条通路（ID已标准化）")
    return pathways


# ============================================================
# Step 3: GPU随机游走函数
# ============================================================
def random_walk_expansion_gpu(gene_set, A_bar_gpu, gene_index, all_genes,
                               alpha=0.5, tol=1e-6, top_n=50):
    """GPU加速的随机游走扩展算法"""
    n = len(all_genes)
    p0 = cp.zeros(n, dtype=cp.float64)
    valid_idx = [gene_index[g] for g in gene_set if g in gene_index]
    if not valid_idx:
        return set(gene_set)

    p0[valid_idx] = 1.0 / len(valid_idx)
    p_t = p0.copy()

    # 迭代直到收敛（论文阈值1e-6）
    while True:
        p_next = (1 - alpha) * cp.dot(p_t, A_bar_gpu) + alpha * p0
        if cp.linalg.norm(p_next - p_t) < tol:
            break
        p_t = p_next

    # 选取 top_n 外部基因
    scores = cp.asnumpy(p_t)
    df = pd.Series(scores, index=all_genes)
    df = df.drop(list(gene_set))
    top_ext = df.nlargest(top_n).index.tolist()
    return set(gene_set) | set(top_ext)


# ============================================================
# Step 4: 批量执行
# ============================================================
def expand_all_pathways(pathways, A_bar, genes, gene_index,
                        alpha=0.5, top_n=50, tol=1e-6, use_gpu=True):
    """批量执行 Pathway Expansion"""
    expanded = {}
    for pid in tqdm(pathways, desc="🧬 GPU Pathway Expansion", ncols=100):
        expanded_genes = random_walk_expansion_gpu(
            pathways[pid], A_bar, gene_index, genes,
            alpha=alpha, tol=tol, top_n=top_n
        )
        expanded[pid] = expanded_genes
    return expanded


# ============================================================
# Step 5: 保存结果
# ============================================================
def save_gmt(pathways, output_path):
    """保存为 GMT 文件"""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        for pid, genes in pathways.items():
            f.write(pid + "\tna\t" + "\t".join(sorted(genes)) + "\n")
    print(f"✅ 已输出文件: {output_path} （共 {len(pathways)} 条通路）")


# ============================================================
# 主程序执行
# ============================================================
if __name__ == "__main__":
    print("\n🚀 M‑NET Pathway Expansion (GPU 版)\n")

    A_bar, all_genes, gene_index = load_humannet(HUMANNET_FILE, normalize=NORMALIZE_LLS)
    pathways = load_gmt(INPUT_GMT)
    expanded = expand_all_pathways(pathways, A_bar, all_genes, gene_index,
                                   alpha=ALPHA, top_n=LAMBDA_TOP,
                                   tol=CONVERGENCE, use_gpu=USE_GPU)
    save_gmt(expanded, OUTPUT_GMT)

    print("\n🎯 Pathway Expansion GPU 完成！（参数 α=%.2f, λ=%d, tol=%.1e, normalization=%s）"
          % (ALPHA, LAMBDA_TOP, CONVERGENCE, "ON" if NORMALIZE_LLS else "OFF"))