import pandas as pd

# ======== 用户修改路径区 ========
pathway_commons_file = r"D:\Pycharm-2024\Mighty_Dragon\dataset\pathway_humannet\PathwayCommons12.All.hgnc.gmt"
kegg_file = r"D:\Pycharm-2024\Mighty_Dragon\dataset\pathway_humannet\c2.cp.kegg.v7.0.symbols.gmt"
humannet_file = r"D:\Pycharm-2024\Mighty_Dragon\dataset\pathway_humannet\HumanNet-FN.symbol.tsv"
output_file = r"D:\Pycharm-2024\Mighty_Dragon\dataset\filter_pathway\f_pathwayDataset.gmt"
# =================================


# ========== 函数定义区域 ==========

def load_humannet_genes(filepath):
    """读取 HumanNet-FN 网络，返回全部基因集合"""
    df = pd.read_csv(filepath, sep="\t", header=None)
    genes = set(df[0]).union(set(df[1]))
    return genes


def load_gmt(filepath):
    """解析 GMT 文件 -> dict{通路ID: (原始行, 基因集合)}"""
    pathways = {}
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 3:
                continue
            pid = parts[0].strip()
            genes = [x.strip() for x in parts[2:] if x.strip()]
            pathways[pid] = (line.strip(), set(genes))
    return pathways


def filter_human_pathways(pathways):
    """保留人类通路：名称含 hsa/HSA 或 行内包含 organism:9606"""
    filtered = {}
    for pid, (raw_line, genes) in pathways.items():
        if ("hsa" in raw_line.lower()) or ("organism: 9606" in raw_line.lower()):
            filtered[pid] = genes
    return filtered


def compute_jaccard(set1, set2):
    """计算 Jaccard 相似度"""
    inter = len(set1 & set2)
    union = len(set1 | set2)
    return inter / union if union > 0 else 0.0


def merge_non_overlapping_pathways(pc_pathways, kegg_pathways, overlap_threshold=0.8):
    """
    在 PathwayCommons 去除高度重叠通路后，
    将 KEGG 中与 PathwayCommons 不高度重叠的通路加入。
    """
    merged = {}

    # 1️⃣ 保留 PathwayCommons 通路
    for pid, genes in pc_pathways.items():
        merged[pid] = genes if isinstance(genes, set) else genes[1]

    # 2️⃣ 添加 KEGG 通路（避免与 PC 重叠）
    for kid, kgenes_tuple in kegg_pathways.items():
        kgenes = kgenes_tuple[1] if isinstance(kgenes_tuple, tuple) else kgenes_tuple
        max_overlap = 0
        for pid, pgenes_data in pc_pathways.items():
            pgenes = pgenes_data[1] if isinstance(pgenes_data, tuple) else pgenes_data
            jaccard = compute_jaccard(kgenes, pgenes)
            if jaccard > max_overlap:
                max_overlap = jaccard
            if max_overlap >= overlap_threshold:
                break
        if max_overlap < overlap_threshold:
            merged[kid] = kgenes
    return merged


def remove_non_humannet_pathways(pathways, humannet_genes):
    """去除所有未能映射到 HumanNet-FN 中基因的通路"""
    filtered = {}
    for pid, genes in pathways.items():
        gene_set = genes[1] if isinstance(genes, tuple) else genes
        mapped = gene_set & humannet_genes
        if len(mapped) > 0:
            filtered[pid] = mapped
    return filtered


def save_gmt(pathways, output_path):
    """保存为 GMT 格式"""
    with open(output_path, "w", encoding="utf-8") as f:
        for pid, genes in pathways.items():
            gene_set = genes if isinstance(genes, set) else genes[1]
            f.write(pid + "\tna\t" + "\t".join(sorted(gene_set)) + "\n")
    print(f"✅ 已输出文件: {output_path} （共 {len(pathways)} 条通路）")


# =========== 主程序逻辑 =============
if __name__ == "__main__":

    # 1️⃣ 读取 PathwayCommons
    print("\n🧩 Step 1: 读取 PathwayCommons 数据集")
    pathways_pc_raw = load_gmt(pathway_commons_file)
    print(f"  读取 PathwayCommons 通路总数: {len(pathways_pc_raw)}")

    pathways_pc = filter_human_pathways(pathways_pc_raw)
    print(f"  ➜ 保留人类通路后: {len(pathways_pc)} 条")

    # 2️⃣ 读取 KEGG
    print("\n🧩 Step 2: 读取 KEGG 数据集")
    pathways_kegg = load_gmt(kegg_file)
    print(f"  读取 KEGG 通路总数: {len(pathways_kegg)}")

    # 3️⃣ 合并 PathwayCommons + KEGG
    print("\n🧩 Step 3: PathwayCommons 与 KEGG 合并（去除高重叠）")
    overlap_threshold = 0.8
    merged_pathways = merge_non_overlapping_pathways(pathways_pc, pathways_kegg, overlap_threshold)
    print(f"  ➜ 合并后通路总数: {len(merged_pathways)} (重叠阈值={overlap_threshold})")

    # 4️⃣ 读取 HumanNet-FN
    print("\n🧩 Step 4: 读取 HumanNet-FN 基因集合")
    humannet_genes = load_humannet_genes(humannet_file)
    print(f"  HumanNet-FN 基因数: {len(humannet_genes)}")

    # 5️⃣ 去除无法映射的通路
    print("\n🧩 Step 5: 去除无法映射到 HumanNet-FN 的通路")
    final_pathways = remove_non_humannet_pathways(merged_pathways, humannet_genes)
    print(f"  ➜ 最终保留通路数: {len(final_pathways)}")

    # 6️⃣ 输出结果
    print("\n🧩 Step 6: 输出 GMT 文件")
    save_gmt(final_pathways, output_file)