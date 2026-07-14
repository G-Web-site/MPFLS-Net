import os
import numpy as np
import pandas as pd

humannet_file = "D:\Thesis_Topic\BRCA_Somatic_Mutation\Dataset\primitive-biological-pathways-HumanNet\HumanNet-FN.symbol.tsv"
gmt_file = "D:\Thesis_Topic\BRCA_Somatic_Mutation\Dataset\expansion-pathway\expanded_pathway_revised.gmt"
sim_outfile = r"D:\Thesis_Topic\BRCA_Somatic_Mutation\Dataset\pathway-similarity-matrix\pathway_similarity_matrix——text.csv"


def read_gmt(gmt_path):
    pathway_dict = {}
    with open(gmt_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 3:
                continue
            pathway_id = parts[0].strip()
            genes = [x.strip() for x in parts[2:] if x.strip() != ""]
            genes = sorted(set(genes))
            if len(genes) > 0:
                pathway_dict[pathway_id] = genes
    return pathway_dict


def read_humannet_and_normalize(humannet_path):
    df = pd.read_csv(
        humannet_path,
        sep="\t",
        header=None,
        names=["gene_a", "gene_b", "lls"],
        dtype={"gene_a": str, "gene_b": str, "lls": float}
    )

    df["gene_a"] = df["gene_a"].astype(str).str.strip()
    df["gene_b"] = df["gene_b"].astype(str).str.strip()

    df = df.dropna(subset=["gene_a", "gene_b", "lls"]).copy()
    df = df[df["gene_a"] != ""]
    df = df[df["gene_b"] != ""]

    lls_min = df["lls"].min()
    lls_max = df["lls"].max()

    if lls_max - lls_min < 1e-12:
        df["lls_norm"] = 1.0
    else:
        df["lls_norm"] = (df["lls"] - lls_min) / (lls_max - lls_min)

    edge_weight = {}
    genes_in_network = set()

    for _, row in df.iterrows():
        g1 = row["gene_a"]
        g2 = row["gene_b"]
        w = float(row["lls_norm"])

        if g1 == g2:
            continue

        key = tuple(sorted((g1, g2)))
        if key not in edge_weight or w > edge_weight[key]:
            edge_weight[key] = w

        genes_in_network.add(g1)
        genes_in_network.add(g2)

    return edge_weight, genes_in_network


def gene_functional_similarity(g1, g2, edge_weight):
    if g1 == g2:
        return 1.0
    return edge_weight.get(tuple(sorted((g1, g2))), 0.0)


def gene_to_pathway_similarity(gene, pathway_genes, edge_weight):
    if len(pathway_genes) == 0:
        return 0.0
    return max(gene_functional_similarity(gene, g2, edge_weight) for g2 in pathway_genes)


def pathway_similarity_strict(genes_i, genes_j, edge_weight):
    u = len(genes_i)
    v = len(genes_j)

    if u == 0 or v == 0:
        return 0.0

    sum_i_to_j = sum(gene_to_pathway_similarity(g, genes_j, edge_weight) for g in genes_i)
    sum_j_to_i = sum(gene_to_pathway_similarity(g, genes_i, edge_weight) for g in genes_j)

    return (sum_i_to_j + sum_j_to_i) / (u + v)


def build_pathway_similarity_matrix(pathway_dict, edge_weight):
    pathway_list = list(pathway_dict.keys())
    n = len(pathway_list)
    sim_mat = np.zeros((n, n), dtype=np.float64)

    for i in range(n):
        genes_i = pathway_dict[pathway_list[i]]
        for j in range(i, n):
            genes_j = pathway_dict[pathway_list[j]]
            s = pathway_similarity_strict(genes_i, genes_j, edge_weight)
            sim_mat[i, j] = s
            sim_mat[j, i] = s

    return pathway_list, sim_mat


def main():
    os.makedirs(os.path.dirname(sim_outfile), exist_ok=True)

    print("Reading pathway GMT...")
    pathway_dict = read_gmt(gmt_file)

    print("Reading HumanNet...")
    edge_weight, genes_in_network = read_humannet_and_normalize(humannet_file)

    # 只保留至少有一个基因能映射到 HumanNet 的 pathway
    filtered_pathway_dict = {}
    for pathway_id, genes in pathway_dict.items():
        kept_genes = [g for g in genes if g in genes_in_network]
        if len(kept_genes) > 0:
            filtered_pathway_dict[pathway_id] = kept_genes

    print("Computing pathway similarity matrix...")
    pathway_list, sim_mat = build_pathway_similarity_matrix(filtered_pathway_dict, edge_weight)

    sim_df = pd.DataFrame(sim_mat, index=pathway_list, columns=pathway_list)
    sim_df.to_csv(sim_outfile, index=True, encoding="utf-8-sig")

    print("Done.")
    print(f"Saved to: {sim_outfile}")


if __name__ == "__main__":
    main()