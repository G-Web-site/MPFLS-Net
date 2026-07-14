"""
Step 6 revised:
HumanNet-based biological pathway similarity matrix
+ mutation-pattern-aware pathway similarity reweighting.

新增功能：
1. 保留原始 HumanNet + GMT 的生物通路相似度矩阵 S_bio 计算逻辑；
2. 新增根据患者体细胞突变矩阵计算通路突变模式相似度矩阵 S_mut；
3. 按多个 lambda 一次性输出融合矩阵：
       S_final = lambda * S_bio + (1 - lambda) * S_mut
4. 输出可复现配置、通路突变活性摘要、lambda 矩阵清单。

注意：
- 本版本的 S_mut 不使用临床标签，仅使用患者-基因突变矩阵，因此属于无监督队列突变模式信息。
- 若后续要加入标签判别因子，建议每折仅用训练集计算，避免标签泄漏。
"""

import os
import json
from typing import Dict, Iterable, List, Set, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm


# ============================================================
# User-adjustable paths
# ============================================================
HUMANNET_FILE = r"D:\Thesis_Topic\BRCA_Somatic_Mutation\Dataset\primitive-biological-pathways-HumanNet\HumanNet-FN.symbol.tsv"
GMT_FILE = r"D:\Thesis_Topic\BRCA_Somatic_Mutation\Dataset\expansion-pathway\expanded_pathway_revised.gmt"

# 患者-基因突变矩阵。
# 支持第一列名为 PATIENT_ID 或 Matched_Norm_Sample_Barcode。
MUTATION_FILE = r"D:\Thesis_Topic\BRCA_Somatic_Mutation\Dataset\patient-mutation-matrix\patient_gene_mutation_matrix.csv"

# 输出目录。
OUTPUT_DIR = r"D:\Thesis_Topic\BRCA_Somatic_Mutation\Dataset\mutation-pattern-aware-pathway-similarity"

# 原始生物通路相似度矩阵输出。
BIO_SIM_OUTFILE = os.path.join(OUTPUT_DIR, "pathway_similarity_matrix_bio_humannet.csv")

# 突变模式通路相似度矩阵输出。
MUT_SIM_OUTFILE = os.path.join(OUTPUT_DIR, "pathway_similarity_matrix_mutation_pattern.csv")

# GMT 与 HumanNet 映射日志。
MAPPING_LOG_OUTFILE = os.path.join(OUTPUT_DIR, "pathway_similarity_mapping_log.csv")

# 通路突变活性摘要。
MUTATION_ACTIVITY_SUMMARY_OUTFILE = os.path.join(OUTPUT_DIR, "pathway_mutation_activity_summary.csv")

# lambda 融合矩阵输出目录。
LAMBDA_MATRIX_DIR = os.path.join(OUTPUT_DIR, "λ_fused_matrices")

# 一次性输出 lambda=0.0 到 1.0 的全部矩阵。
# lambda=1.0 表示完全使用 S_bio；
# lambda=0.0 表示完全使用 S_mut。
LAMBDA_LIST = [round(x, 1) for x in np.arange(0.0, 1.0 + 1e-9, 0.1)]

# 通路突变活性定义：
#   count_ratio: 患者在该通路中突变基因数 / 该通路中可用于突变矩阵的基因数
# 当前建议使用 count_ratio，稳定且可解释。
PATHWAY_ACTIVITY_MODE = "count_ratio"

# S_mut 相似度计算方式。
# 当前支持 cosine。
MUTATION_PATTERN_SIMILARITY = "cosine"

# 输出浮点精度。
OUTPUT_FLOAT_FORMAT = "%.8g"
# ============================================================


# ============================================================
# Basic I/O
# ============================================================
def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def lambda_to_tag(lam: float) -> str:
    """Convert 0.7 -> 0_7 for safe file names."""
    return f"{lam:.1f}".replace(".", "_")


def read_gmt(gmt_path: str) -> Dict[str, List[str]]:
    """
    Read GMT pathway file.

    Duplicate pathway IDs are merged rather than overwritten.
    """
    pathway_dict: Dict[str, Set[str]] = {}
    duplicated_ids = 0
    original_records = 0

    with open(gmt_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue

            original_records += 1
            pathway_id = parts[0].strip()
            genes = {x.strip() for x in parts[2:] if x.strip()}
            if not pathway_id or not genes:
                continue

            if pathway_id in pathway_dict:
                duplicated_ids += 1
                pathway_dict[pathway_id].update(genes)
            else:
                pathway_dict[pathway_id] = set(genes)

    print(f"Loaded {len(pathway_dict)} pathways from {original_records} GMT records.")
    if duplicated_ids > 0:
        print(f"Merged {duplicated_ids} duplicated pathway IDs in GMT.")

    return {pid: sorted(genes) for pid, genes in pathway_dict.items() if genes}


def read_mutation_matrix(mutation_path: str) -> pd.DataFrame:
    """
    Read patient-gene mutation matrix.

    Supported first column names:
        - PATIENT_ID
        - Matched_Norm_Sample_Barcode
        - or any first column will be treated as patient ID.

    Values are converted to binary mutation indicators:
        > 0 -> 1
        otherwise -> 0
    """
    df = pd.read_csv(mutation_path)

    if df.shape[1] < 2:
        raise RuntimeError(f"Mutation matrix must contain patient column and gene columns: {mutation_path}")

    first_col = df.columns[0]
    if first_col != "PATIENT_ID":
        df = df.rename(columns={first_col: "PATIENT_ID"})

    df["PATIENT_ID"] = df["PATIENT_ID"].astype(str).str.strip()
    df = df[df["PATIENT_ID"] != ""].copy()
    df = df.drop_duplicates(subset=["PATIENT_ID"], keep="first")
    df = df.set_index("PATIENT_ID")

    # Clean gene columns and remove duplicate gene columns.
    df.columns = [str(c).strip() for c in df.columns]
    df = df.loc[:, ~pd.Index(df.columns).duplicated(keep="first")].copy()

    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)

    df = (df > 0).astype(np.uint8)
    print(f"Loaded mutation matrix: patients={df.shape[0]}, genes={df.shape[1]}")
    return df


# ============================================================
# HumanNet-based biological pathway similarity S_bio
# ============================================================
def read_humannet_and_normalize(
    humannet_path: str,
) -> Tuple[Dict[Tuple[str, str], float], Set[str]]:
    """
    Read HumanNet and return normalized LLS edge weights.

    LLS normalization follows the paper's pathway similarity calculation:
    LLS_norm = (LLS - LLS_min) / (LLS_max - LLS_min).
    """
    df = pd.read_csv(
        humannet_path,
        sep="\t",
        header=None,
        names=["gene_a", "gene_b", "lls"],
        dtype={"gene_a": str, "gene_b": str, "lls": float},
    )

    df["gene_a"] = df["gene_a"].astype(str).str.strip()
    df["gene_b"] = df["gene_b"].astype(str).str.strip()
    df = df.dropna(subset=["gene_a", "gene_b", "lls"]).copy()
    df = df[(df["gene_a"] != "") & (df["gene_b"] != "")]
    df = df[df["gene_a"] != df["gene_b"]]

    lls_min = df["lls"].min()
    lls_max = df["lls"].max()
    if lls_max - lls_min < 1e-12:
        df["lls_norm"] = 1.0
    else:
        df["lls_norm"] = (df["lls"] - lls_min) / (lls_max - lls_min)

    print(f"HumanNet LLS normalized to [0, 1]: original range {lls_min:.6g} to {lls_max:.6g}")

    edge_weight: Dict[Tuple[str, str], float] = {}
    genes_in_network: Set[str] = set()

    for g1, g2, w in df[["gene_a", "gene_b", "lls_norm"]].itertuples(index=False):
        key = tuple(sorted((g1, g2)))
        w = float(w)
        if key not in edge_weight or w > edge_weight[key]:
            edge_weight[key] = w
        genes_in_network.add(g1)
        genes_in_network.add(g2)

    print(f"HumanNet genes: {len(genes_in_network)}; undirected edges after duplicate merging: {len(edge_weight)}")
    return edge_weight, genes_in_network


def gene_functional_similarity(
    g1: str,
    g2: str,
    edge_weight: Dict[Tuple[str, str], float],
) -> float:
    """Fss(g1, g2)."""
    if g1 == g2:
        return 1.0
    return edge_weight.get(tuple(sorted((g1, g2))), 0.0)


def gene_to_pathway_similarity(
    gene: str,
    pathway_genes: Iterable[str],
    edge_weight: Dict[Tuple[str, str], float],
) -> float:
    """FG(p)(g) = max Fss(g, gene_in_pathway)."""
    best = 0.0
    for g2 in pathway_genes:
        sim = gene_functional_similarity(gene, g2, edge_weight)
        if sim > best:
            best = sim
            if best >= 1.0:
                break
    return best


def pathway_similarity(
    genes_i: List[str],
    genes_j: List[str],
    edge_weight: Dict[Tuple[str, str], float],
) -> float:
    """Compute Ps(i, j) according to the M-NET pathway similarity equation."""
    u = len(genes_i)
    v = len(genes_j)
    if u == 0 or v == 0:
        return 0.0

    sum_i_to_j = sum(gene_to_pathway_similarity(g, genes_j, edge_weight) for g in genes_i)
    sum_j_to_i = sum(gene_to_pathway_similarity(g, genes_i, edge_weight) for g in genes_j)
    return float((sum_i_to_j + sum_j_to_i) / (u + v))


def filter_pathways_by_humannet_mapping(
    pathway_dict: Dict[str, List[str]],
    genes_in_network: Set[str],
) -> Tuple[Dict[str, List[str]], pd.DataFrame]:
    """
    Keep genes that can be mapped to HumanNet for similarity calculation.
    """
    filtered: Dict[str, List[str]] = {}
    logs = []

    for pid, genes in pathway_dict.items():
        unique_genes = sorted(set(genes))
        kept_genes = [g for g in unique_genes if g in genes_in_network]

        logs.append(
            {
                "pathway_id": pid,
                "original_gene_count": len(unique_genes),
                "mapped_gene_count": len(kept_genes),
                "mapping_ratio": len(kept_genes) / len(unique_genes) if unique_genes else np.nan,
                "kept_for_similarity": len(kept_genes) > 0,
            }
        )

        if kept_genes:
            filtered[pid] = kept_genes

    log_df = pd.DataFrame(logs)
    return filtered, log_df


def build_pathway_similarity_matrix(
    pathway_dict: Dict[str, List[str]],
    edge_weight: Dict[Tuple[str, str], float],
) -> Tuple[List[str], np.ndarray]:
    """Build symmetric biological pathway similarity matrix S_bio."""
    pathway_list = list(pathway_dict.keys())
    n = len(pathway_list)
    sim_mat = np.zeros((n, n), dtype=np.float64)

    for i in tqdm(range(n), desc="Computing HumanNet biological pathway similarity", ncols=100):
        genes_i = pathway_dict[pathway_list[i]]
        for j in range(i, n):
            genes_j = pathway_dict[pathway_list[j]]
            s = pathway_similarity(genes_i, genes_j, edge_weight)
            sim_mat[i, j] = s
            sim_mat[j, i] = s

    sim_mat = np.clip(sim_mat, 0.0, 1.0)
    np.fill_diagonal(sim_mat, 1.0)
    return pathway_list, sim_mat


# ============================================================
# Mutation-pattern-aware pathway similarity S_mut
# ============================================================
def build_pathway_mutation_activity_matrix(
    mutation_df: pd.DataFrame,
    pathway_list: List[str],
    pathway_dict: Dict[str, List[str]],
) -> Tuple[np.ndarray, pd.DataFrame]:
    """
    Build patient-by-pathway mutation activity matrix A.

    A[p, i] = mutated genes in pathway i for patient p / available genes of pathway i.

    pathway_dict should have the same pathway IDs as pathway_list.
    Gene names are matched against mutation_df columns.
    """
    mutation_genes = set(mutation_df.columns.astype(str))
    n_patients = mutation_df.shape[0]
    n_pathways = len(pathway_list)
    activity = np.zeros((n_patients, n_pathways), dtype=np.float64)

    summary_records = []
    gene_to_col = {g: idx for idx, g in enumerate(mutation_df.columns.tolist())}
    mut_values = mutation_df.values.astype(np.float64)

    for k, pathway_id in enumerate(tqdm(pathway_list, desc="Computing pathway mutation activity", ncols=100)):
        genes = sorted(set(pathway_dict[pathway_id]))
        available_genes = [g for g in genes if g in mutation_genes]
        idxs = [gene_to_col[g] for g in available_genes]

        if len(idxs) > 0:
            sub = mut_values[:, idxs]
            mutated_count = sub.sum(axis=1)
            if PATHWAY_ACTIVITY_MODE == "count_ratio":
                activity[:, k] = mutated_count / float(len(idxs))
            else:
                raise ValueError(f"Unsupported PATHWAY_ACTIVITY_MODE: {PATHWAY_ACTIVITY_MODE}")

        summary_records.append(
            {
                "pathway_index": k,
                "pathway_id": pathway_id,
                "pathway_gene_count_after_humannet_filter": len(genes),
                "genes_available_in_mutation_matrix": len(available_genes),
                "available_gene_ratio": len(available_genes) / len(genes) if genes else np.nan,
                "mean_activity": float(activity[:, k].mean()),
                "std_activity": float(activity[:, k].std()),
                "nonzero_patient_count": int(np.count_nonzero(activity[:, k] > 0)),
                "nonzero_patient_ratio": float(np.count_nonzero(activity[:, k] > 0) / max(n_patients, 1)),
                "zero_vector_for_mutation_pattern": bool(np.all(activity[:, k] == 0)),
            }
        )

    summary_df = pd.DataFrame(summary_records)
    return activity, summary_df


def cosine_similarity_columns(activity: np.ndarray) -> np.ndarray:
    """
    Compute cosine similarity between columns of A.

    activity shape:
        [n_patients, n_pathways]

    Returns:
        [n_pathways, n_pathways]
    """
    x = np.asarray(activity, dtype=np.float64)
    norms = np.linalg.norm(x, axis=0)
    denom = norms[:, None] * norms[None, :]

    gram = x.T @ x
    sim = np.zeros_like(gram, dtype=np.float64)

    valid = denom > 1e-12
    sim[valid] = gram[valid] / denom[valid]

    # Numerical safety.
    sim = np.nan_to_num(sim, nan=0.0, posinf=0.0, neginf=0.0)
    sim = np.clip(sim, 0.0, 1.0)
    sim = (sim + sim.T) / 2.0
    np.fill_diagonal(sim, 1.0)
    return sim


def build_mutation_pattern_similarity(activity: np.ndarray) -> np.ndarray:
    """Build S_mut from pathway mutation activity matrix."""
    if MUTATION_PATTERN_SIMILARITY == "cosine":
        return cosine_similarity_columns(activity)
    raise ValueError(f"Unsupported MUTATION_PATTERN_SIMILARITY: {MUTATION_PATTERN_SIMILARITY}")


# ============================================================
# Fusion and output
# ============================================================
def normalize_similarity_matrix(sim: np.ndarray) -> np.ndarray:
    """
    Ensure similarity matrix is symmetric and within [0, 1].
    Since both S_bio and S_mut are already in [0,1], this is mostly numerical safety.
    """
    x = np.asarray(sim, dtype=np.float64)
    x = np.nan_to_num(x, nan=0.0, posinf=1.0, neginf=0.0)
    x = np.clip(x, 0.0, 1.0)
    x = (x + x.T) / 2.0
    np.fill_diagonal(x, 1.0)
    return x


def fuse_similarity_matrices(s_bio: np.ndarray, s_mut: np.ndarray, lam: float) -> np.ndarray:
    """
    S_final = lambda * S_bio + (1 - lambda) * S_mut
    """
    if s_bio.shape != s_mut.shape:
        raise ValueError(f"S_bio and S_mut shape mismatch: {s_bio.shape} vs {s_mut.shape}")
    if not (0.0 <= lam <= 1.0):
        raise ValueError(f"lambda must be in [0,1], got {lam}")
    s_final = float(lam) * s_bio + (1.0 - float(lam)) * s_mut
    return normalize_similarity_matrix(s_final)


def save_similarity_matrix(pathway_list: List[str], mat: np.ndarray, out_path: str) -> None:
    ensure_dir(os.path.dirname(out_path))
    df = pd.DataFrame(mat, index=pathway_list, columns=pathway_list)
    df.to_csv(out_path, index=True, encoding="utf-8-sig", float_format=OUTPUT_FLOAT_FORMAT)


def save_config(pathway_count: int, patient_count: int, gene_count: int) -> None:
    config = {
        "method": "mutation-pattern-aware pathway similarity reweighting",
        "formula": "S_final = lambda * S_bio + (1 - lambda) * S_mut",
        "humannet_file": HUMANNET_FILE,
        "gmt_file": GMT_FILE,
        "mutation_file": MUTATION_FILE,
        "output_dir": OUTPUT_DIR,
        "bio_similarity_output": BIO_SIM_OUTFILE,
        "mutation_pattern_similarity_output": MUT_SIM_OUTFILE,
        "lambda_list": LAMBDA_LIST,
        "pathway_activity_mode": PATHWAY_ACTIVITY_MODE,
        "mutation_pattern_similarity": MUTATION_PATTERN_SIMILARITY,
        "pathway_count": pathway_count,
        "patient_count": patient_count,
        "gene_count": gene_count,
        "reproducibility_note": (
            "This step is deterministic. Given the same GMT, HumanNet, mutation matrix, "
            "gene cleaning rules, pathway order, and lambda list, the output matrices are reproducible."
        ),
        "leakage_note": (
            "S_mut is computed without clinical labels. For the strictest supervised CV protocol, "
            "S_mut can be recomputed inside each training fold, but this script generates a fixed "
            "cohort-level unsupervised mutation-pattern-aware similarity matrix."
        ),
    }
    with open(os.path.join(OUTPUT_DIR, "mutation_aware_similarity_config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)


# ============================================================
# Main
# ============================================================
def main() -> None:
    ensure_dir(OUTPUT_DIR)
    ensure_dir(LAMBDA_MATRIX_DIR)

    print("Step 1: Reading expanded pathway GMT ...")
    pathway_dict = read_gmt(GMT_FILE)

    print("Step 2: Reading HumanNet and normalizing LLS ...")
    edge_weight, genes_in_network = read_humannet_and_normalize(HUMANNET_FILE)

    print("Step 3: Filtering pathway genes by HumanNet mapping ...")
    filtered_pathway_dict, mapping_log = filter_pathways_by_humannet_mapping(
        pathway_dict,
        genes_in_network,
    )
    mapping_log.to_csv(MAPPING_LOG_OUTFILE, index=False, encoding="utf-8-sig")
    print(f"Saved mapping log: {MAPPING_LOG_OUTFILE}")
    print(f"Pathways kept for similarity calculation: {len(filtered_pathway_dict)} / {len(pathway_dict)}")

    print("Step 4: Computing biological pathway similarity matrix S_bio ...")
    pathway_list, s_bio = build_pathway_similarity_matrix(filtered_pathway_dict, edge_weight)
    s_bio = normalize_similarity_matrix(s_bio)
    save_similarity_matrix(pathway_list, s_bio, BIO_SIM_OUTFILE)
    print(f"Saved S_bio: {BIO_SIM_OUTFILE}")
    print(f"S_bio shape: {s_bio.shape}")

    print("Step 5: Reading patient-gene mutation matrix ...")
    mutation_df = read_mutation_matrix(MUTATION_FILE)

    print("Step 6: Computing patient-by-pathway mutation activity matrix A ...")
    activity, activity_summary = build_pathway_mutation_activity_matrix(
        mutation_df=mutation_df,
        pathway_list=pathway_list,
        pathway_dict=filtered_pathway_dict,
    )
    activity_summary.to_csv(MUTATION_ACTIVITY_SUMMARY_OUTFILE, index=False, encoding="utf-8-sig")
    print(f"Saved pathway mutation activity summary: {MUTATION_ACTIVITY_SUMMARY_OUTFILE}")
    print(f"Activity matrix shape: patients={activity.shape[0]}, pathways={activity.shape[1]}")

    print("Step 7: Computing mutation-pattern-aware pathway similarity matrix S_mut ...")
    s_mut = build_mutation_pattern_similarity(activity)
    s_mut = normalize_similarity_matrix(s_mut)
    save_similarity_matrix(pathway_list, s_mut, MUT_SIM_OUTFILE)
    print(f"Saved S_mut: {MUT_SIM_OUTFILE}")

    print("Step 8: Fusing S_bio and S_mut for multiple lambda values ...")
    lambda_records = []
    for lam in LAMBDA_LIST:
        tag = lambda_to_tag(lam)
        out_path = os.path.join(
            LAMBDA_MATRIX_DIR,
            f"pathway_similarity_matrix_lambda_{tag}.csv",
        )
        s_final = fuse_similarity_matrices(s_bio, s_mut, lam)
        save_similarity_matrix(pathway_list, s_final, out_path)

        lambda_records.append(
            {
                "lambda": float(lam),
                "bio_weight": float(lam),
                "mutation_pattern_weight": float(1.0 - lam),
                "output_file": out_path,
                "matrix_shape": f"{s_final.shape[0]}x{s_final.shape[1]}",
                "matrix_min": float(np.min(s_final)),
                "matrix_max": float(np.max(s_final)),
                "matrix_mean": float(np.mean(s_final)),
                "matrix_std": float(np.std(s_final)),
            }
        )
        print(f"  Saved lambda={lam:.1f}: {out_path}")

    lambda_df = pd.DataFrame(lambda_records)
    lambda_summary_outfile = os.path.join(OUTPUT_DIR, "lambda_fused_matrix_summary.csv")
    lambda_df.to_csv(lambda_summary_outfile, index=False, encoding="utf-8-sig")
    print(f"Saved lambda summary: {lambda_summary_outfile}")

    save_config(
        pathway_count=len(pathway_list),
        patient_count=mutation_df.shape[0],
        gene_count=mutation_df.shape[1],
    )

    print("Done.")
    print(f"Output dir: {OUTPUT_DIR}")
    print("Important outputs:")
    print(f"  S_bio: {BIO_SIM_OUTFILE}")
    print(f"  S_mut: {MUT_SIM_OUTFILE}")
    print(f"  lambda fused matrices: {LAMBDA_MATRIX_DIR}")


if __name__ == "__main__":
    main()
