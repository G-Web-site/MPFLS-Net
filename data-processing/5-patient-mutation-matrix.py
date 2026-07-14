import pandas as pd
import re
import os

input_file = r"D:\Pycharm-2024\Mighty_Dragon\BRCA_Somatic_Mutation\dataset\data_mutations.csv"
mapping_file = r"D:\Pycharm-2024\Mighty_Dragon\BRCA_Somatic_Mutation\dataset\gene_symbol_repair_mapping.csv"
matrix_file = r"D:\Pycharm-2024\Mighty_Dragon\BRCA_Somatic_Mutation\dataset\patient_gene_mutation_matrix.csv"

patient_col = "Matched_Norm_Sample_Barcode"
gene_col = "Hugo_Symbol"
effects_col = "all_effects"

# 判断是否像 Excel 自动转成日期的格式，例如 1-Mar, 12-Sep
date_like_pattern = re.compile(
    r'^\d{1,2}-(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)$',
    re.IGNORECASE
)

def is_excel_date_like_gene(x):
    if pd.isna(x):
        return False
    x = str(x).strip()
    return bool(date_like_pattern.match(x))

def get_gene_from_all_effects(x):
    if pd.isna(x):
        return None
    x = str(x).strip()
    if x == "":
        return None
    return x.split(",")[0].strip()

def normalize_patient_id(x):
    if pd.isna(x):
        return None
    x = str(x).strip()
    if x in ["", ".", "0", "NA", "N/A", "NULL", "NONE", "NAN", "nan"]:
        return None
    parts = x.split("-")
    if len(parts) >= 3:
        return "-".join(parts[:3])
    return x

def main():
    if not os.path.exists(input_file):
        print(f"找不到输入文件: {input_file}")
        return

    df = pd.read_csv(input_file, dtype=str, low_memory=False)

    required_cols = [patient_col, gene_col, effects_col]
    for col in required_cols:
        if col not in df.columns:
            print(f"缺少必要列: {col}")
            return

    df[gene_col] = df[gene_col].astype(str).str.strip()
    df[effects_col] = df[effects_col].astype(str).str.strip()

    # 从 all_effects 提取候选真实基因名
    df["Gene_From_All_Effects"] = df[effects_col].apply(get_gene_from_all_effects)

    # 标记是否疑似被 Excel 改坏
    df["Is_Excel_Date_Like"] = df[gene_col].apply(is_excel_date_like_gene)

    # 仅修复日期样式的 Hugo_Symbol
    def repair_gene(row):
        hugo = row[gene_col]
        candidate = row["Gene_From_All_Effects"]
        is_bad = row["Is_Excel_Date_Like"]

        if is_bad and pd.notna(candidate) and candidate != "":
            return candidate
        return hugo

    df["Hugo_Symbol_Repaired"] = df.apply(repair_gene, axis=1)

    # 保存修复映射表
    repair_df = df[df[gene_col] != df["Hugo_Symbol_Repaired"]][
        [gene_col, "Gene_From_All_Effects", "Hugo_Symbol_Repaired", effects_col]
    ].copy()

    repair_df = repair_df.drop_duplicates()
    repair_df.to_csv(mapping_file, index=False, encoding="utf-8-sig")

    print(f"修复映射表已保存: {mapping_file}")
    print(f"共修复 {len(repair_df)} 条记录（去重后）")

    # 用修复后的基因名生成矩阵
    df[gene_col] = df["Hugo_Symbol_Repaired"]

    df_matrix = df[[patient_col, gene_col]].copy()
    df_matrix[patient_col] = df_matrix[patient_col].apply(normalize_patient_id)
    df_matrix[gene_col] = df_matrix[gene_col].astype(str).str.strip()

    df_matrix = df_matrix.dropna(subset=[patient_col, gene_col])

    # 去掉无效基因名
    df_matrix = df_matrix[
        ~df_matrix[gene_col].isin(["", ".", "0", "NA", "N/A", "NULL", "NONE", "NAN", "nan"])
    ]

    # 去重：同一患者同一基因只记一次
    df_matrix = df_matrix.drop_duplicates(subset=[patient_col, gene_col])

    # 标记突变
    df_matrix["Mutation"] = 1

    # 转换为患者 × 基因矩阵
    mutation_matrix = df_matrix.pivot(
        index=patient_col,
        columns=gene_col,
        values="Mutation"
    ).fillna(0).astype(int).reset_index()

    mutation_matrix.to_csv(matrix_file, index=False, encoding="utf-8-sig")

    print(f"患者-基因突变矩阵已保存: {matrix_file}")
    print(f"矩阵维度: {mutation_matrix.shape[0]} 行 × {mutation_matrix.shape[1]} 列")

if __name__ == "__main__":
    main()