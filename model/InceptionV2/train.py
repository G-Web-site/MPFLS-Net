
from __future__ import annotations

import csv
import os
import random
import shutil
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from torch.utils.data import DataLoader, Dataset

from BRCA_Somatic_Mutation.Experiment.InceptionV2.inceptionv2 import InceptionV2


# =========================================================
# 0. User paths
# =========================================================
CSV_PATH = r"D:\Thesis_Topic\BRCA_Somatic_Mutation\Dataset\clinical\data_clinical_patient.csv"
FEATURE_ROOT = r"D:\Thesis_Topic\BRCA_Somatic_Mutation\Feature-Map-Construction\patient-biological-pathway-feature-map\pbpfm_dimred_multiple[globally-optimal-grid-allocation]\pbpfm-umap[globally-optimal-grid-allocation]128\feature_images"
OUTPUT_DIR = r"D:\Thesis_Topic\BRCA_Somatic_Mutation\Experiment\Experimental-results-V2[handle-coordinate-conflicts]\pbpfm-umap[globally-optimal-grid-allocation]128"

PATIENT_ID_COL = "PATIENT_ID"
LABEL_COL = "PATH_N_STAGE_LABEL"


# =========================================================
# 1. Paper-aligned configuration
# =========================================================
@dataclass
class Config:
    seed: int = 42
    n_splits: int = 5
    epochs: int = 1000
    batch_size: int = 50
    dropout: float = 0.2

    # Paper BN parameter: momentum/decay=0.998, epsilon=0.001.
    # PyTorch BatchNorm momentum means update rate, so use 1 - 0.998 = 0.002.
    bn_momentum: float = 0.002
    bn_eps: float = 1e-3

    base_lr: float = 1e-3
    max_lr: float = 1e-2
    clr_gamma: float = 0.99994
    sgd_momentum: float = 0.9
    weight_decay: float = 0.0

    # Paper uses probability of larger class as prediction. For binary softmax, this equals threshold 0.5.
    threshold: float = 0.5

    # M-NET paper trains for 1000 epochs; it says early stopping can be used if needed.
    early_stopping: bool = True
    patience: int = 300
    min_delta: float = 1e-4

    # No extra feature normalization is described in the paper.
    normalize: str = "none"  # choices: none, global_train_channel_zscore

    num_workers: int = 0
    force_cpu: bool = False

    # Save less if disk space is a concern.
    save_epoch_log: bool = True
    save_predictions: bool = True
    clear_output_dir: bool = False


CFG = Config()


# =========================================================
# 2. Reproducibility utilities
# =========================================================
def set_global_determinism(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(1)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def write_config(output_dir: str, cfg: Config) -> None:
    pd.DataFrame([asdict(cfg)]).to_csv(os.path.join(output_dir, "config.csv"), index=False, encoding="utf-8-sig")


# =========================================================
# 3. Data utilities
# =========================================================
def find_npy_file(patient_dir: str, patient_id: str) -> Optional[str]:
    if not os.path.isdir(patient_dir):
        return None
    exact_path = os.path.join(patient_dir, f"{patient_id}.npy")
    if os.path.isfile(exact_path):
        return exact_path
    files = [f for f in os.listdir(patient_dir) if f.lower().endswith(".npy")]
    files.sort()
    return os.path.join(patient_dir, files[0]) if files else None


def load_feature_npy(npy_path: str) -> np.ndarray:
    arr = np.load(npy_path).astype(np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D feature image, got shape={arr.shape}: {npy_path}")

    # H x H x 2 -> 2 x H x H
    if arr.shape[-1] == 2:
        arr = np.transpose(arr, (2, 0, 1))
    # 2 x H x H
    elif arr.shape[0] == 2:
        pass
    else:
        raise ValueError(f"Cannot infer channel dimension for shape={arr.shape}: {npy_path}")

    if arr.shape[0] != 2:
        raise ValueError(f"Expected 2 channels, got shape={arr.shape}: {npy_path}")
    if arr.shape[1] != arr.shape[2]:
        raise ValueError(f"Expected square HxH image, got shape={arr.shape}: {npy_path}")
    return arr


def read_samples(csv_path: str, feature_root: str) -> List[Tuple[str, str, int]]:
    df = pd.read_csv(csv_path, dtype=str)
    if PATIENT_ID_COL not in df.columns or LABEL_COL not in df.columns:
        raise RuntimeError(f"CSV must contain columns: {PATIENT_ID_COL}, {LABEL_COL}")

    df[PATIENT_ID_COL] = df[PATIENT_ID_COL].astype(str).str.strip()
    df[LABEL_COL] = df[LABEL_COL].astype(str).str.strip()
    df = df.drop_duplicates(subset=[PATIENT_ID_COL], keep="first")

    samples: List[Tuple[str, str, int]] = []
    skipped_label = 0
    skipped_feature = 0

    for _, row in df.iterrows():
        pid = row[PATIENT_ID_COL]
        lab_raw = row[LABEL_COL]
        if lab_raw not in ["0", "1"]:
            skipped_label += 1
            continue
        label = int(lab_raw)
        patient_dir = os.path.join(feature_root, pid)
        npy_path = find_npy_file(patient_dir, pid)
        if npy_path is None:
            skipped_feature += 1
            continue
        samples.append((pid, npy_path, label))

    if not samples:
        raise RuntimeError("No valid samples found. Check CSV labels and feature root.")

    labels = np.array([x[2] for x in samples], dtype=int)
    print(f"[DATA] Valid samples: {len(samples)}")
    print(f"[DATA] Label 0: {int(np.sum(labels == 0))}, Label 1: {int(np.sum(labels == 1))}")
    print(f"[DATA] Skipped invalid/NX labels: {skipped_label}")
    print(f"[DATA] Skipped missing features: {skipped_feature}")
    return samples


class ChannelZScoreNormalizer:
    """Optional train-set global channel z-score. Disabled by default for paper-aligned training."""

    def __init__(self) -> None:
        self.mean: Optional[np.ndarray] = None
        self.std: Optional[np.ndarray] = None

    def fit(self, samples: Sequence[Tuple[str, str, int]]) -> None:
        sums = np.zeros(2, dtype=np.float64)
        sq_sums = np.zeros(2, dtype=np.float64)
        count = 0
        for _, path, _ in samples:
            arr = load_feature_npy(path)
            sums += arr.reshape(2, -1).sum(axis=1)
            sq_sums += (arr.reshape(2, -1) ** 2).sum(axis=1)
            count += arr.shape[1] * arr.shape[2]
        mean = sums / max(count, 1)
        var = sq_sums / max(count, 1) - mean ** 2
        std = np.sqrt(np.maximum(var, 1e-12))
        self.mean = mean.astype(np.float32)
        self.std = std.astype(np.float32)

    def transform(self, arr: np.ndarray) -> np.ndarray:
        if self.mean is None or self.std is None:
            return arr
        out = arr.copy()
        for c in range(2):
            out[c] = (out[c] - self.mean[c]) / self.std[c]
        return out.astype(np.float32)


class PatientFeatureDataset(Dataset):
    def __init__(
        self,
        samples: Sequence[Tuple[str, str, int]],
        normalizer: Optional[ChannelZScoreNormalizer] = None,
    ) -> None:
        self.samples = list(samples)
        self.normalizer = normalizer

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        pid, path, label = self.samples[idx]
        arr = load_feature_npy(path)
        if self.normalizer is not None:
            arr = self.normalizer.transform(arr)
        x = torch.from_numpy(arr.astype(np.float32))
        y = torch.tensor(label, dtype=torch.long)
        return x, y, pid


# =========================================================
# 4. Metrics
# =========================================================
def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    y_pred = (y_prob >= threshold).astype(int)

    metrics: Dict[str, float] = {}
    metrics["accuracy"] = accuracy_score(y_true, y_pred)
    metrics["precision"] = precision_score(y_true, y_pred, zero_division=0)
    metrics["recall"] = recall_score(y_true, y_pred, zero_division=0)
    metrics["f1"] = f1_score(y_true, y_pred, zero_division=0)
    try:
        metrics["auc"] = roc_auc_score(y_true, y_prob)
    except Exception:
        metrics["auc"] = float("nan")
    try:
        metrics["aupr"] = average_precision_score(y_true, y_prob)
    except Exception:
        metrics["aupr"] = float("nan")

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    metrics.update({"tn": tn, "fp": fp, "fn": fn, "tp": tp})
    metrics["threshold"] = threshold
    return metrics


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device, criterion: Optional[nn.Module] = None):
    model.eval()
    losses = []
    y_true: List[int] = []
    y_prob: List[float] = []
    patient_ids: List[str] = []

    for x, y, pid in loader:
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        if criterion is not None:
            loss = criterion(logits, y)
            losses.append(float(loss.item()) * x.size(0))
        prob = torch.softmax(logits, dim=1)[:, 1]
        y_true.extend(y.detach().cpu().numpy().tolist())
        y_prob.extend(prob.detach().cpu().numpy().tolist())
        patient_ids.extend(list(pid))

    avg_loss = float(np.sum(losses) / max(len(y_true), 1)) if losses else float("nan")
    return np.asarray(y_true), np.asarray(y_prob), patient_ids, avg_loss


def plot_training_metric_curves(log_df: pd.DataFrame, fold_dir: str) -> None:
    """
    Save per-fold metric curves. X-axis is epoch; Y-axis is metric value.
    This is a logging/visualization utility only and does not affect training.
    """
    if log_df.empty or "epoch" not in log_df.columns:
        return

    plot_specs = [
        ("loss", ["train_loss", "val_loss"], "Loss"),
        ("accuracy", ["train_accuracy", "val_accuracy"], "Accuracy"),
        ("precision", ["train_precision", "val_precision"], "Precision"),
        ("recall", ["train_recall", "val_recall"], "Recall"),
        ("f1", ["train_f1", "val_f1"], "F1-score"),
        ("auc", ["train_auc", "val_auc"], "AUC"),
        ("aupr", ["train_aupr", "val_aupr"], "AUPR"),
        ("learning_rate", ["lr"], "Learning rate"),
    ]

    for name, columns, ylabel in plot_specs:
        existing = [c for c in columns if c in log_df.columns]
        if not existing:
            continue
        plt.figure(figsize=(8, 5))
        for col in existing:
            values = pd.to_numeric(log_df[col], errors="coerce")
            plt.plot(log_df["epoch"], values, label=col)
        plt.xlabel("Epoch")
        plt.ylabel(ylabel)
        plt.title(f"Fold metric curve: {ylabel}")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(fold_dir, f"metric_curve_{name}.png"), dpi=300)
        plt.close()


# =========================================================
# 5. Training per fold
# =========================================================
def split_train_validation(
    trainval_samples: Sequence[Tuple[str, str, int]],
    seed: int,
) -> Tuple[List[Tuple[str, str, int]], List[Tuple[str, str, int]]]:
    labels = np.array([x[2] for x in trainval_samples])
    idx = np.arange(len(trainval_samples))
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    train_idx, val_idx = next(splitter.split(idx, labels))
    train_samples = [trainval_samples[i] for i in train_idx]
    val_samples = [trainval_samples[i] for i in val_idx]
    return train_samples, val_samples


def make_loader(
    samples: Sequence[Tuple[str, str, int]],
    batch_size: int,
    shuffle: bool,
    normalizer: Optional[ChannelZScoreNormalizer],
    seed: int,
    num_workers: int,
) -> DataLoader:
    dataset = PatientFeatureDataset(samples, normalizer=normalizer)
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
        generator=generator,
    )


def train_one_fold(
    fold_id: int,
    trainval_samples: Sequence[Tuple[str, str, int]],
    test_samples: Sequence[Tuple[str, str, int]],
    cfg: Config,
    device: torch.device,
) -> Dict[str, float]:
    fold_dir = os.path.join(OUTPUT_DIR, f"fold_{fold_id}")
    ensure_dir(fold_dir)

    train_samples, val_samples = split_train_validation(trainval_samples, seed=cfg.seed + fold_id)

    print(f"\n[Fold {fold_id}] train={len(train_samples)}, val={len(val_samples)}, test={len(test_samples)}")
    print(f"[Fold {fold_id}] train label dist: {np.bincount([x[2] for x in train_samples], minlength=2).tolist()}")
    print(f"[Fold {fold_id}] val   label dist: {np.bincount([x[2] for x in val_samples], minlength=2).tolist()}")
    print(f"[Fold {fold_id}] test  label dist: {np.bincount([x[2] for x in test_samples], minlength=2).tolist()}")

    # Save split for traceability.
    with open(os.path.join(fold_dir, "split.csv"), "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "PATIENT_ID", "npy_path", "label"])
        for split_name, split_samples in [("train", train_samples), ("val", val_samples), ("test", test_samples)]:
            for pid, path, label in split_samples:
                writer.writerow([split_name, pid, path, label])

    normalizer = None
    if cfg.normalize == "global_train_channel_zscore":
        normalizer = ChannelZScoreNormalizer()
        normalizer.fit(train_samples)
        pd.DataFrame({"channel": [0, 1], "mean": normalizer.mean, "std": normalizer.std}).to_csv(
            os.path.join(fold_dir, "train_channel_zscore.csv"), index=False, encoding="utf-8-sig"
        )
    elif cfg.normalize != "none":
        raise ValueError(f"Unsupported normalize: {cfg.normalize}")

    train_loader = make_loader(train_samples, cfg.batch_size, True, normalizer, cfg.seed + fold_id, cfg.num_workers)
    val_loader = make_loader(val_samples, cfg.batch_size, False, normalizer, cfg.seed + fold_id, cfg.num_workers)
    test_loader = make_loader(test_samples, cfg.batch_size, False, normalizer, cfg.seed + fold_id, cfg.num_workers)

    model = InceptionV2(
        in_channels=2,
        num_classes=2,
        dropout=cfg.dropout,
        bn_momentum=cfg.bn_momentum,
        bn_eps=cfg.bn_eps,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=cfg.base_lr,
        momentum=cfg.sgd_momentum,
        weight_decay=cfg.weight_decay,
    )

    # exp_range cyclic LR. Step size is set as one epoch worth of iterations so each cycle is about 2 epochs.
    scheduler = torch.optim.lr_scheduler.CyclicLR(
        optimizer,
        base_lr=cfg.base_lr,
        max_lr=cfg.max_lr,
        step_size_up=max(1, len(train_loader)),
        mode="exp_range",
        gamma=cfg.clr_gamma,
        cycle_momentum=False,
    )

    best_val_acc = -np.inf
    best_val_loss = np.inf
    best_epoch = -1
    best_path = os.path.join(fold_dir, "best_model_by_val_accuracy.pt")
    epochs_without_improvement = 0
    log_rows: List[Dict[str, float]] = []

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        train_losses = []

        for x, y, _ in train_loader:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            scheduler.step()
            train_losses.append(float(loss.item()) * x.size(0))

        y_train, p_train, _, train_loss_eval = predict(model, train_loader, device, criterion)
        y_val, p_val, _, val_loss = predict(model, val_loader, device, criterion)
        train_metrics = compute_metrics(y_train, p_train, threshold=cfg.threshold)
        val_metrics = compute_metrics(y_val, p_val, threshold=cfg.threshold)

        row = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "train_loss": train_loss_eval,
            "val_loss": val_loss,
            **{f"train_{k}": v for k, v in train_metrics.items()},
            **{f"val_{k}": v for k, v in val_metrics.items()},
        }
        log_rows.append(row)

        # Paper uses accuracy in parameter determination; tie-breaker is lower val loss.
        improved = (val_metrics["accuracy"] > best_val_acc + cfg.min_delta) or (
            abs(val_metrics["accuracy"] - best_val_acc) <= cfg.min_delta and val_loss < best_val_loss - cfg.min_delta
        )
        if improved:
            best_val_acc = float(val_metrics["accuracy"])
            best_val_loss = float(val_loss)
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(
                {
                    "fold": fold_id,
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_accuracy": best_val_acc,
                    "val_loss": best_val_loss,
                    "config": asdict(cfg),
                },
                best_path,
            )
        else:
            epochs_without_improvement += 1

        if epoch == 1 or epoch % 10 == 0 or improved:
            print(
                f"[Fold {fold_id}] Epoch {epoch:04d}/{cfg.epochs} | "
                f"LR={optimizer.param_groups[0]['lr']:.6g} | "
                f"TrainLoss={train_loss_eval:.4f}, TrainACC={train_metrics['accuracy']:.4f}, TrainAUC={train_metrics['auc']:.4f} | "
                f"ValLoss={val_loss:.4f}, ValACC={val_metrics['accuracy']:.4f}, ValAUC={val_metrics['auc']:.4f}, "
                f"ValF1={val_metrics['f1']:.4f}, ValAUPR={val_metrics['aupr']:.4f}"
            )

        if cfg.save_epoch_log and (epoch % 10 == 0 or epoch == cfg.epochs or improved):
            pd.DataFrame(log_rows).to_csv(os.path.join(fold_dir, "training_log.csv"), index=False, encoding="utf-8-sig")

        if cfg.early_stopping and epochs_without_improvement >= cfg.patience:
            print(f"[Fold {fold_id}] Early stopping at epoch {epoch}.")
            break

    log_df = pd.DataFrame(log_rows)
    log_df.to_csv(os.path.join(fold_dir, "training_log.csv"), index=False, encoding="utf-8-sig")
    plot_training_metric_curves(log_df, fold_dir)

    # Load best validation model and evaluate once on held-out test fold.
    checkpoint = torch.load(best_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    y_test, p_test, pid_test, test_loss = predict(model, test_loader, device, criterion)
    test_metrics = compute_metrics(y_test, p_test, threshold=cfg.threshold)
    test_metrics["loss"] = test_loss

    if cfg.save_predictions:
        pred_df = pd.DataFrame(
            {
                "PATIENT_ID": pid_test,
                "y_true": y_test,
                "prob_class1": p_test,
                "pred_class1_threshold_0.5": (p_test >= cfg.threshold).astype(int),
            }
        )
        pred_df.to_csv(os.path.join(fold_dir, "test_predictions.csv"), index=False, encoding="utf-8-sig")

    result = {
        "fold": fold_id,
        "best_epoch": best_epoch,
        "val_accuracy_at_best": best_val_acc,
        "val_loss_at_best": best_val_loss,
        "num_train": len(train_samples),
        "num_val": len(val_samples),
        "num_test": len(test_samples),
        **{f"test_{k}": v for k, v in test_metrics.items()},
    }
    pd.DataFrame([result]).to_csv(os.path.join(fold_dir, "fold_result.csv"), index=False, encoding="utf-8-sig")

    print(
        f"[Fold {fold_id}] TEST | ACC={test_metrics['accuracy']:.4f}, "
        f"Precision={test_metrics['precision']:.4f}, Recall={test_metrics['recall']:.4f}, "
        f"F1={test_metrics['f1']:.4f}, AUC={test_metrics['auc']:.4f}, AUPR={test_metrics['aupr']:.4f}"
    )
    return result


# =========================================================
# 6. Main
# =========================================================
def main() -> None:
    set_global_determinism(CFG.seed)

    if CFG.clear_output_dir and os.path.isdir(OUTPUT_DIR):
        shutil.rmtree(OUTPUT_DIR)
    ensure_dir(OUTPUT_DIR)
    write_config(OUTPUT_DIR, CFG)

    device = torch.device("cuda" if torch.cuda.is_available() and not CFG.force_cpu else "cpu")
    print(f"[INFO] Using device: {device}")
    print(f"[INFO] Feature root: {FEATURE_ROOT}")

    samples = read_samples(CSV_PATH, FEATURE_ROOT)
    labels = np.array([x[2] for x in samples], dtype=int)

    outer = StratifiedKFold(n_splits=CFG.n_splits, shuffle=True, random_state=CFG.seed)
    results: List[Dict[str, float]] = []

    for fold_id, (trainval_idx, test_idx) in enumerate(outer.split(np.arange(len(samples)), labels), start=1):
        trainval_samples = [samples[i] for i in trainval_idx]
        test_samples = [samples[i] for i in test_idx]
        result = train_one_fold(fold_id, trainval_samples, test_samples, CFG, device)
        results.append(result)
        pd.DataFrame(results).to_csv(os.path.join(OUTPUT_DIR, "cv_results_running.csv"), index=False, encoding="utf-8-sig")

    results_df = pd.DataFrame(results)
    results_df.to_csv(os.path.join(OUTPUT_DIR, "cv_results.csv"), index=False, encoding="utf-8-sig")

    metric_cols = [
        "test_accuracy", "test_precision", "test_recall", "test_f1", "test_auc", "test_aupr", "test_loss"
    ]
    summary = []
    for col in metric_cols:
        vals = results_df[col].astype(float).values
        summary.append({"metric": col, "mean": float(np.nanmean(vals)), "std": float(np.nanstd(vals))})
    pd.DataFrame(summary).to_csv(os.path.join(OUTPUT_DIR, "cv_mean_std.csv"), index=False, encoding="utf-8-sig")

    print("\n[INFO] Cross-validation finished.")
    print(results_df[["fold", "best_epoch"] + metric_cols])
    print("\n[INFO] Mean ± Std:")
    for row in summary:
        print(f"{row['metric']}: {row['mean']:.6f} ± {row['std']:.6f}")


if __name__ == "__main__":
    main()
