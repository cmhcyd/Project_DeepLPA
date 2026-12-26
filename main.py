import argparse
import sys
import os
import numpy as np
import pandas as pd
import torch
import re
import torch.nn as nn
import uproot
import matplotlib.pyplot as plt
import traceback
import json
import time
from utils.utils import _parse_name_list, get_files, build_dataset_kwargs, move_input_to_device, _unwrap_dataset, enable_train_hook, check_model_eval_state, _save_pred_to_outdir
from utils.plot import plot_training_metrics, plot_roc_and_distribution
from utils.saveroot import save_split_root, save_merged_root
from utils.dataset import ParticleDataset, normalize_features, validate_classification_targets
from utils.analyzeimportance import analyze_feature_importance
from utils.analyze_correlation import analyze_feature_correlation
from utils.analyze_correlation_target import analyze_correlation_with_target
from utils.datacheck import check_data_quality
from utils.analyze_feature_separability import analyze_feature_separability
from captum.attr import IntegratedGradients
from pathlib import Path
from scipy.stats import ks_2samp
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from typing import List, Tuple, Dict, Optional
from utils.hyperparameter_search import run_hyperparameter_search


_HAS_SKLEARN = True

def import_class(class_path: str):
    """Import a class from a fully qualified string, e.g. 'model.MLP.MLP'."""
    module_path, class_name = class_path.rsplit('.', 1)
    module = __import__(module_path, fromlist=[class_name])
    return getattr(module, class_name)

def parse_args():
    parser = argparse.ArgumentParser()
    # Data and tree
    parser.add_argument("--data_dir", type=str, required=True, help="Directory containing train/test subdirectories")
    parser.add_argument("--tree_name", type=str, default="Tree1", help="ROOT tree name, default Tree1")
    # Output ROOT
    parser.add_argument("--keep_branches", type=str, default="ALL",
                        help='Keep original branches. "ALL" keeps all; can also pass comma-separated branch names')
    # Input features
    parser.add_argument("--scalar_branches", type=str, default="",
                        help="Comma-separated scalar branch names, e.g. mass,energy,chisq")
    parser.add_argument("--array_spec", type=str, default="",
                        help="Array branches and lengths, format like: [tracks_pt,64],[tracks_eta,64]")
    parser.add_argument("--pad_value", type=float, default=0.0, help="Value to pad arrays when length is less than specified")
    # Labels and task
    parser.add_argument("--task", type=str, choices=["classification", "regression"], default="classification")
    parser.add_argument("--num_classes", type=int, required=True, help="Number of classes for classification or output dimension for regression")
    # Classification
    parser.add_argument("--pos_class", type=int, default=0, help="Positive class index for AUC and efficiency/FPR")
    parser.add_argument("--threshold", type=float, default=0.5, help="Threshold for TPR/FPR calculation")
    parser.add_argument("--target_branches", type=str, default="", help="Comma-separated label branch names")
    # Regression
    parser.add_argument("--reg_pred_name", type=str, default="pred", help="Prefix for regression prediction column names; for multi-dim will be <prefix>_1, <prefix>_2 ...")
    parser.add_argument("--reg_target_names", type=str, default="", help="List of target parameter names for regression; format like [X,Y,Z] or 'X,Y,Z'")
    # Model
    parser.add_argument("--model_class", type=str, required=True,
                        help="Fully qualified class name, e.g. 'model.MLP.MLP' or 'model.DRNmodfied.DRNmod'")
    parser.add_argument("--model_args", type=str, default="{}",
                        help="JSON string of additional arguments for the model constructor, e.g. '{\"width\":256, \"depth\":5, \"dropout\":0.25}'")
    # Loss
    parser.add_argument("--loss_class", type=str, required=True,
                        help="Fully qualified loss class name, e.g. 'model.focalloss.FocalLoss' or 'torch.nn.CrossEntropyLoss'")
    parser.add_argument("--loss_args", type=str, default="{}",
                        help="JSON string of additional arguments for the loss constructor, e.g. '{\"signal_class\":0, \"alpha\":0.5, \"gamma\":2.0}'")
    # Training
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=5e-3, help="Learning rate")
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--hpo", action="store_true", help="Search hyperparameters and save the best validation checkpoint")
    parser.add_argument("--hpo_space", type=str, default="", help='JSON lists of candidates, e.g. {"lr":[1e-5,5e-5],"model_args.width":[256,512]}')
    parser.add_argument("--hpo_trials", type=int, default=20, help="Trial budget; Optuna may repeat configurations")
    parser.add_argument("--hpo_method", choices=["random", "grid", "tpe", "optuna"], default="random", help="Random, grid, categorical TPE, or Optuna TPE search")
    parser.add_argument("--hpo_startup_trials", type=int, default=5, help="Successful random trials before TPE adapts (at least 2)")
    parser.add_argument("--hpo_metric", choices=["auto", "auc", "loss"], default="auto", help="Validation metric: maximize AUC or minimize loss")
    parser.add_argument("--hpo_seed", type=int, default=42, help="Search sampling and training seed")
    parser.add_argument("--hpo_results", type=str, default="", help="Search results JSON path; defaults to <ckpt>.hpo.json")
    parser.add_argument("--hpo_pruner", choices=["none", "median"], default="none", help="Optuna pruning; disabled by default")
    parser.add_argument("--hpo_prune_warmup_epochs", type=int, default=5, help="Epochs protected from median pruning")
    parser.add_argument("--hpo_storage", type=str, nargs="?", const="auto", default="", help="Save Optuna journal file; omit path to use <ckpt>.hpo.study.log")
    parser.add_argument("--hpo_study_name", type=str, default="deeplpa", help="Optuna study name")
    parser.add_argument("--hpo_resume", action="store_true", help="Resume an existing Optuna study; trials are additional")
    parser.add_argument("--hpo_visualize", action="store_true", help="Export Optuna interactive HTML plots after search")
    parser.add_argument("--hpo_plot_dir", type=str, default="", help="Plot directory; defaults to <ckpt>.hpo_plots")
    parser.add_argument("--device", type=str, default="cuda", help="cpu/cuda")
    parser.add_argument("--load_ckpt", type=str, default="", help="Load model weights from this checkpoint before training (for fine-tuning or resuming). If not provided, start training from scratch.")
    # Early stopping
    parser.add_argument("--early_stop_patience", type=int, default=0,
                    help="Number of epochs with no improvement after which training stops. 0 = disable.")
    parser.add_argument("--early_stop_metric", type=str.lower, choices=["loss", "auc"], default="loss",
                    help="Metric to trigger early stopping: loss or AUC (case-insensitive)")
    parser.add_argument("--early_stop_min_delta", type=float, default=0.0,
                    help="Minimum change in monitored metric to qualify as improvement.")
    # Evaluation/split
    parser.add_argument("--val_ratio", type=float, default=0.5, help="Validation ratio from training set")
    parser.add_argument("--split_seed", type=int, default=42, help="Random split seed")
    parser.add_argument("--group_branches", type=str, default="", help="Integer event key branches for group-disjoint train/validation split")
    # Other
    parser.add_argument("--mode", type=str, choices=["train", "infer"], default="train")
    parser.add_argument("--ckpt", type=str, default="drn_ckpt.pt")
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--normalize", action="store_true", help="Whether to normalize features")
    parser.add_argument("--plot_metrics", action="store_true", help="Save training metrics plot")
    parser.add_argument("--plot_train_auc", action="store_true", help="Add optimistic training AUC to training metrics")
    parser.add_argument("--train_auc_max_samples", type=int, default=100000, help="Maximum fixed training evaluation sample; 0 uses all")
    parser.add_argument("--analyze_feature_importance", action="store_true", help="Analyze feature importance after training")
    parser.add_argument("--fi_samples", type=int, default=1000, help="Number of random samples for feature importance")
    parser.add_argument("--copy_extra_trees", type=str, default="", help="Extra tree names to copy to output, comma-separated, e.g. Tree1,Tree2")
    parser.add_argument("--analyze_feature_correlation", action="store_true", help="Analyze feature correlations and save heatmap/CSV")
    parser.add_argument("--corr_max_features", type=int, default=None, help="Max number of features to include in correlation analysis (by variance)")
    parser.add_argument("--analyze_target_correlation", action="store_true", help="Analyze correlation between model features and external target branches")
    parser.add_argument("--target_corr_branches", type=str, default="", help="Comma-separated scalar branch names not used as model inputs but to compute correlation with input features, e.g. mass,energy")
    parser.add_argument("--plot_roc", action="store_true", help="After training, evaluate best model on validation set and plot ROC + score distribution")
    parser.add_argument("--analyze_feature_separability", action="store_true", help="desc_to_do")
    # Inference output/save options (support no-label inference)
    parser.add_argument("--save_pred", type=str, default="", help="Path to save inference results (.npy), leave empty to skip")
    parser.add_argument("--pred_prob", action="store_true", help="Classification: output class probabilities instead of discrete class (discrete class also saved)")
    parser.add_argument("--store_root", action="store_true", help="Write ROOT predictions; after training also save full, training-subset and held-out-subset files")
    parser.add_argument("--store_root_per_file", action="store_true", help="Write inference results per input file to separate ROOT files")
    # Inference/normalization
    parser.add_argument("--scaler_file", type=str, default="", help="Scaler .npz with mean/std; enables normalization and overrides fitting")
    parser.add_argument("--save_scaler", type=str, default="", help="Save computed normalization statistics to this path (.npz) during training")
    return parser.parse_args()

def get_datasets_and_loaders(args):
    reg_target_names_list = _parse_name_list(getattr(args, "reg_target_names", "") or "")
    extra_scalar_branches = _parse_name_list(getattr(args, "target_corr_branches", "") or "")

    norm_stats = None
    if getattr(args, "scaler_file", ""):
        with np.load(args.scaler_file, allow_pickle=False) as data:
            if "mean" not in data or "std" not in data:
                raise ValueError("Scaler file must contain mean and std")
            norm_stats = {"mean": data["mean"], "std": data["std"]}
        print(f"[INFO] Loaded norm_stats from scaler_file: {args.scaler_file}")
    normalize = args.normalize or norm_stats is not None
    if args.mode == "infer" and normalize and norm_stats is None:
        raise ValueError("Normalized inference requires --scaler_file from training")

    train_files = get_files(args.data_dir, "train")
    test_files = get_files(args.data_dir, "infer")
    if args.mode == "train" and getattr(args, "group_branches", "") and not train_files:
        raise ValueError("Group split requires non-empty training data")
    
    train_dataset = None
    train_full_loader_for_save = None
    train_loader = None
    val_loader = None
    
    if len(train_files) > 0:
        train_kwargs = build_dataset_kwargs(args, norm_stats=None, reg_target_names_list=reg_target_names_list)
        train_kwargs["normalize"] = False
        train_kwargs["extra_scalar_branches"] = extra_scalar_branches
        train_dataset = ParticleDataset(root_files=train_files, **train_kwargs)
        
        if args.task == "classification" and (args.mode == "train" or train_dataset.has_target):
            validate_classification_targets(train_dataset.y, args.num_classes)
        train_indices = np.arange(len(train_dataset))
        if args.mode == "train" and getattr(args, "group_branches", "") and not len(train_dataset):
            raise ValueError("Group split requires non-empty training data")
        if args.mode == "train" and len(train_dataset) > 0:
            if getattr(args, "group_branches", ""):
                if not 0 < args.val_ratio < 1:
                    raise ValueError("--val_ratio must be between 0 and 1 for group splitting")
                val_size = train_size = None
            else:
                val_size = int(args.val_ratio * len(train_dataset))
                train_size = len(train_dataset) - val_size
                if not 0 < val_size < len(train_dataset):
                    raise ValueError("--val_ratio must produce non-empty training and validation sets")
            
            if getattr(args, "group_branches", ""):
                from utils.group_split import split_event_groups
                labels = None
                if args.task == "classification" and train_dataset.has_target:
                    labels = train_dataset.y.numpy()
                    labels = np.argmax(labels, axis=1) if labels.ndim > 1 and labels.shape[1] > 1 else labels.flatten()
                train_indices, val_indices = split_event_groups(
                    train_files, args.tree_name, args.group_branches,
                    args.val_ratio, args.split_seed, len(train_dataset), labels=labels,
                    num_classes=args.num_classes if labels is not None else None,
                    pos_class=args.pos_class if labels is not None else 0)
                train_subset = Subset(train_dataset, train_indices)
                val_subset = Subset(train_dataset, val_indices)
            elif _HAS_SKLEARN:
                if args.task == "classification" and train_dataset.has_target:
                    labels = train_dataset.y
                    if labels.ndim > 1 and labels.shape[1] > 1:
                        labels = np.argmax(labels, axis=1)
                    else:
                        labels = labels.flatten()
                    
                    train_indices, val_indices = train_test_split(
                        np.arange(len(train_dataset)), 
                        test_size=val_size, 
                        stratify=labels,
                        random_state=args.split_seed
                    )
                    train_subset = Subset(train_dataset, train_indices)
                    val_subset = Subset(train_dataset, val_indices)
                else:
                    train_indices, val_indices = train_test_split(
                        np.arange(len(train_dataset)), 
                        test_size=val_size, 
                        random_state=args.split_seed
                    )
                    train_subset = Subset(train_dataset, train_indices)
                    val_subset = Subset(train_dataset, val_indices)
            else:
                from torch.utils.data import random_split
                train_subset, val_subset = random_split(
                    train_dataset, 
                    [train_size, val_size],
                    generator=torch.Generator().manual_seed(args.split_seed)
                )
                train_indices = np.asarray(train_subset.indices)
            
        if normalize and len(train_dataset) > 0:
            X = train_dataset.X.numpy()
            if norm_stats is None:
                fit_X = X[train_indices]
                norm_stats = {"mean": fit_X.mean(axis=0, keepdims=True),
                              "std": fit_X.std(axis=0, keepdims=True) + 1e-8}
            train_dataset.X = torch.from_numpy(normalize_features(X, norm_stats))
            train_dataset.norm_stats = norm_stats
            train_dataset.normalize = True
            if getattr(args, "save_scaler", ""):
                os.makedirs(os.path.dirname(os.path.abspath(args.save_scaler)), exist_ok=True)
                np.savez(args.save_scaler, mean=norm_stats["mean"], std=norm_stats["std"])
                print(f"[INFO] Saved norm_stats to {args.save_scaler}")
            
        if args.mode == "train" and len(train_dataset) > 0:
            train_loader = DataLoader(train_subset, batch_size=args.batch_size, shuffle=True,
                                      num_workers=args.num_workers, pin_memory=True)
            val_loader = DataLoader(val_subset, batch_size=args.batch_size, shuffle=False,
                                    num_workers=args.num_workers, pin_memory=True)
        else:
            train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=False,
                                      num_workers=args.num_workers, pin_memory=True)
        
        train_full_loader_for_save = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=False,
                                                num_workers=args.num_workers, pin_memory=True)
    
    test_loader = None
    test_dataset = None
    
    if len(test_files) > 0:
        test_kwargs = build_dataset_kwargs(args, norm_stats=norm_stats, reg_target_names_list=reg_target_names_list if (args.task=="regression" and reg_target_names_list) else None)
        test_kwargs["normalize"] = normalize
        if normalize and norm_stats is None:
            raise ValueError("Normalized inference requires training statistics or --scaler_file")
        test_kwargs["extra_scalar_branches"] = extra_scalar_branches
        if test_kwargs["target_branches"]:
            for file in test_files:
                with uproot.open(file) as root_file:
                    missing_targets = set(test_kwargs["target_branches"]) - set(root_file[args.tree_name].keys())
                if missing_targets:
                    print(f"[INFO] Optional inference targets missing in {file}: {sorted(missing_targets)}; "
                          "processing all inference files without labels (metrics requiring labels are skipped).")
                    test_kwargs["target_branches"] = []
                    break
        test_dataset = ParticleDataset(root_files=test_files, **test_kwargs)
        if args.task == "classification" and test_dataset.has_target:
            validate_classification_targets(test_dataset.y, args.num_classes)
        test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False,
                                 num_workers=args.num_workers, pin_memory=True)
    
    return train_dataset, train_full_loader_for_save, test_dataset, train_loader, val_loader, test_loader, None, None

def train_one_epoch(model, loader, optimizer, criterion, device, task, *, penalty=None, weighted=False, physics=None):

    feature_names = None
    try:
        from utils.utils import _unwrap_dataset
        ds = _unwrap_dataset(loader.dataset)
        if hasattr(ds, 'get_feature_names'):
            feature_names = ds.get_feature_names()
    except Exception:
        pass

    model.train()
    total_loss = 0.0
    total, correct = 0, 0
    
    for batch_idx, batch in enumerate(loader):
        if isinstance(batch, (list, tuple)) and len(batch) >= 2:
            x, y = batch[0], batch[1]
        else:
            raise RuntimeError("Training data must include labels (x, y).")
        
        x = move_input_to_device(x, device)
        y = y.to(device)

        if isinstance(x, dict):
            x_tab = x.get("x_tab")
        else:
            x_tab = x

        if isinstance(x_tab, torch.Tensor) and (torch.isnan(x_tab).any() or torch.isinf(x_tab).any()):
            nan_mask = torch.isnan(x_tab)
            inf_mask = torch.isinf(x_tab)
            problematic_mask = nan_mask | inf_mask
            
            nan_feat_indices = torch.where(nan_mask.any(dim=0))[0]
            inf_feat_indices = torch.where(inf_mask.any(dim=0))[0]
            
            print(f"Warning: Batch {batch_idx} input contains NaN or infinity")
            if len(nan_feat_indices) > 0:
                idx_str = nan_feat_indices.tolist()
                print(f"  Features with NaN: {idx_str}")
                if feature_names is not None:
                    name_str = [feature_names[i] for i in idx_str]
                    print(f"    Corresponding names: {name_str}")
                for feat_idx in nan_feat_indices[:10]:
                    nan_samples = torch.where(nan_mask[:, feat_idx])[0]
                    name = feature_names[feat_idx] if feature_names else str(feat_idx)
                    print(f"    Feature {name}: NaN at samples {nan_samples[:5].tolist()}")
            
            if len(inf_feat_indices) > 0:
                idx_str = inf_feat_indices.tolist()
                print(f"  Features with infinity: {idx_str}")
                if feature_names is not None:
                    name_str = [feature_names[i] for i in idx_str]
                    print(f"    Corresponding names: {name_str}")
                for feat_idx in inf_feat_indices[:10]:
                    inf_samples = torch.where(inf_mask[:, feat_idx])[0]
                    inf_values = x[inf_samples[:3], feat_idx]
                    name = feature_names[feat_idx] if feature_names else str(feat_idx)
                    print(f"    Feature {name}: infinity at samples {inf_samples[:3].tolist()}, values: {inf_values.tolist()}")

            print(f"Warning: Batch {batch_idx} input contains NaN/inf, fixing")
            if len(nan_feat_indices) > 0:
                print(f"  Fixed {nan_mask.sum().item()} NaN values")
            if len(inf_feat_indices) > 0:
                print(f"  Fixed {inf_mask.sum().item()} infinity values")
            
            with torch.no_grad():
                feature_means = torch.zeros(x_tab.shape[1], device=device)
                for feat_idx in range(x_tab.shape[1]):
                    feat_values = x_tab[:, feat_idx]
                    feature_means[feat_idx] = 0.0
                x_tab[problematic_mask] = feature_means.repeat(x_tab.shape[0], 1)[problematic_mask]
            if isinstance(x, dict):
                x["x_tab"] = x_tab
            else:
                x = x_tab
        
        optimizer.zero_grad()
        logits = model(x)
        
        if task == "classification":
            if y.ndim == 2 and y.size(-1) == 1:
                y_ce = y.view(-1).long()
            elif y.ndim == 1:
                y_ce = y.long()
            else:
                y_ce = y.argmax(dim=-1).long()
            
            if torch.isnan(y_ce).any() or torch.isinf(y_ce).any():
                nan_labels = torch.isnan(y_ce)
                inf_labels = torch.isinf(y_ce)
                
                print(f"Warning: Batch {batch_idx} labels contain NaN/inf, fixing")
                
                if len(y_ce) > 0:
                    replacement_label = 0
                    y_ce[nan_labels | inf_labels] = replacement_label
                else:
                    print(f"  Error: No valid labels, skipping batch")
                    continue
                
            event_weights = batch[-1].to(device) if weighted else None
            if weighted:
                from utils.event_weights import classification_loss
                loss = classification_loss(criterion, logits, y_ce, event_weights)
            else:
                loss = criterion(logits, y_ce)
            classification = loss
            if penalty is not None:
                loss = penalty(loss, logits, y_ce, batch[2].to(device))
            if physics is not None:
                indices = batch[-2 if weighted else -1]
                loss = loss + physics(classification, logits, x, y_ce, indices, event_weights)
                if not torch.isfinite(loss):
                    raise ValueError('nonfinite combined physics loss')
            
            if torch.isnan(loss) or torch.isinf(loss):
                print(f"Warning: Batch {batch_idx} loss is NaN/inf, skipping batch")
                continue
                
            preds = logits.argmax(dim=-1)
            correct += (preds == y_ce).sum().item()
            total += y.size(0)
        else:
            if torch.isnan(y).any() or torch.isinf(y).any():
                nan_mask = torch.isnan(y)
                inf_mask = torch.isinf(y)
                
                print(f"Warning: Batch {batch_idx} regression labels contain NaN/inf, fixing")
                
                valid_mask = ~(nan_mask | inf_mask)
                if valid_mask.any():
                    y_mean = y[valid_mask].mean()
                    y[nan_mask | inf_mask] = y_mean
                else:
                    print(f"  Error: No valid labels, skipping batch")
                    continue
            
            loss = criterion(logits, y)
            
            if torch.isnan(loss) or torch.isinf(loss):
                print(f"Warning: Batch {batch_idx} loss is NaN/inf, skipping batch")
                continue
        
        loss.backward()
        
        grad_problematic = False
        for name, param in model.named_parameters():
            if param.grad is not None:
                grad_nan = torch.isnan(param.grad).any()
                grad_inf = torch.isinf(param.grad).any()
                
                if grad_nan or grad_inf:
                    if physics is not None:
                        raise ValueError(f'nonfinite physics training gradient: {name}')
                    print(f"Warning: Gradient for {name} contains {'NaN' if grad_nan else ''}{' and ' if grad_nan and grad_inf else ''}{'inf' if grad_inf else ''}, fixing")
                    
                    param.grad[torch.isnan(param.grad)] = 0.0
                    param.grad[torch.isinf(param.grad)] = 0.0
                    grad_problematic = True
        
        if grad_problematic:
            print(f"  Fixed gradient issues, continuing training")
        
        optimizer.step()
        total_loss += loss.item() * y.size(0)
    
    if total == 0:
        return float('nan'), float('nan')
    
    avg_loss = total_loss / len(loader.dataset)
    acc = (correct / total) if (task == "classification" and total > 0) else None
    return avg_loss, acc

@torch.no_grad()
def evaluate(model, loader, criterion, device, task, pos_class=1, threshold=0.5):
    model.eval()
    total_loss = 0.0
    total, correct = 0, 0
    all_probs = []
    all_labels = []
    for batch in loader:
        if isinstance(batch, (list, tuple)) and len(batch) >= 2:
            x, y = batch[0], batch[1]
        else:
            raise RuntimeError("Evaluation data must include labels (x, y).")
        x = move_input_to_device(x, device)
        y = y.to(device)

        if isinstance(x, dict):
            x_tab = x.get("x_tab")
        else:
            x_tab = x

        if isinstance(x_tab, torch.Tensor) and (torch.isnan(x_tab).any() or torch.isinf(x_tab).any()):
            nan_mask = torch.isnan(x_tab)
            inf_mask = torch.isinf(x_tab)
            problematic_mask = nan_mask | inf_mask
            print(f"Warning: Evaluation data contains NaN/Inf, fixing")
            with torch.no_grad():
                feature_means = torch.zeros(x_tab.shape[1], device=device)
                x_tab[problematic_mask] = feature_means.repeat(x_tab.shape[0], 1)[problematic_mask]
            if isinstance(x, dict):
                x["x_tab"] = x_tab
            else:
                x = x_tab

        logits = model(x)
        if task == "classification":
            if y.ndim == 2 and y.size(-1) == 1:
                y_ce = y.view(-1).long()
            elif y.ndim == 1:
                y_ce = y.long()
            else:
                y_ce = y.argmax(dim=-1).long()
            loss = criterion(logits, y_ce)
            preds = logits.argmax(dim=-1)
            correct += (preds == y_ce).sum().item()
            total += y.size(0)
            probs = torch.softmax(logits, dim=-1)
            all_probs.append(probs.detach().cpu().numpy())
            all_labels.append(y_ce.detach().cpu().numpy())
        else:
            loss = criterion(logits, y)
        total_loss += loss.item() * y.size(0)
    avg_loss = total_loss / len(loader.dataset)
    acc = (correct / total) if (task == "classification" and total > 0) else None
    metrics = dict(loss=avg_loss, acc=acc, auc=None, sig_eff=None, bkg_acc=None, bkg_rej=None, bkg_ratio=None, sig_num=None, bkg_num=None)
    if task == "classification" and len(all_probs) > 0:
        probs = np.concatenate(all_probs, axis=0)
        labels = np.concatenate(all_labels, axis=0)
        
        n_classes = probs.shape[1]
        
        try:
            if n_classes == 2:
                auc = roc_auc_score((labels == pos_class).astype(np.int64), probs[:, pos_class])
                metrics["auc"] = float(auc)
                
                pos_prob = probs[:, pos_class]
                preds_pos = (pos_prob >= threshold).astype(np.int64)
                y_true = (labels == pos_class).astype(np.int64)
            else:
                try:
                    auc = roc_auc_score(labels, probs, multi_class='ovr', average='macro')
                    metrics["auc"] = float(auc)
                except Exception as e:
                    print(f"Warning: Multi-class AUC calculation failed: {e}")
                    metrics["auc"] = float("nan")
                pos_prob = probs[:, pos_class]
                preds_pos = (pos_prob >= threshold).astype(np.int64)
                y_true = (labels == pos_class).astype(np.int64)
            
            TP = np.sum((preds_pos == 1) & (y_true == 1))
            FP = np.sum((preds_pos == 1) & (y_true == 0))
            TN = np.sum((preds_pos == 0) & (y_true == 0))
            FN = np.sum((preds_pos == 0) & (y_true == 1))
            P = max(1, TP + FN)
            N = max(1, TN + FP)
            tpr = TP / P
            fpr = FP / N
            bkgt = TP / (TP + FP) if (TP + FP) > 0 else 0
            
            metrics["sig_eff"] = float(tpr)
            metrics["bkg_acc"] = float(fpr)
            metrics["bkg_rej"] = float(1.0 - fpr)
            metrics["bkg_ratio"] = float(1.0 - bkgt)
            metrics["sig_num"] = float(TP)
            metrics["bkg_num"] = float(FP)
            
        except Exception as e:
            print(f"Warning: Metric calculation failed: {e}")
            metrics["auc"] = float("nan")
            metrics["sig_eff"] = float("nan")
            metrics["bkg_acc"] = float("nan")
            metrics["bkg_rej"] = float("nan")
            metrics["bkg_ratio"] = float("nan")
            metrics["sig_num"] = float("nan")
            metrics["bkg_num"] = float("nan")
            
    return metrics

@torch.no_grad()
def infer_predict(model, loader, device, task, pred_prob=False):
    model.eval()
    preds = []
    for batch in loader:
        if isinstance(batch, (list, tuple)):
            x = batch[0]
        elif isinstance(batch, dict):
            x = batch.get("x", batch.get("features"))
        else:
            x = batch
        x = move_input_to_device(x, device)
        logits = model(x)
        if task == "classification":
            if pred_prob:
                out = torch.softmax(logits, dim=-1)
            else:
                out = torch.argmax(logits, dim=-1)
        else:
            out = logits
        preds.append(out.detach().cpu().numpy())
    if not preds:
        return np.zeros((0,))
    return np.concatenate(preds, axis=0)

@torch.no_grad()
def collect_predictions_from_loader(model, loader, device, task, force_save_prob=True):
    model.eval()
    y_list = []
    pred_class_list = []
    pred_prob_list = []
    pred_value_list = []
    with torch.no_grad():
        for batch in loader:
            if isinstance(batch, (list, tuple)) and len(batch) >= 2:
                x = batch[0]
                y = batch[1]
            elif isinstance(batch, dict):
                x = batch.get("x", batch.get("features"))
                y = batch.get("y", None)
            else:
                x = batch
                y = None

            x = x.to(device)
            if y is not None:
                if isinstance(y, torch.Tensor):
                    y_np = y.detach().cpu().numpy()
                else:
                    y_np = np.asarray(y)
                if y_np.ndim == 2 and y_np.shape[1] == 1:
                    y_np = y_np.reshape(-1)
                y_list.append(y_np)

            logits = model(x)
            if task == "classification":
                probs = torch.softmax(logits, dim=-1).detach().cpu().numpy()
                if probs.ndim == 1:
                    probs = probs.reshape(-1, 1)
                if probs.shape[1] == 1:
                    cls = (probs[:, 0] >= 0.5).astype(np.int64)
                else:
                    cls = np.argmax(probs, axis=1).astype(np.int64)
                pred_class_list.append(cls)
                if force_save_prob:
                    pred_prob_list.append(probs)
            else:
                vals = logits.detach().cpu().numpy()
                if vals.ndim == 2 and vals.shape[1] == 1:
                    vals = vals.reshape(-1)
                pred_value_list.append(vals)
    y_true_all = np.concatenate(y_list, axis=0) if y_list else None
    pred_class_all = np.concatenate(pred_class_list, axis=0) if pred_class_list else None
    pred_prob_all = np.concatenate(pred_prob_list, axis=0) if pred_prob_list else None
    pred_value_all = np.concatenate(pred_value_list, axis=0) if pred_value_list else None

    return y_true_all, pred_class_all, pred_prob_all, pred_value_all

def save_predictions_for_loader(model, loader, args, device, task, tag: str, force_save_prob=True,
                                train_indices=None):
    if loader is None:
        print(f"[WARN] No loader to save for {tag}, skipping.")
        return

    reg_target_names_list = _parse_name_list(getattr(args, "reg_target_names", "") or "")
    reg_pred_name = getattr(args, "reg_pred_name", "pred")

    print(f"[INFO] Collecting and saving predictions for {tag}...")
    y_true_all, pred_class_all, pred_prob_all, pred_value_all = collect_predictions_from_loader(
        model, loader, device, task, force_save_prob=force_save_prob
    )

    if tag == "train":
        y_true_all = None

    ds_for_meta = _unwrap_dataset(loader.dataset)
    train_mask = None
    if train_indices is not None:
        train_mask = np.zeros(len(ds_for_meta), dtype=bool)
        train_mask[np.asarray(train_indices, dtype=np.int64)] = True

    base, ext = os.path.splitext(args.save_pred)
    if ext == "":
        ext = ".root"

    if args.store_root:
        outputs = [(tag, None)]
        if train_mask is not None:
            outputs.extend([("train_subset", train_mask), ("test_subset", ~train_mask)])
        for output_tag, event_mask in outputs:
            save_kwargs = dict(
                tree_name=args.tree_name,
                dataset=ds_for_meta,
                task=task,
                y_true=y_true_all,
                pred_class=pred_class_all if (task == "classification" and pred_class_all is not None) else None,
                pred_prob=pred_prob_all if (task == "classification" and pred_prob_all is not None) else None,
                pred_value=pred_value_all if (task == "regression" and pred_value_all is not None) else None,
                train_mask=train_mask,
                keep_branches_param=args.keep_branches,
                reg_pred_name=reg_pred_name,
                reg_target_names=reg_target_names_list if reg_target_names_list else None,
                extra_trees=args.copy_extra_trees,
                event_mask=event_mask
            )
            if getattr(args, "store_root_per_file", False):
                written_paths = save_split_root(
                    output_root=args.save_pred,
                    output_suffix="_pred" if event_mask is None else f"_{output_tag}",
                    **save_kwargs
                )
                print(f"[INFO] Saved {output_tag} predictions per file to {len(written_paths)} ROOT files")
            else:
                out_root = f"{base}_{output_tag}{ext}"
                save_merged_root(output_root=out_root, **save_kwargs)
                print(f"[INFO] Saved {output_tag} predictions to {out_root}")

def make_train_auc_loader(train_loader, max_samples, seed, batch_size, num_workers):
    if max_samples < 0:
        raise ValueError("--train_auc_max_samples must be non-negative")
    size = len(train_loader.dataset)
    limit = max_samples or size
    selected = np.random.RandomState(seed).permutation(size)[:min(size, limit)]
    return DataLoader(Subset(train_loader.dataset, selected.tolist()), batch_size=batch_size,
                      shuffle=False, num_workers=num_workers, pin_memory=True)


def train_supervised(config):
    from utils.supervised import run_classifier
    return run_classifier(config, train_one_epoch, import_class)


def main():
    if any(arg.split('=', 1)[0] == '--config' for arg in sys.argv[1:]):
        parser = argparse.ArgumentParser(allow_abbrev=False)
        parser.add_argument('--config', required=True, action='append')
        paths = parser.parse_args().config
        if len(paths) != 1:
            parser.error('provide exactly one --config')
        print(json.dumps(train_supervised(json.loads(Path(paths[0]).read_text())), indent=2))
        return
    print("DEBUG:0")
    args = parse_args()
    if args.train_auc_max_samples < 0:
        raise ValueError("--train_auc_max_samples must be non-negative")
    if args.hpo and args.mode != "train":
        raise ValueError("--hpo requires --mode train")
    if args.task == "regression" and not args.hpo and args.early_stop_metric != "loss":
        raise ValueError("Regression early stopping requires --early_stop_metric loss")
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print("DEBUG:1")
    
    # Dynamically load loss
    loss_class = import_class(args.loss_class)
    loss_args = json.loads(args.loss_args)
    criterion = loss_class(**loss_args)
    print(f"Loaded loss: {args.loss_class} with args: {loss_args}")
    print("DEBUG:2")

    train_dataset, train_full_loader_for_save, test_dataset, train_loader, val_loader, test_loader, _, _ = get_datasets_and_loaders(args)
    print("DEBUG:3")

    if args.analyze_feature_separability:
        ref_dataset = train_dataset if train_dataset is not None else test_dataset
        if ref_dataset is not None and len(ref_dataset) > 0:
            feature_names = ref_dataset.get_feature_names()
            X = ref_dataset.X
            y = ref_dataset.y
            out_dir = _save_pred_to_outdir(args.save_pred)
            
            analyze_feature_separability(
                feature_names, X, y,
                pos_class=args.pos_class,
                out_dir=out_dir,
                n_samples=args.fi_samples
            )

    if train_dataset is not None and len(train_dataset) > 0:
        check_data_quality(train_dataset, "Training set")

    ref_ds = train_dataset or test_dataset
    if ref_ds is None or len(ref_ds) == 0:
        print("No data found.")
        return
    in_dim = ref_ds.X.shape[1]
    print(f"Input dimension: {in_dim}")

    if args.hpo:
        run_hyperparameter_search(args, in_dim, train_loader, val_loader, device,
                                  import_class, train_one_epoch, evaluate)
        return

    # Dynamically load model
    model_class = import_class(args.model_class)
    model_args = json.loads(args.model_args)
    model = model_class(in_dim=in_dim, num_classes=args.num_classes, task=args.task, **model_args)
    model = model.to(device)
    if args.load_ckpt and os.path.exists(args.load_ckpt):
        state_dict = torch.load(args.load_ckpt, map_location=device)
        if 'model_state_dict' in state_dict:
            state_dict = state_dict['model_state_dict']
        if list(state_dict.keys())[0].startswith('module.'):
            state_dict = {k[7:]: v for k, v in state_dict.items()}
        model.load_state_dict(state_dict)
        print(f"[INFO] Successfully loaded model weights from {args.load_ckpt}")
    elif args.load_ckpt:
        print(f"[WARN] Checkpoint {args.load_ckpt} not found. Starting training from scratch.")
    print(f"Loaded model: {args.model_class} with args: {model_args}")

    print(f"Model parameter count: {sum(p.numel() for p in model.parameters())}")

    if train_loader is not None:
        for batch in train_loader:
            if isinstance(batch, (list, tuple)) and len(batch) >= 2:
                x, y = batch[0], batch[1]
                x_moved = move_input_to_device(x, device)
                if isinstance(x_moved, dict):
                    x_tab = x_moved.get("x_tab")
                    print(f"First batch input (tab) shape: {x_tab.shape}")
                    try:
                        print(f"First batch input (tab) range: [{x_tab.min().item():.6f}, {x_tab.max().item():.6f}]")
                    except Exception:
                        pass
                else:
                    print(f"First batch input shape: {x_moved.shape}")
                    try:
                        print(f"First batch input range: [{x_moved.min().item():.6f}, {x_moved.max().item():.6f}]")
                    except Exception:
                        pass

                with torch.no_grad():
                    logits = model(x_moved)
                    print(f"First batch output shape: {logits.shape}")
                    try:
                        print(f"First batch output range: [{logits.min().item():.6f}, {logits.max().item():.6f}]")
                    except Exception:
                        pass
                break
    print("DEBUG:4")

    if args.mode == "infer":
        model.load_state_dict(torch.load(args.ckpt, map_location=device))
        model.eval()
        check_model_eval_state(model, note="after loading ckpt")
        loader = test_loader if test_loader is not None else val_loader
        if loader is None:
            print("No validation/test data for evaluation.")
            return

        with torch.no_grad():
            for batch in loader:
                if isinstance(batch, (list, tuple)) and len(batch) >= 1:
                    x0 = batch[0]
                elif isinstance(batch, dict):
                    x0 = batch.get("x", batch.get("features"))
                else:
                    x0 = batch
                if isinstance(x0, dict):
                    x0_t = x0.get("x_tab")
                    if x0_t is None:
                        x0_t = torch.as_tensor(0)
                else:
                    if not isinstance(x0, torch.Tensor):
                        x0_t = torch.from_numpy(np.asarray(x0)).float()
                    else:
                        x0_t = x0.float()
                try:
                    x0_cpu = x0_t.cpu()
                    print(f"[DEBUG] first batch x shape={tuple(x0_cpu.shape)}, mean={float(x0_cpu.mean()):.6f}, std={float(x0_cpu.std()):.6f}")
                except Exception as e:
                    print(f"[WARN] Cannot print first batch stats: {e}")
                break

        if getattr(args, "scaler_file", ""):
            try:
                d = np.load(args.scaler_file)
                print(f"[DEBUG] Using scaler_file {args.scaler_file}: mean.shape={np.asarray(d['mean']).shape}, std.shape={np.asarray(d['std']).shape}")
            except Exception as e:
                print(f"[WARN] Cannot read scaler_file {args.scaler_file}: {e}")
        ds = _unwrap_dataset(loader.dataset)
        has_labels = getattr(ds, "has_target", False)
        if has_labels:
            metrics = evaluate(model, loader, criterion, device, args.task, args.pos_class, args.threshold)
            if args.task == "classification":
                print(f"Infer: loss={metrics['loss']:.4f}, acc={metrics['acc']:.4f}, auc={metrics['auc']:.4f}, "
                      f"sig_eff={metrics['sig_eff']:.4f}, bkg_rej={metrics['bkg_rej']:.4f}, bkg_acc={metrics['bkg_acc']:.4f}, bkg_ratio={metrics['bkg_ratio']:.4f}, Nsig={metrics['sig_num']:.4f}, Nbkg={metrics['bkg_num']:.4f},")
            else:
                print(f"Infer: loss={metrics['loss']:.4f}")

            y_list = []
            pred_class_list = []
            pred_prob_list = []
            pred_value_list = []

            model.eval()
            with torch.no_grad():
                for batch in loader:
                    if isinstance(batch, (list, tuple)) and len(batch) >= 2:
                        x = batch[0]
                        y = batch[1]
                        x = move_input_to_device(x, device)
                        y_np = y.cpu().numpy()
                    elif isinstance(batch, dict):
                        x = batch.get("x", batch.get("features"))
                        x = move_input_to_device(x, device)
                        y = batch.get("y")
                        y_np = y.cpu().numpy() if y is not None else None
                    else:
                        x = move_input_to_device(batch, device)
                        y_np = None

                    logits = model(x)
                    if args.task == "classification":
                        if args.pred_prob:
                            probs = torch.softmax(logits, dim=-1).detach().cpu().numpy()
                            preds_cls = np.argmax(probs, axis=1)
                            pred_prob_list.append(probs)
                            pred_class_list.append(preds_cls)
                        else:
                            preds_cls = torch.argmax(logits, dim=-1).detach().cpu().numpy()
                            pred_class_list.append(preds_cls)
                            if args.store_root:
                                probs = torch.softmax(logits, dim=-1).detach().cpu().numpy()
                                pred_prob_list.append(probs)
                        if y_np is not None:
                            y_list.append(y_np.reshape(-1))
                    else:
                        vals = logits.detach().cpu().numpy()
                        pred_value_list.append(vals)
                        if y_np is not None:
                            y_list.append(y_np.reshape(-1))

            y_true_all = np.concatenate(y_list, axis=0) if y_list else None
            pred_class_all = np.concatenate(pred_class_list, axis=0) if pred_class_list else None
            pred_prob_all = np.concatenate(pred_prob_list, axis=0) if pred_prob_list else None
            pred_value_all = np.concatenate(pred_value_list, axis=0) if pred_value_list else None

            if args.save_pred:
                if args.task == "classification" and pred_class_all is not None:
                    np.save(args.save_pred, pred_class_all)
                    print(f"Infer: Saved predicted classes to {args.save_pred}, shape={pred_class_all.shape}")
                elif args.task == "regression" and pred_value_all is not None:
                    np.save(args.save_pred, pred_value_all)
                    print(f"Infer: Saved regression predictions to {args.save_pred}, shape={pred_value_all.shape}")
                else:
                    print(f"[WARN] No data to save (task={args.task}), skipping save to {args.save_pred}")

        else:
            preds = infer_predict(model, loader, device, args.task, pred_prob=args.pred_prob)
            if args.save_pred:
                np.save(args.save_pred, preds)
                print(f"Infer: Saved predictions to {args.save_pred}, shape={preds.shape}")
            else:
                print(f"Infer: Predictions done, shape={preds.shape} (use --save_pred to save; --pred_prob for probabilities)")

            y_true_all = None
            if args.pred_prob:
                pred_prob_all = preds
                pred_class_all = np.argmax(preds, axis=1) if preds.ndim > 1 else (preds > 0.5).astype(int)
            else:
                pred_prob_all = None
                pred_class_all = preds

            pred_value_all = None

        out_loader_for_save = loader
    else:
        os.makedirs(os.path.dirname(os.path.abspath(args.ckpt)), exist_ok=True)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

        train_auc_loader = None
        if args.plot_metrics and args.plot_train_auc and args.task == "classification" and train_loader is not None:
            train_auc_loader = make_train_auc_loader(train_loader, args.train_auc_max_samples,
                                                    args.split_seed, args.batch_size, args.num_workers)
        train_aucs = []
        best_epoch = None
        train_losses = []
        val_losses = []
        val_aucs = []
        signal_efficiencies = []
        background_rejections = []
        background_acceptances = []
        background_ratio = []
        background_num = []
        signal_num = []
        best_val = float("inf")
        best_auc = -1.0
        early_stop_counter = 0

        for epoch in range(1, args.epochs + 1):
            if train_loader is None:
                print("No training data.")
                break
            epoch_start = time.time()
            tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer, criterion, device, args.task)
            train_losses.append(tr_loss)
            if train_auc_loader is not None:
                was_training = model.training
                try:
                    train_metrics = evaluate(model, train_auc_loader, criterion, device,
                                             args.task, args.pos_class, args.threshold)
                    train_aucs.append(train_metrics["auc"] if train_metrics["auc"] is not None else float("nan"))
                finally:
                    model.train(was_training)

            if val_loader is not None and len(val_loader.dataset) > 0:
                metrics = evaluate(model, val_loader, criterion, device, args.task, args.pos_class, args.threshold)
                val_losses.append(metrics["loss"])
                val_aucs.append(metrics["auc"] if metrics["auc"] is not None else float("nan"))
                signal_efficiencies.append(metrics["sig_eff"] if metrics["sig_eff"] is not None else float("nan"))
                background_rejections.append(metrics["bkg_rej"] if metrics["bkg_rej"] is not None else float("nan"))
                background_acceptances.append(metrics["bkg_acc"] if metrics["bkg_acc"] is not None else float("nan"))
                background_ratio.append(metrics["bkg_ratio"] if metrics["bkg_ratio"] is not None else float("nan"))
                background_num.append(metrics["bkg_num"] if metrics["bkg_num"] is not None else float("nan"))
                signal_num.append(metrics["sig_num"] if metrics["sig_num"] is not None else float("nan"))
            else:
                val_losses.append(tr_loss)
                val_aucs.append(float("nan"))
                signal_efficiencies.append(float("nan"))
                background_rejections.append(float("nan"))
                background_acceptances.append(float("nan"))
                background_ratio.append(float("nan"))
                background_num.append(float("nan"))
                signal_num.append(float("nan"))

            if args.task == "classification":
                loss_improved = (val_losses[-1] < best_val - args.early_stop_min_delta)
                auc_improved = (np.isfinite(val_aucs[-1]) and val_aucs[-1] > best_auc + args.early_stop_min_delta)
                if args.early_stop_metric == "loss":
                    is_better = loss_improved
                elif args.early_stop_metric == "auc":
                    is_better = auc_improved
            else:
                is_better = val_losses[-1] < best_val - args.early_stop_min_delta
            epoch_end = time.time()
            epoch_time = epoch_end - epoch_start

            if args.task == "classification":
                print(f"Epoch {epoch}: train_loss={tr_loss:.4f}, train_acc={tr_acc:.4f} | "
                      f"val_loss={val_losses[-1]:.4f}, val_auc={val_aucs[-1]:.4f}, "
                      f"Nsig={signal_num[-1]:.4f}, Nbkg={background_num[-1]:.4f}, "
                      f"sig_eff={signal_efficiencies[-1]:.4f}, bkg_rej={background_rejections[-1]:.4f}, bkg_ratio={background_ratio[-1]:.4f}"
                      f"time={epoch_time:.2f}s")
            else:
                print(f"Epoch {epoch}: train_loss={tr_loss:.4f} | val_loss={val_losses[-1]:.4f} | time={epoch_time:.2f}s")

            if is_better:
                best_val = min(best_val, val_losses[-1])
                if args.task == "classification" and np.isfinite(val_aucs[-1]):
                    best_auc = max(best_auc, val_aucs[-1])
                torch.save(model.state_dict(), args.ckpt)
                best_epoch = epoch
                early_stop_counter = 0
            else:
                early_stop_counter += 1
                if val_loader is not None and args.early_stop_patience > 0 and early_stop_counter >= args.early_stop_patience:
                    print(f"Early stopping triggered after {epoch} epochs (no improvement for {args.early_stop_patience} consecutive epochs).")
                    break

        print("Training finished, best weights saved to:", args.ckpt)
        val_roc = train_roc = threshold_point = None
        y_true = y_score = None
        if (args.plot_metrics or args.plot_roc) and val_loader is not None and args.task == "classification" and best_epoch is not None:
            from sklearn.metrics import roc_curve, auc
            model.load_state_dict(torch.load(args.ckpt, map_location=device))
            y_true, _, y_score, _ = collect_predictions_from_loader(model, val_loader, device, "classification")
            if y_true is not None and y_score is not None:
                y_true = np.argmax(y_true, axis=1) if y_true.ndim == 2 and y_true.shape[1] > 1 else y_true.reshape(-1)

                def make_roc(labels, scores):
                    binary = (labels == args.pos_class).astype(int)
                    score = scores[:, args.pos_class]
                    valid = np.isfinite(score)
                    if np.unique(binary[valid]).size < 2:
                        return None, None
                    fpr, tpr, _ = roc_curve(binary[valid], score[valid])
                    selected = score[valid] >= args.threshold
                    truth = binary[valid].astype(bool)
                    point = (float(selected[~truth].mean()), float(selected[truth].mean()))
                    return (fpr, tpr, float(auc(fpr, tpr))), point

                val_roc, threshold_point = make_roc(y_true, y_score)
                if train_auc_loader is not None:
                    train_y, _, train_score, _ = collect_predictions_from_loader(model, train_auc_loader, device, "classification")
                    if train_y is not None and train_score is not None:
                        train_y = np.argmax(train_y, axis=1) if train_y.ndim == 2 and train_y.shape[1] > 1 else train_y.reshape(-1)
                        train_roc, _ = make_roc(train_y, train_score)

        if args.plot_metrics:
            out_dir_for_plots = _save_pred_to_outdir(args.save_pred)
            plot_training_metrics(
                train_losses, val_losses, val_aucs,
                signal_efficiencies, background_rejections, background_acceptances, background_ratio,
                out_dir=out_dir_for_plots, train_aucs=train_aucs if train_auc_loader is not None else None,
                val_roc=val_roc, train_roc=train_roc, best_epoch=best_epoch, threshold_point=threshold_point
            )
            print(f"Saved training metrics PNG and PDF to {out_dir_for_plots or '.'}")

        if args.plot_roc and y_true is not None and y_score is not None:
            out_dir_for_plots = _save_pred_to_outdir(args.save_pred) or "."
            class_names = ['Signal', 'Background1', 'Background2'] if args.num_classes == 3 else None
            plot_roc_and_distribution(y_true, y_score, out_dir=out_dir_for_plots,
                                      prefix="best_", class_names=class_names)
            print("[INFO] ROC and score distribution plots generated for best epoch.")

        if args.analyze_feature_importance and val_loader is not None:
            val_dataset = _unwrap_dataset(val_loader.dataset)
            feature_names = val_dataset.get_feature_names()
            X_val = val_dataset.X
            out_dir_for_plots = _save_pred_to_outdir(args.save_pred)
            fi = analyze_feature_importance(
                model, feature_names, X_val,
                device=device.type,
                n_samples=args.fi_samples,
                target_class=args.pos_class,
                out_dir=out_dir_for_plots
            )
            if fi is not None:
                print("[INFO] Feature importance analysis done.")
        if args.analyze_feature_correlation and val_loader is not None:
            val_dataset = _unwrap_dataset(val_loader.dataset)
            feature_names = val_dataset.get_feature_names()
            X_val = val_dataset.X
            out_dir_for_plots = _save_pred_to_outdir(args.save_pred)
            fi2 = analyze_feature_correlation(
                feature_names, X_val,
                n_samples=args.fi_samples,
                max_features=args.corr_max_features,
                method='pearson',   # or 'spearman'
                out_dir=out_dir_for_plots
            )
            if fi2 is not None:
                print("[INFO] Feature correlation analysis done.")
        if args.analyze_target_correlation and val_loader is not None:
            val_dataset = _unwrap_dataset(val_loader.dataset)
            if hasattr(val_dataset, 'extra_data') and val_dataset.extra_data is not None:
                feature_names = val_dataset.get_feature_names()
                X_val = val_dataset.X
                target_names = getattr(val_dataset, 'extra_scalar_branches', [])
                if not target_names:
                    print("[WARN] No extra_scalar_branches defined, skip target correlation.")
                else:
                    target_data = val_dataset.extra_data
                    out_dir_for_plots = _save_pred_to_outdir(args.save_pred)
                    fi3 = analyze_correlation_with_target(
                        feature_names, X_val,
                        target_names, target_data,
                        out_dir=out_dir_for_plots,
                        n_samples=args.fi_samples,
                        method='pearson'
                    )
                    if fi3 is not None:
                        print("[INFO] Target correlation analysis done.")
            else:
                print("[WARN] No extra branches loaded for target correlation. Please specify --target_corr_branches.")

    if args.store_root:
        if os.path.exists(args.ckpt):
            model.load_state_dict(torch.load(args.ckpt, map_location=device))
        else:
            print(f"[WARN] Checkpoint {args.ckpt} not found, using current model weights for prediction.")

        model.eval()
        save_predictions_for_loader(model, test_loader, args, device, args.task, tag="infer", force_save_prob=args.pred_prob)

        if args.mode == "train" and train_full_loader_for_save is not None:
            save_predictions_for_loader(model, train_full_loader_for_save, args, device, args.task,
                                        tag="train", force_save_prob=True,
                                        train_indices=train_loader.dataset.indices)

if __name__ == "__main__":
    main()
