import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import ks_2samp
from pathlib import Path
from matplotlib.ticker import MaxNLocator

def plot_custom_feature(feature_name, y_true, y_pred, df, train_mask):
    try:
        if feature_name not in df.columns:
            print(f"Feature '{feature_name}' not found, skipping analysis")
            return
        y_true = np.asarray(y_true).reshape(-1)
        y_pred = np.asarray(y_pred).reshape(-1)
        if train_mask is None:
            train_mask = np.zeros_like(y_true, dtype=bool)
        else:
            train_mask = np.asarray(train_mask).astype(bool).reshape(-1)

        tp_mask = (y_true == 1) & (y_pred == 1)
        fp_mask = (y_true == 0) & (y_pred == 1)
        tn_mask = (y_true == 0) & (y_pred == 0)
        fn_mask = (y_true == 1) & (y_pred == 0)

        plt.figure(figsize=(18, 6))
        plt.suptitle(f"Feature Analysis: {feature_name}", y=1.01)

        plt.subplot(1, 3, 1)
        plt.hist(df.loc[y_true == 1, feature_name], bins=150, density=True, alpha=0.6,
                 label=f'Signal ({int(sum(y_true==1)):,})')
        plt.hist(df.loc[y_true == 0, feature_name], bins=150, density=True, alpha=0.6,
                 label=f'Background ({int(sum(y_true==0)):,})')
        plt.xlabel(feature_name); plt.ylabel('Normalized Event number'); plt.legend(); plt.title('True Distribution')

        plt.subplot(1, 3, 2)
        plt.hist(df.loc[y_pred == 1, feature_name], bins=150, density=True, alpha=0.5,
                 label=f'Pred Signal ({int(sum(y_pred==1)):,})')
        plt.hist(df.loc[y_pred == 0, feature_name], bins=150, density=True, alpha=0.5,
                 label=f'Pred Background ({int(sum(y_pred==0)):,})')
        plt.xlabel(feature_name); plt.ylabel('Normalized Event number'); plt.legend(); plt.title('Predicted Distribution')

        plt.subplot(1, 3, 3)
        if sum(tp_mask) > 0:
            plt.hist(df.loc[tp_mask, feature_name], bins=150, alpha=0.6, color='green',
                     label=f'Signal ({int(sum(tp_mask)):,})')
        if sum(fp_mask) > 0:
            plt.hist(df.loc[fp_mask, feature_name], bins=150, alpha=0.6, color='red',
                     label=f'Background ({int(sum(fp_mask)):,})')
        plt.xlabel(feature_name); plt.ylabel('Event number'); plt.legend()
        sig_eff = (sum(tp_mask) / max(1, sum(y_true == 1))) if (sum(y_true == 1) > 0) else 0.0
        denom = (sum(tp_mask) + sum(fp_mask))
        bkg_ratio = (sum(fp_mask) / denom) if denom > 0 else 0.0
        plt.title(f'Predicted Signal Composition\n(Signal Eff={sig_eff:.1%}, BKG ratio={bkg_ratio:.1%})')

        train_df = df[train_mask]
        val_df = df[~train_mask]
        train_pred_split = y_pred[train_mask]
        val_pred_split = y_pred[~train_mask]
        train_signal = train_df.loc[train_pred_split == 1, feature_name].dropna()
        val_signal = val_df.loc[val_pred_split == 1, feature_name].dropna()
        train_bkg = train_df.loc[train_pred_split == 0, feature_name].dropna()
        val_bkg = val_df.loc[val_pred_split == 0, feature_name].dropna()

        ks_results = []
        for (data1, data2, name) in [
            (train_signal, val_signal, "Signal"),
            (train_bkg, val_bkg, "Bkg")
        ]:
            if len(data1) > 10 and len(data2) > 10:
                stat, p = ks_2samp(data1, data2)
                ks_results.append(f"{name} Kolmogorov-Smirnov test: p={p:.3f}")
            else:
                ks_results.append(f"{name} KS: insufficient samples")

        plt.gcf().text(
            0.5, 0.915, '\n'.join(ks_results),
            ha='center', fontsize=9, bbox={'facecolor':'white', 'alpha':0.5}
        )

        plt.tight_layout()
        out_name = f"test_{feature_name}_decomposed.png"
        plt.savefig(out_name, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Generated decomposition plot: {out_name}")
    except Exception as e:
        print(f"Feature {feature_name} decomposition failed: {str(e)}")

def plot_training_metrics(train_losses, val_losses, val_aucs, signal_efficiencies,
                          background_rejections, background_acceptances, background_ratio,
                          out_dir=None, *, train_aucs=None, val_roc=None, train_roc=None,
                          best_epoch=None, threshold_point=None):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    blue, orange, green = "#4C72B0", "#DD845A", "#55A868"

    def series(ax, values, label, color, smooth=False):
        if values is None:
            return
        values = np.asarray(values, dtype=float).reshape(-1)
        if not len(values) or not np.isfinite(values).any():
            return
        values = np.where(np.isfinite(values), values, np.nan)
        x = np.arange(1, len(values) + 1)
        if smooth:
            ax.plot(x, values, color=color, linewidth=1, alpha=0.35)
            ema = np.full(len(values), np.nan)
            previous = np.nan
            for i, value in enumerate(values):
                if not np.isfinite(value):
                    previous = np.nan
                else:
                    previous = value if not np.isfinite(previous) else 0.3 * value + 0.7 * previous
                    ema[i] = previous
            ax.plot(x, ema, color=color, linewidth=1.8, label=label)
        else:
            ax.plot(x, values, color=color, linewidth=1.6, label=label)

    series(axes[0, 0], train_losses, "Training loss", blue, True)
    series(axes[0, 0], val_losses, "Validation loss", orange, True)
    series(axes[0, 1], val_aucs, "Validation AUC", orange)
    series(axes[0, 1], train_aucs, "Training AUC (optimistic)", blue)
    series(axes[1, 0], signal_efficiencies, "Signal efficiency", blue)
    series(axes[1, 0], background_rejections, "Background rejection", orange)
    if background_ratio is not None:
        series(axes[1, 0], 1 - np.asarray(background_ratio, dtype=float), "Signal purity", green)
    for ax in (axes[0, 0], axes[0, 1], axes[1, 0]):
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True, min_n_ticks=1))
        if best_epoch is not None and np.isfinite(best_epoch) and best_epoch > 0:
            ax.axvline(best_epoch, color="0.35", linestyle="--", linewidth=1)
    if best_epoch is not None and np.isfinite(best_epoch) and best_epoch > 0:
        axes[0, 0].annotate(f"Best epoch {int(best_epoch)}", (best_epoch, 0.98),
                            xycoords=("data", "axes fraction"), xytext=(4, -4),
                            textcoords="offset points", va="top", fontsize=9)
    ax = axes[1, 1]
    ax.plot([0, 1], [0, 1], "--", color="0.6", linewidth=1, label="Chance")
    for roc, label, color, style in ((val_roc, "Validation ROC", orange, "-"),
                                     (train_roc, "Training ROC (optimistic)", blue, "--")):
        if roc is not None:
            fpr, tpr, auc = roc
            fpr = np.asarray(fpr, dtype=float).reshape(-1)
            tpr = np.asarray(tpr, dtype=float).reshape(-1)
            if fpr.shape != tpr.shape:
                raise ValueError("ROC coordinates must have matching lengths")
            valid = np.isfinite(fpr) & np.isfinite(tpr)
            if valid.any():
                ax.plot(np.where(valid, fpr, np.nan), np.where(valid, tpr, np.nan),
                        color=color, linestyle=style, linewidth=2,
                        label=f"{label} (AUC = {auc:.3f})")
    if threshold_point is not None:
        point = np.asarray(threshold_point, dtype=float)
        if point.shape == (2,) and np.isfinite(point).all():
            ax.scatter(*point, color=orange, s=36, zorder=4, clip_on=False, label="locked threshold")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    for ax, title, xlabel, ylabel in zip(axes.flat,
            ("Loss", "AUC vs epoch", "Efficiency vs epoch", "ROC curve"),
            ("Epoch", "Epoch", "Epoch", "Background acceptance"),
            ("Loss", "AUC", "Rate", "Signal efficiency")):
        ax.set_title(title, fontsize=11, fontweight="normal")
        ax.set_xlabel(xlabel, fontsize=10); ax.set_ylabel(ylabel, fontsize=10)
        ax.tick_params(labelsize=9); ax.grid(alpha=0.25, linestyle=":")
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(frameon=False, fontsize=9)
    outp = Path(out_dir) if out_dir else Path(".")
    if out_dir and outp.suffix:
        outp = outp.parent
    outp.mkdir(parents=True, exist_ok=True)
    try:
        fig.savefig(outp / "training_metrics.png", dpi=300)
        fig.savefig(outp / "training_metrics.pdf")
    finally:
        plt.close(fig)

def plot_roc_curve(y_true, y_score, out_path=None, title="ROC Curve", pos_label=1):
    from sklearn.metrics import roc_curve, auc
    import matplotlib.pyplot as plt

    fpr, tpr, _ = roc_curve(y_true, y_score, pos_label=pos_label)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(8,6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Background Acceptance')
    plt.ylabel('Signal Efficiency')
    plt.title(title)
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)

    if out_path:
        plt.savefig(out_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"[INFO] ROC curve saved to {out_path}")
    else:
        plt.show()

def plot_score_distribution(y_true, y_score, out_path=None, title="Score Distribution", bins=50):
    import matplotlib.pyplot as plt
    import numpy as np

    pos_scores = y_score[y_true == 1]
    neg_scores = y_score[y_true == 0]

    plt.figure(figsize=(8,6))
    plt.hist(pos_scores, bins=bins, alpha=0.6, label=f'Signal', color='blue', density=True)
    plt.hist(neg_scores, bins=bins, alpha=0.6, label=f'Background', color='red', density=True)
    # plt.hist(pos_scores, bins=bins, alpha=0.6, label=f'Signal (N={len(pos_scores)})', color='blue', density=True)
    # plt.hist(neg_scores, bins=bins, alpha=0.6, label=f'Background (N={len(neg_scores)})', color='red', density=True)
    plt.xlabel('Predicted Score (probability of positive class)')
    plt.ylabel('Density')
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)

    if out_path:
        plt.savefig(out_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"[INFO] Score distribution saved to {out_path}")
    else:
        plt.show()

def plot_multiclass_score_distribution(y_true, y_score, out_path=None, title="Score Distribution", bins=50, class_names=None):
    """
    Plot score distribution for multiclass classification.
    For each class, plot the distribution of its predicted probability,
    grouped by the true class (all classes shown in the same subplot).

    Parameters
    ----------
    y_true : array-like
        True labels (integers)
    y_score : array-like
        Predicted probabilities of shape (n_samples, n_classes)
    out_path : str or None
        Path to save the plot
    title : str
        Plot title
    bins : int
        Number of histogram bins
    class_names : list or None
        List of class names for legend
    """
    import matplotlib.pyplot as plt
    import numpy as np

    y_score = np.asarray(y_score)
    y_true = np.asarray(y_true).flatten()

    if y_score.ndim == 1:
        # Binary classification case
        plot_score_distribution(y_true, y_score, out_path, title, bins)
        return

    n_classes = y_score.shape[1]
    unique_classes = np.unique(y_true)
    # If some classes missing in y_true, still keep all n_classes

    if class_names is None:
        class_names = [f'Class {i}' for i in range(n_classes)]
    elif len(class_names) < n_classes:
        class_names = [f'Class {i}' for i in range(n_classes)]

    # Determine subplot grid
    n_cols = min(3, n_classes)
    n_rows = (n_classes + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6*n_cols, 5*n_rows))
    if n_classes == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    # Use a color map for true classes
    cmap = plt.cm.tab10(np.linspace(0, 1, n_classes))

    for i in range(n_classes):
        ax = axes[i]
        scores = y_score[:, i]  # predicted probability for class i

        # For each true class, plot its score distribution
        for k in range(n_classes):
            mask = (y_true == k)
            if np.sum(mask) == 0:
                continue
            ax.hist(scores[mask], bins=bins, alpha=0.5,
                    label=f'{class_names[k]} (N={np.sum(mask)})',
                    color=cmap[k], density=True)

        ax.set_xlabel(f'Predicted Probability for {class_names[i]}')
        ax.set_ylabel('Density')
        ax.set_title(f'Class {i}: {class_names[i]}')
        ax.legend()
        ax.grid(True, alpha=0.3)

    # Hide empty subplots
    for i in range(n_classes, len(axes)):
        axes[i].axis('off')

    plt.suptitle(title, fontsize=14, y=1.02)
    plt.tight_layout()

    if out_path:
        plt.savefig(out_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"[INFO] Multi-class score distribution saved to {out_path}")
    else:
        plt.show()

def plot_multiclass_roc_curve(y_true, y_score, out_path=None, title="Multiclass ROC Curves", class_names=None):
    """
    Plot ROC curves for multiclass classification (one-vs-rest).
    """
    from sklearn.metrics import roc_curve, auc
    import matplotlib.pyplot as plt
    import numpy as np

    y_score = np.asarray(y_score)
    y_true = np.asarray(y_true).flatten()

    n_classes = y_score.shape[1]

    if class_names is None:
        class_names = [f'Class {i}' for i in range(n_classes)]
    elif len(class_names) < n_classes:
        class_names = [f'Class {i}' for i in range(n_classes)]

    plt.figure(figsize=(10, 8))

    colors = plt.cm.tab10(np.linspace(0, 1, n_classes))

    for i in range(n_classes):
        y_binary = (y_true == i).astype(int)
        fpr, tpr, _ = roc_curve(y_binary, y_score[:, i])
        roc_auc = auc(fpr, tpr)

        plt.plot(fpr, tpr, color=colors[i], lw=2,
                label=f'Class {i}: {class_names[i]} (AUC = {roc_auc:.3f})')

    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate (Background Acceptance)')
    plt.ylabel('True Positive Rate (Signal Efficiency)')
    plt.title(title)
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)

    if out_path:
        plt.savefig(out_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"[INFO] Multiclass ROC curves saved to {out_path}")
    else:
        plt.show()

def plot_roc_and_distribution(y_true, y_score, out_dir=None, prefix="", pos_label=1, class_names=None):
    """
    Plot ROC curve and score distribution for both binary and multiclass.
    """
    if out_dir is None:
        out_dir = "."
    import os
    os.makedirs(out_dir, exist_ok=True)

    y_score = np.asarray(y_score)
    y_true = np.asarray(y_true).flatten()

    if y_score.ndim == 2 and y_score.shape[1] > 1:
        roc_path = os.path.join(out_dir, f"{prefix}roc_curve_multiclass.png")
        dist_path = os.path.join(out_dir, f"{prefix}score_distribution_multiclass.png")

        plot_multiclass_roc_curve(y_true, y_score, roc_path, class_names=class_names)
        plot_multiclass_score_distribution(y_true, y_score, dist_path, class_names=class_names)
    else:
        if y_score.ndim == 2 and y_score.shape[1] == 1:
            y_score = y_score.flatten()
        roc_path = os.path.join(out_dir, f"{prefix}roc_curve.png")
        dist_path = os.path.join(out_dir, f"{prefix}score_distribution.png")
        plot_roc_curve(y_true, y_score, roc_path, pos_label=pos_label)
        plot_score_distribution(y_true, y_score, dist_path)
