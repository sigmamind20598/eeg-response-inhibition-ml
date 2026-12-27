"""
Interview-Grade EEG Classifier: PyTorch EEGNet vs. CSP + LDA/SVM (LOSO CV)
==========================================================================
- Primary mode: Automatically downloads public PhysioNet EEG Motor Movement/Imagery
  data via MNE-Python (EEGBCI) — zero unpublished lab data exposed.
- Offline fallback: Generates reproducible multi-subject, multi-channel epoched EEG
  if network download is unavailable.
- Validation: Strict Leave-One-Subject-Out (LOSO) cross-validation to prevent
  subject leakage across train/test splits.
- Models compared:
    1. CSP + Linear Discriminant Analysis (LDA) — classic BCI gold standard
    2. CSP + RBF SVM
    3. EEGNet (compact PyTorch spatial/depthwise-separable CNN)
"""

import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
import mne
from mne.decoding import CSP


class EEGNet(nn.Module):
    """Compact PyTorch implementation of EEGNet (Lawhern et al., 2018)."""

    def __init__(self, n_channels: int, n_times: int, n_classes: int = 2, f1: int = 8, d: int = 2, dropout: float = 0.25):
        super().__init__()
        f2 = f1 * d
        self.block1 = nn.Sequential(
            nn.Conv2d(1, f1, kernel_size=(1, 32), padding=(0, 16), bias=False),
            nn.BatchNorm2d(f1),
            nn.Conv2d(f1, f2, kernel_size=(n_channels, 1), groups=f1, bias=False),
            nn.BatchNorm2d(f2),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 4)),
            nn.Dropout(dropout),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(f2, f2, kernel_size=(1, 16), padding=(0, 8), groups=f2, bias=False),
            nn.Conv2d(f2, f2, kernel_size=(1, 1), bias=False),
            nn.BatchNorm2d(f2),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 8)),
            nn.Dropout(dropout),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, 1, n_channels, n_times)
            flat_dim = self.block2(self.block1(dummy)).numel()
        self.classifier = nn.Linear(flat_dim, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        x = x.flatten(1)
        return self.classifier(x)


def load_physionet_eegbci(subjects: list[int], runs: list[int] = [4, 8, 12]):
    """Load and bandpass-filter public PhysioNet EEGBCI motor-execution/imagery epochs."""
    X_all, y_all, groups = [], [], []
    for subj in subjects:
        fnames = mne.datasets.eegbci.load_data(subj, runs, verbose=False)
        raws = [mne.io.read_raw_edf(f, preload=True, verbose=False) for f in fnames]
        raw = mne.concatenate_raws(raws)
        mne.datasets.eegbci.standardize(raw)
        raw.filter(7.0, 30.0, fir_design="firwin", verbose=False)
        events, event_id = mne.events_from_annotations(raw, event_id=dict(T1=0, T2=1), verbose=False)
        epochs = mne.Epochs(
            raw, events, event_id, tmin=0.0, tmax=2.0, baseline=None, preload=True, verbose=False
        )
        # Subsample timepoints for fast CPU training
        data = epochs.get_data(copy=True)[:, :, ::2]
        labels = epochs.events[:, -1]
        X_all.append(data)
        y_all.append(labels)
        groups.append(np.full(len(labels), subj))
    return np.concatenate(X_all), np.concatenate(y_all), np.concatenate(groups)


def make_synthetic_epoched_eeg(n_subjects: int = 5, trials_per_subj: int = 60, n_ch: int = 16, n_times: int = 160):
    """Offline fallback: reproducible multi-subject epoched EEG with class-specific mu/beta bursts."""
    rng = np.random.default_rng(42)
    t = np.linspace(0, 2.0, n_times)
    X_all, y_all, groups = [], [], []
    for subj in range(1, n_subjects + 1):
        subj_offset = rng.normal(0, 0.3, size=(n_ch, 1))
        for i in range(trials_per_subj):
            label = i % 2
            sig = rng.normal(0, 0.8, size=(n_ch, n_times)) + subj_offset
            # Inject 10 Hz mu + 20 Hz beta modulation on frontal/central channels
            freq = 10.0 if label == 0 else 20.0
            burst = np.sin(2 * np.pi * freq * t) * (0.9 if label == 1 else 0.7)
            sig[:6, :] += burst
            X_all.append(sig)
            y_all.append(label)
            groups.append(subj)
    return np.array(X_all, dtype=np.float32), np.array(y_all), np.array(groups)


def train_eval_eegnet(X_tr, y_tr, X_te, y_te, epochs: int = 12, lr: float = 1e-3):
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X_tr_t = torch.tensor(X_tr[:, None, :, :], dtype=torch.float32)
    y_tr_t = torch.tensor(y_tr, dtype=torch.long)
    X_te_t = torch.tensor(X_te[:, None, :, :], dtype=torch.float32).to(device)

    loader = DataLoader(TensorDataset(X_tr_t, y_tr_t), batch_size=32, shuffle=True)
    model = EEGNet(n_channels=X_tr.shape[1], n_times=X_tr.shape[2]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()

    model.train()
    for _ in range(epochs):
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            loss_fn(model(bx), by).backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        probs = torch.softmax(model(X_te_t), dim=1)[:, 1].cpu().numpy()
    preds = (probs >= 0.5).astype(int)
    return accuracy_score(y_te, preds), roc_auc_score(y_te, probs)


def main():
    parser = argparse.ArgumentParser(description="LOSO EEG Benchmark: PyTorch EEGNet vs CSP+LDA/SVM")
    parser.add_argument("--synthetic", action="store_true", help="Force synthetic offline fallback")
    parser.add_argument("--subjects", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    args = parser.parse_args()

    if args.synthetic:
        X, y, groups = make_synthetic_epoched_eeg()
        print("Loaded synthetic multi-subject epoched EEG dataset.")
    else:
        try:
            X, y, groups = load_physionet_eegbci(args.subjects)
            print(f"Loaded real PhysioNet EEGBCI dataset: {X.shape}, subjects={args.subjects}")
        except Exception as e:
            print(f"Could not download PhysioNet EEGBCI ({e}); falling back to synthetic EEG.")
            X, y, groups = make_synthetic_epoched_eeg()

    results = {"CSP + LDA": [], "CSP + SVM (RBF)": [], "EEGNet (PyTorch)": []}
    unique_subjs = np.unique(groups)
    print(f"\nRunning Leave-One-Subject-Out (LOSO) CV across {len(unique_subjs)} subjects...\n")

    for subj in unique_subjs:
        tr, te = groups != subj, groups == subj
        X_tr, y_tr, X_te, y_te = X[tr], y[tr], X[te], y[te]

        # 1. CSP + LDA
        pipe_lda = Pipeline([("csp", CSP(n_components=4, log=True, norm_trace=False)), ("lda", LinearDiscriminantAnalysis())])
        pipe_lda.fit(X_tr, y_tr)
        p_lda = pipe_lda.predict_proba(X_te)[:, 1]
        results["CSP + LDA"].append((accuracy_score(y_te, p_lda >= 0.5), roc_auc_score(y_te, p_lda)))

        # 2. CSP + SVM
        pipe_svm = Pipeline([("csp", CSP(n_components=4, log=True, norm_trace=False)), ("svm", SVC(kernel="rbf", probability=True, random_state=42))])
        pipe_svm.fit(X_tr, y_tr)
        p_svm = pipe_svm.predict_proba(X_te)[:, 1]
        results["CSP + SVM (RBF)"].append((accuracy_score(y_te, p_svm >= 0.5), roc_auc_score(y_te, p_svm)))

        # 3. PyTorch EEGNet
        acc_nn, auc_nn = train_eval_eegnet(X_tr, y_tr, X_te, y_te)
        results["EEGNet (PyTorch)"].append((acc_nn, auc_nn))
        print(f"  Held-out Subject {subj}: EEGNet Acc={acc_nn:.3f}, AUC={auc_nn:.3f}")

    print("\n=== Mean Leave-One-Subject-Out (LOSO) Results ===")
    for name, scores in results.items():
        accs = [s[0] for s in scores]
        aucs = [s[1] for s in scores]
        print(f"  {name:<18s} | Acc: {np.mean(accs):.3f} ± {np.std(accs):.3f} | ROC-AUC: {np.mean(aucs):.3f} ± {np.std(aucs):.3f}")


if __name__ == "__main__":
    main()
