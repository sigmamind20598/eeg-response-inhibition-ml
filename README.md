# EEG Response Inhibition & Motor-Imagery Benchmark (`PyTorch EEGNet` vs `CSP + LDA/SVM`)

An interview-grade **MNE-Python + PyTorch** EEG classification benchmark comparing classic spatial-filtering BCI pipelines against a compact deep neural network using strict **Leave-One-Subject-Out (LOSO)** cross-validation.

> **Privacy Note:** Zero unpublished lab data is included. By default, `eegnet_loso.py` downloads public **PhysioNet EEG Motor Movement/Imagery (EEGBCI)** recordings via `mne.datasets.eegbci` (with a reproducible synthetic multi-subject fallback via `--synthetic`).

## Models Compared (LOSO Cross-Validation)
- **CSP + LDA** (Common Spatial Patterns + Linear Discriminant Analysis)
- **CSP + SVM (RBF)**
- **EEGNet (PyTorch)** — compact depthwise-separable spatial/temporal CNN

## Quick Start
```bash
pip install -r requirements.txt

# Real public PhysioNet EEGBCI data (Subjects 1–5)
python eegnet_loso.py

# Fast offline synthetic check
python eegnet_loso.py --synthetic

# Original spectral band-power baseline (Proactive vs. Reactive Stop)
python train_classifier.py
```

## Author
**Sarthak Singh** — PhD Scholar in Cognitive Neuroscience, IIT Delhi | B.Tech CSE | MA Clinical Psychology
