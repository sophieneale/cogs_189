# THINGS-EEG2 Image Category Classification Using a Modernized EEGNet Deep Learning Model

This project trains and evaluates a modernized EEGNet deep learning model to classify image categories from EEG brain signals recorded while participants viewed images from the THINGS-EEG2 dataset. The original EEGNet implementation has been adapted for compatibility with TensorFlow 2 and modern Python on Apple Silicon (M-series Macs).

---

## Dataset

**THINGS-EEG2** is a large-scale EEG dataset in which participants viewed images drawn from the THINGS object concept database while EEG was recorded.

- **Training set**: 16,740 image concepts, each presented once per subject (4 EEG trials per image concept)
- **Test set**: 200 image concepts, each presented 80 times per subject (enabling trial averaging for clean evaluation)
- **EEG**: 17 channels, 100 timepoints per trial (epoch window: -200ms to 790ms relative to stimulus onset)
- **Subjects**: Multiple subjects available; models can be trained per-subject or aggregated


Each `.npy` file contains a dictionary with the key `preprocessed_eeg_data`, storing a 4D array of shape `(n_stimuli, n_trials, n_channels, n_timepoints)`.

### Category Filtering

Categories were selected if they met the following criteria:
- **25 or more** training image concepts
- **3 or more** test image concepts

This yields **7 categories**: animal, clothing, food, musical instrument, sports equipment, tool, vehicle.

---

## Model Architecture

**EEGNet** (Lawhern et al., 2018) is a compact convolutional neural network designed specifically for EEG-based brain-computer interface decoding. It is notable for its small parameter count and neurophysiologically interpretable architecture.

The architecture consists of three main blocks:

**1. Temporal Convolution**
A standard 2D convolution across time that learns spectral filters — analogous to bandpass filtering. The learned filters can be analyzed via FFT to reveal which frequency bands (delta, theta, alpha, beta, gamma) the model relies on.

**2. Depthwise Spatial Convolution**
A depthwise convolution across EEG channels that learns a spatial filter for each temporal filter. This directly learns which electrodes are most informative, making the weights interpretable as a spatial importance map across the scalp.

**3. Separable Convolution**
A depthwise separable convolution that learns temporal dynamics after spatial filtering, efficiently capturing how filtered signals evolve over time.

The final classification layer uses softmax over the 7 category outputs.

## Project Files

| File | Description |
|---|---|
| `eegnet_pipeline.py` | Full training pipeline — loads data, builds model, trains, evaluates, and returns results |
| `EEGModels_new.py` | Modernized EEGNet architecture adapted for TensorFlow 2 and Apple Silicon |
| `model_summary.py` | Interpretability analyses — temporal filters, spatial filters, Grad-CAM, permutation channel importance, t-SNE feature space |

---

## Interpretability Analyses

After training, the following analyses can be extracted via `extract_all()` in `model_summary.py`:

- **Temporal filter FFT** — frequency band sensitivity of learned convolutional filters
- **Spatial filters** — per-channel weights from the depthwise convolution layer
- **Grad-CAM** — per-trial heatmaps over channels × time showing which timepoints drove each classification decision
- **Timepoint importance** — Grad-CAM averaged across all trials, with ERP component markers (N170, P300)
- **Permutation channel importance** — accuracy drop when each channel is zeroed out, indicating electrode-level contribution
- **t-SNE feature space** — 2D projection of learned trial embeddings, visualizing category clustering

---

## References

Lawhern, V. J., Solon, A. J., Waytowich, N. R., Gordon, S. M., Hung, C. P., & Lance, B. J. (2018). EEGNet: A compact convolutional neural network for EEG-based brain–computer interfaces. *Journal of Neural Engineering*, 15(5), 056013.

Gifford, A. T., Cichy, R. M., et al. (2022). THINGS-EEG2: A large-scale EEG dataset for human visual object recognition research. *NeuroImage*.
