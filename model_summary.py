import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import tensorflow as tf
from tensorflow.keras.models import Model
import seaborn as sns
from sklearn.manifold import TSNE
from scipy.ndimage import zoom


def test_imports():
    print("model_summary updated")


# ============================================================
# HELPER: print all layer names so you can inspect the model
# ============================================================
def print_layer_names(model):
    for i, layer in enumerate(model.layers):
        try:
            shape = str(layer.output.shape)
        except AttributeError:
            shape = "unknown"
        print(f"{i:3d}  {layer.name:40s}  {shape}")


# ============================================================
# 1. TEMPORAL FILTERS — frequency sensitivity via FFT
# ============================================================
def extract_temporal_filters(model, sfreq=100, layer_name=None, plot=True):
    """
    Extracts the temporal convolution filters from EEGNet's first conv layer
    and computes their FFT to reveal frequency band sensitivity.

    Parameters
    ----------
    model      : trained EEGNet model
    sfreq      : sampling frequency in Hz (THINGS-EEG2 = 100 Hz)
    layer_name : name of temporal conv layer (None = auto-detect)
    plot       : whether to plot

    Returns
    -------
    filters    : raw filter weights (timepoints, n_filters)
    fft_power  : FFT power spectrum per filter
    freqs      : frequency axis in Hz
    """
    if layer_name is None:
        for layer in model.layers:
            if 'conv2d' in layer.name.lower() and 'depthwise' not in layer.name.lower():
                layer_name = layer.name
                break
    print(f"Extracting temporal filters from layer: {layer_name}")

    weights = model.get_layer(layer_name).get_weights()[0]
    # EEGNet conv shape: (1, timepoints, 1, n_filters) — squeeze to (timepoints, n_filters)
    filters = weights.squeeze()
    if filters.ndim == 1:
        filters = filters[:, np.newaxis]

    n_timepoints, n_filters = filters.shape

    # FFT
    fft_power = np.abs(np.fft.rfft(filters, axis=0)) ** 2
    freqs     = np.fft.rfftfreq(n_timepoints, d=1.0 / sfreq)

    bands = {
        'Delta\n(0-4Hz)':  (0,   4),
        'Theta\n(4-8Hz)':  (4,   8),
        'Alpha\n(8-13Hz)': (8,  13),
        'Beta\n(13-30Hz)': (13, 30),
        'Gamma\n(30+Hz)':  (30, sfreq / 2),
    }

    if plot:
        fig, axes = plt.subplots(1, 2, figsize=(16, 5))

        # Left: raw filter waveforms
        ax = axes[0]
        time_ms = np.linspace(0, n_timepoints / sfreq * 1000, n_timepoints)
        for i in range(n_filters):
            ax.plot(time_ms, filters[:, i], alpha=0.7, label=f'Filter {i+1}')
        ax.set_xlabel('Time (ms)')
        ax.set_ylabel('Weight')
        ax.set_title('Temporal Filter Waveforms')
        ax.legend(fontsize=8)
        ax.axhline(0, color='black', linewidth=0.5)

        # Right: FFT power spectrum
        ax = axes[1]
        for i in range(n_filters):
            ax.plot(freqs, fft_power[:, i], alpha=0.7, label=f'Filter {i+1}')

        band_colors = ['#d4e6f1', '#d5f5e3', '#fdebd0', '#f9ebea', '#f0e6ff']
        for (band_name, (flo, fhi)), color in zip(bands.items(), band_colors):
            ax.axvspan(flo, min(fhi, freqs[-1]), alpha=0.3, color=color, label=band_name)

        ax.set_xlabel('Frequency (Hz)')
        ax.set_ylabel('Power')
        ax.set_title('Temporal Filter Frequency Sensitivity (FFT)')
        ax.legend(fontsize=7, ncol=2)

        plt.tight_layout()
        plt.show()

    return filters, fft_power, freqs


# ============================================================
# 2. SPATIAL FILTERS — which channels/electrodes matter most
# ============================================================
def extract_spatial_filters(model, channel_names=None, layer_name=None, plot=True):
    """
    Extracts depthwise spatial filter weights — tells you which EEG
    channels contributed most to classification.

    Parameters
    ----------
    model         : trained EEGNet model
    channel_names : list of channel name strings e.g. ['Fp1', 'Fz', ...]
                    (None = use integer indices)
    layer_name    : name of depthwise conv layer (None = auto-detect)
    plot          : whether to plot

    Returns
    -------
    spatial_filters : array of shape (n_channels, n_spatial_filters)
    """
    if layer_name is None:
        for layer in model.layers:
            if 'depthwise' in layer.name.lower():
                layer_name = layer.name
                break
    print(f"Extracting spatial filters from layer: {layer_name}")

    weights = model.get_layer(layer_name).get_weights()[0]
    print(f"Raw spatial filter shape: {weights.shape}")

    # shape is (n_channels, 1, n_temporal_filters, n_spatial_filters)
    # flatten all filter dimensions together
    n_channels      = weights.shape[0]
    n_filters       = weights.shape[2] * weights.shape[3]
    spatial_filters = weights.reshape(n_channels, n_filters)
    print(f"Spatial filters shape after reshape: {spatial_filters.shape}")

    if channel_names is None:
        channel_names = [f'Ch{i}' for i in range(n_channels)]

    if plot:
        fig, axes = plt.subplots(1, n_filters, figsize=(6 * n_filters, 5))
        if n_filters == 1:
            axes = [axes]

        for i, ax in enumerate(axes):
            weights_i = spatial_filters[:, i]
            colors    = ['#e74c3c' if w > 0 else '#3498db' for w in weights_i]
            bars      = ax.barh(channel_names, np.abs(weights_i), color=colors)
            ax.set_title(f'Spatial Filter {i+1}\n(red=positive, blue=negative)')
            ax.set_xlabel('|Weight|')
            ax.invert_yaxis()

            for bar, w in zip(bars, weights_i):
                ax.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height() / 2,
                        f'{w:+.3f}', va='center', fontsize=7)

        plt.suptitle('Spatial Filters — Channel Importance', fontsize=13, fontweight='bold')
        plt.tight_layout()
        plt.show()

    return spatial_filters


# ============================================================
# 3. GRAD-CAM — per-trial heatmap over channels × time
# ============================================================
def compute_gradcam(model, x_samples, class_indices, layer_name=None):
    """
    Computes Grad-CAM heatmaps showing which timepoints drove the
    model's decision for each sample.

    Parameters
    ----------
    model         : trained EEGNet model
    x_samples     : input EEG array, shape (n_samples, channels, timepoints, 1)
    class_indices : list of true class indices for each sample
    layer_name    : target layer for Grad-CAM (None = auto-detect last conv)

    Returns
    -------
    heatmaps : array of shape (n_samples, channels, timepoints)
    """
    if layer_name is None:
        for layer in reversed(model.layers):
            if 'conv' in layer.name.lower():
                layer_name = layer.name
                break
    print(f"Computing Grad-CAM using layer: {layer_name}")

    grad_model = Model(
        inputs=model.inputs,
        outputs=[model.get_layer(layer_name).output, model.output]
    )

    n_channels   = x_samples.shape[1]
    n_timepoints = x_samples.shape[2]
    heatmaps     = []

    for i, (sample, class_idx) in enumerate(zip(x_samples, class_indices)):
        sample_tensor = tf.convert_to_tensor(sample[np.newaxis], dtype=tf.float32)

        with tf.GradientTape() as tape:
            conv_output, predictions = grad_model(sample_tensor)
            loss = predictions[:, class_idx]

        grads        = tape.gradient(loss, conv_output)
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

        conv_output = conv_output[0]
        heatmap     = conv_output @ pooled_grads[..., tf.newaxis]
        heatmap     = tf.squeeze(heatmap).numpy()
        heatmap     = np.maximum(heatmap, 0)  # ReLU

        # heatmap is 1D (n_filters,) — tile across channels then zoom to target shape
        if heatmap.ndim == 1:
            heatmap = np.tile(heatmap, (n_channels, 1))  # (n_channels, n_filters)

        target_shape = (n_channels, n_timepoints)
        if heatmap.shape != target_shape:
            zoom_factors = (target_shape[0] / heatmap.shape[0],
                            target_shape[1] / heatmap.shape[1])
            heatmap = zoom(heatmap, zoom_factors)

        heatmaps.append(heatmap)

    return np.array(heatmaps)


def plot_gradcam(heatmaps, x_samples, class_names, channel_names=None, n_examples=3, sfreq=100, times=None):
    """
    Plots Grad-CAM heatmaps overlaid on raw EEG for a few example trials.
    """
    n_channels   = x_samples.shape[1]
    n_timepoints = x_samples.shape[2]
    
    # use real times if provided, convert to ms
    if times is not None:
        time_ms = np.array(times) * 1000
    else:
        time_ms = np.linspace(0, n_timepoints / sfreq * 1000, n_timepoints)
    
    t_start, t_end = time_ms[0], time_ms[-1]

    if channel_names is None:
        channel_names = [f'Ch{i}' for i in range(n_channels)]

    n_examples = min(n_examples, len(heatmaps))
    fig, axes  = plt.subplots(n_examples, 2, figsize=(16, 4 * n_examples))
    if n_examples == 1:
        axes = [axes]

    for i in range(n_examples):
        eeg     = x_samples[i, :, :, 0]
        heatmap = heatmaps[i]

        
    
        # add colorbar
        
        
        # mark stimulus onset
        axes[i][0].axvline(0, color='white', linestyle='--', alpha=0.7, linewidth=1)
        axes[i][1].axvline(0, color='cyan',  linestyle='--', alpha=0.7, linewidth=1)

        axes[i][0].imshow(eeg, aspect='auto', cmap='RdBu_r',
                      extent=[t_start, t_end, n_channels, 0])
        axes[i][0].set_title(f'Sample {i+1} — Raw EEG ({class_names[i]})')
        axes[i][0].set_xlabel('Time (ms)')
        axes[i][0].set_ylabel('Channel')
        axes[i][0].set_yticks(range(n_channels))
        axes[i][0].set_yticklabels(channel_names, fontsize=7)

        im = axes[i][1].imshow(heatmap, aspect='auto', cmap='hot',
                            extent=[t_start, t_end, n_channels, 0])
        plt.colorbar(im, ax=axes[i][1], label='Grad-CAM Activation')

        axes[i][1].imshow(heatmap, aspect='auto', cmap='hot',
                            extent=[t_start, t_end, n_channels, 0])
        axes[i][1].set_title(f'Sample {i+1} — Grad-CAM ({class_names[i]})')
        axes[i][1].set_xlabel('Time (ms)')
        axes[i][1].set_ylabel('Channel')
        axes[i][1].set_yticks(range(n_channels))
        axes[i][1].set_yticklabels(channel_names, fontsize=7)

    plt.suptitle('Grad-CAM: Channel × Time Importance', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.show()


# ============================================================
# 4. PERMUTATION IMPORTANCE — true per-channel importance
# ============================================================
def channel_importance_permutation(model, x_samples, y_true_int, channel_names=None, plot=True):
    """
    Computes channel importance by zeroing out one channel at a time
    and measuring the drop in accuracy. More reliable than Grad-CAM
    for channel-level attribution.

    Parameters
    ----------
    model         : trained EEGNet model
    x_samples     : input EEG (n_samples, channels, timepoints, 1)
    y_true_int    : true integer class labels (n_samples,)
    channel_names : list of channel name strings (None = use indices)
    plot          : whether to plot

    Returns
    -------
    importance : array of shape (n_channels,) — accuracy drop per channel
    """
    n_channels = x_samples.shape[1]

    if channel_names is None:
        channel_names = [f'Ch{i}' for i in range(n_channels)]

    # baseline accuracy
    baseline_preds = np.argmax(model.predict(x_samples, verbose=0), axis=1)
    baseline_acc   = np.mean(baseline_preds == y_true_int)
    print(f"Baseline accuracy: {baseline_acc:.4f}")

    importance = []
    for ch in range(n_channels):
        x_permuted         = x_samples.copy()
        x_permuted[:, ch, :, :] = 0  # zero out channel
        preds = np.argmax(model.predict(x_permuted, verbose=0), axis=1)
        acc   = np.mean(preds == y_true_int)
        drop  = baseline_acc - acc
        importance.append(drop)
        print(f"  {channel_names[ch]:6s}: accuracy drop = {drop:+.4f}")

    importance = np.array(importance)

    if plot:
        fig, ax = plt.subplots(figsize=(7, 6))
        colors  = ['#e74c3c' if v > 0 else '#3498db' for v in importance]
        ax.barh(channel_names, importance, color=colors)
        ax.axvline(0, color='black', linewidth=0.8)
        ax.set_xlabel('Accuracy Drop (higher = more important)')
        ax.set_title('Channel Importance\n(Permutation — zeroing out one channel at a time)')
        ax.invert_yaxis()
        plt.tight_layout()
        plt.show()

    return importance


# ============================================================
# 5. FEATURE SPACE — t-SNE of learned embeddings
# ============================================================
def plot_feature_space(model, x_data, y_labels, le, method='tsne', layer_name=None):
    """
    Extracts embeddings from the penultimate layer and plots them
    in 2D using t-SNE to visualize category clustering.

    Parameters
    ----------
    model      : trained EEGNet model
    x_data     : input EEG (n_samples, channels, timepoints, 1)
    y_labels   : integer class labels (n_samples,)
    le         : fitted LabelEncoder (for category names)
    method     : 'tsne' (umap not supported)
    layer_name : penultimate layer name (None = auto-detect)

    Returns
    -------
    embeddings : 2D array of shape (n_samples, 2)
    """
    if layer_name is None:
        for layer in reversed(model.layers[:-1]):
            if 'flatten' in layer.name.lower() or 'dense' in layer.name.lower():
                layer_name = layer.name
                break
        if layer_name is None:
            layer_name = model.layers[-2].name

    print(f"Extracting embeddings from layer: {layer_name}")

    embedding_model = Model(inputs=model.inputs,
                            outputs=model.get_layer(layer_name).output)
    embeddings_raw  = embedding_model.predict(x_data, verbose=0)

    if embeddings_raw.ndim > 2:
        embeddings_raw = embeddings_raw.reshape(len(embeddings_raw), -1)

    print(f"Reducing {embeddings_raw.shape[1]}-dim embeddings to 2D with t-SNE...")
    reducer       = TSNE(n_components=2, random_state=42, perplexity=30)
    embeddings_2d = reducer.fit_transform(embeddings_raw)

    category_names = le.classes_
    n_categories   = len(category_names)
    cmap           = plt.cm.get_cmap('tab20', n_categories)

    fig, ax = plt.subplots(figsize=(10, 8))
    for i, cat in enumerate(category_names):
        mask = y_labels == i
        ax.scatter(embeddings_2d[mask, 0], embeddings_2d[mask, 1],
                   color=cmap(i), label=cat, alpha=0.6, s=15)

    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=9)
    ax.set_title('Learned Feature Space (t-SNE)\nEach point = one EEG trial', fontsize=13)
    ax.set_xlabel('t-SNE dim 1')
    ax.set_ylabel('t-SNE dim 2')
    plt.tight_layout()
    plt.show()

    return embeddings_2d


# ============================================================
# 6. TIMEPOINT IMPORTANCE — average Grad-CAM over all trials
# ============================================================
def plot_timepoint_importance(heatmaps, channel_names=None, sfreq=100, times=None):
    """
    Averages Grad-CAM heatmaps across all trials to show which
    timepoints are globally most important for classification.
    Useful for identifying ERP components like N170, P300.

    Parameters
    ----------
    heatmaps      : output of compute_gradcam(), shape (n_samples, channels, timepoints)
    channel_names : list of channel name strings (None = use indices)
    sfreq         : sampling frequency in Hz
    """
    mean_heatmap         = heatmaps.mean(axis=0)       # (channels, timepoints)
    timepoint_importance = mean_heatmap.mean(axis=0)   # (timepoints,)

    n_channels   = mean_heatmap.shape[0]
    n_timepoints = mean_heatmap.shape[1]

    if times is not None:
        time_ms = np.array(times) * 1000
    else:
        time_ms = np.linspace(0, n_timepoints / sfreq * 1000, n_timepoints)

    if channel_names is None:
        channel_names = [f'Ch{i}' for i in range(n_channels)]

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(time_ms, timepoint_importance, color='#e74c3c', linewidth=2)
    ax.fill_between(time_ms, timepoint_importance, alpha=0.3, color='#e74c3c')
    ax.set_xlabel('Time (ms)')
    ax.set_ylabel('Mean Grad-CAM Activation')
    ax.set_title('Timepoint Importance\n(averaged across all trials and channels)')

    for label, t in [('N170', 170), ('P300', 300)]:
        if t < time_ms[-1]:
            ax.axvline(t, color='gray', linestyle='--', alpha=0.7)
            ax.text(t + 5, ax.get_ylim()[1] * 0.9, label, fontsize=9, color='gray')

    plt.tight_layout()
    plt.show()

    return timepoint_importance


# ============================================================
# 7. MASTER FUNCTION — run all extractions at once
# ============================================================
def extract_all(model, x_data, y_true_int, y_pred_int, le,
                channel_names=None, sfreq=100,
                gradcam_n_examples=3,
                feature_method='tsne', times=None):
    """
    Runs all interpretability extractions and plots them.

    Parameters
    ----------
    model              : trained EEGNet model
    x_data             : EEG input (n_samples, channels, timepoints, 1)
    y_true_int         : true integer class labels
    y_pred_int         : predicted integer class labels
    le                 : fitted LabelEncoder
    channel_names      : list of channel name strings
    sfreq              : sampling frequency in Hz
    gradcam_n_examples : how many example trials to plot for Grad-CAM
    feature_method     : 'tsne'
    """
    print("\n" + "="*60)
    print("1. TEMPORAL FILTERS")
    print("="*60)
    filters, fft_power, freqs = extract_temporal_filters(model, sfreq=sfreq)

    print("\n" + "="*60)
    print("2. SPATIAL FILTERS")
    print("="*60)
    spatial_filters = extract_spatial_filters(model, channel_names=channel_names)

    print("\n" + "="*60)
    print("3. GRAD-CAM")
    print("="*60)
    heatmaps    = compute_gradcam(model, x_data, y_true_int)
    class_names = le.inverse_transform(y_true_int[:gradcam_n_examples])
    plot_gradcam(heatmaps[:gradcam_n_examples], x_data[:gradcam_n_examples],
                 class_names, channel_names=channel_names, sfreq=sfreq, times=times)

    print("\n" + "="*60)
    print("4. TIMEPOINT IMPORTANCE")
    print("="*60)
    timepoint_importance = plot_timepoint_importance(heatmaps, channel_names=channel_names, sfreq=sfreq, times=times)

    print("\n" + "="*60)
    print("5. CHANNEL IMPORTANCE (PERMUTATION)")
    print("="*60)
    channel_importance = channel_importance_permutation(model, x_data, y_true_int,
                                                        channel_names=channel_names)

    print("\n" + "="*60)
    print("6. FEATURE SPACE")
    print("="*60)
    embeddings = plot_feature_space(model, x_data, y_true_int, le, method=feature_method)

    return {
        'temporal_filters':     filters,
        'fft_power':            fft_power,
        'freqs':                freqs,
        'spatial_filters':      spatial_filters,
        'heatmaps':             heatmaps,
        'timepoint_importance': timepoint_importance,
        'channel_importance':   channel_importance,
        'embeddings':           embeddings,
    }