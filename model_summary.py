import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import TwoSlopeNorm
import tensorflow as tf
from tensorflow.keras.models import Model
import seaborn as sns
from sklearn.manifold import TSNE
from umap import UMAP  # pip install umap-learn


# ============================================================
# HELPER: print all layer names so you can inspect the model
# ============================================================
def print_layer_names(model):
    for i, layer in enumerate(model.layers):
        print(f"{i:3d}  {layer.name:40s}  {str(layer.output_shape)}")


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
    filters    : raw filter weights (timepoints, 1, n_filters)
    fft_power  : FFT power spectrum per filter
    freqs      : frequency axis in Hz
    """
    # Auto-detect first Conv2D layer (temporal filters)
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

    # Frequency band boundaries
    bands = {
        'Delta\n(0-4Hz)':  (0,  4),
        'Theta\n(4-8Hz)':  (4,  8),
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

        # Shade frequency bands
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
    channel_names : list of channel name strings, e.g. ['Fp1', 'Fz', ...]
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
    # EEGNet depthwise shape: (n_channels, 1, 1, n_spatial_filters)
    spatial_filters = weights.squeeze()
    if spatial_filters.ndim == 1:
        spatial_filters = spatial_filters[:, np.newaxis]

    n_channels, n_filters = spatial_filters.shape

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

            # Annotate with signed value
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
    Computes Grad-CAM heatmaps showing which channels × timepoints
    drove the model's decision for each sample.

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

    heatmaps = []
    for i, (sample, class_idx) in enumerate(zip(x_samples, class_indices)):
        sample_tensor = tf.convert_to_tensor(sample[np.newaxis], dtype=tf.float32)

        with tf.GradientTape() as tape:
            conv_output, predictions = grad_model(sample_tensor)
            loss = predictions[:, class_idx]

        grads       = tape.gradient(loss, conv_output)
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))  # average over batch/spatial dims

        conv_output  = conv_output[0]
        heatmap      = conv_output @ pooled_grads[..., tf.newaxis]
        heatmap      = tf.squeeze(heatmap).numpy()
        heatmap      = np.maximum(heatmap, 0)  # ReLU

        # Resize to (channels, timepoints) if needed
        heatmap = np.resize(heatmap, (x_samples.shape[1], x_samples.shape[2]))
        heatmaps.append(heatmap)

    return np.array(heatmaps)


def plot_gradcam(heatmaps, x_samples, class_names, channel_names=None, n_examples=3, sfreq=100):
    """
    Plots Grad-CAM heatmaps overlaid on raw EEG for a few example trials.
    """
    n_channels  = x_samples.shape[1]
    n_timepoints = x_samples.shape[2]
    time_ms     = np.linspace(0, n_timepoints / sfreq * 1000, n_timepoints)

    if channel_names is None:
        channel_names = [f'Ch{i}' for i in range(n_channels)]

    n_examples = min(n_examples, len(heatmaps))
    fig, axes  = plt.subplots(n_examples, 2, figsize=(16, 4 * n_examples))
    if n_examples == 1:
        axes = [axes]

    for i in range(n_examples):
        eeg     = x_samples[i, :, :, 0]
        heatmap = heatmaps[i]

        # Raw EEG
        axes[i][0].imshow(eeg, aspect='auto', cmap='RdBu_r',
                          extent=[0, time_ms[-1], n_channels, 0])
        axes[i][0].set_title(f'Sample {i+1} — Raw EEG ({class_names[i]})')
        axes[i][0].set_xlabel('Time (ms)')
        axes[i][0].set_ylabel('Channel')
        axes[i][0].set_yticks(range(n_channels))
        axes[i][0].set_yticklabels(channel_names, fontsize=7)

        # Grad-CAM heatmap
        axes[i][1].imshow(heatmap, aspect='auto', cmap='hot',
                          extent=[0, time_ms[-1], n_channels, 0])
        axes[i][1].set_title(f'Sample {i+1} — Grad-CAM ({class_names[i]})')
        axes[i][1].set_xlabel('Time (ms)')
        axes[i][1].set_ylabel('Channel')
        axes[i][1].set_yticks(range(n_channels))
        axes[i][1].set_yticklabels(channel_names, fontsize=7)

    plt.suptitle('Grad-CAM: Channel × Time Importance', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.show()


# ============================================================
# 4. FEATURE SPACE — t-SNE / UMAP of learned embeddings
# ============================================================
def plot_feature_space(model, x_data, y_labels, le, method='tsne', layer_name=None):
    """
    Extracts embeddings from the penultimate layer and plots them
    in 2D using t-SNE or UMAP to visualize category clustering.

    Parameters
    ----------
    model      : trained EEGNet model
    x_data     : input EEG (n_samples, channels, timepoints, 1)
    y_labels   : integer class labels (n_samples,)
    le         : fitted LabelEncoder (for category names)
    method     : 'tsne' or 'umap'
    layer_name : penultimate layer name (None = auto-detect)

    Returns
    -------
    embeddings : 2D array of shape (n_samples, 2)
    """
    if layer_name is None:
        # Use the layer just before the final dense/output layer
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

    # Flatten if needed
    if embeddings_raw.ndim > 2:
        embeddings_raw = embeddings_raw.reshape(len(embeddings_raw), -1)

    # Reduce to 2D
    print(f"Reducing {embeddings_raw.shape[1]}-dim embeddings to 2D with {method.upper()}...")
    if method == 'tsne':
        reducer    = TSNE(n_components=2, random_state=42, perplexity=30)
    else:
        reducer    = UMAP(n_components=2, random_state=42)

    embeddings_2d = reducer.fit_transform(embeddings_raw)

    # Plot
    category_names = le.classes_
    n_categories   = len(category_names)
    cmap           = plt.cm.get_cmap('tab20', n_categories)

    fig, ax = plt.subplots(figsize=(10, 8))
    for i, cat in enumerate(category_names):
        mask = y_labels == i
        ax.scatter(embeddings_2d[mask, 0], embeddings_2d[mask, 1],
                   color=cmap(i), label=cat, alpha=0.6, s=15)

    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=9)
    ax.set_title(f'Learned Feature Space ({method.upper()})\nEach point = one EEG trial', fontsize=13)
    ax.set_xlabel(f'{method.upper()} dim 1')
    ax.set_ylabel(f'{method.upper()} dim 2')
    plt.tight_layout()
    plt.show()

    return embeddings_2d


# ============================================================
# 5. TIMEPOINT IMPORTANCE — average Grad-CAM over all trials
# ============================================================
def plot_timepoint_importance(heatmaps, sfreq=100):
    """
    Averages Grad-CAM heatmaps across all trials to show which
    timepoints are globally most important for classification.
    Useful for identifying ERP components like N170, P300.

    Parameters
    ----------
    heatmaps : output of compute_gradcam(), shape (n_samples, channels, timepoints)
    sfreq    : sampling frequency in Hz
    """
    mean_heatmap     = heatmaps.mean(axis=0)          # (channels, timepoints)
    timepoint_importance = mean_heatmap.mean(axis=0)  # average over channels too
    channel_importance   = mean_heatmap.mean(axis=1)  # average over time

    n_timepoints = mean_heatmap.shape[1]
    time_ms      = np.linspace(0, n_timepoints / sfreq * 1000, n_timepoints)

    fig, axes = plt.subplots(1, 2, figsize=(14, 4))

    # Timepoint importance
    axes[0].plot(time_ms, timepoint_importance, color='#e74c3c', linewidth=2)
    axes[0].fill_between(time_ms, timepoint_importance, alpha=0.3, color='#e74c3c')
    axes[0].set_xlabel('Time (ms)')
    axes[0].set_ylabel('Mean Grad-CAM Activation')
    axes[0].set_title('Timepoint Importance\n(averaged across all trials and channels)')

    # Mark common ERP components
    for label, t in [('N170', 170), ('P300', 300)]:
        if t < time_ms[-1]:
            axes[0].axvline(t, color='gray', linestyle='--', alpha=0.7)
            axes[0].text(t + 5, axes[0].get_ylim()[1] * 0.9, label, fontsize=9, color='gray')

    # Channel importance
    axes[1].barh(range(len(channel_importance)), channel_importance, color='#3498db')
    axes[1].set_xlabel('Mean Grad-CAM Activation')
    axes[1].set_ylabel('Channel index')
    axes[1].set_title('Channel Importance\n(averaged across all trials and timepoints)')
    axes[1].invert_yaxis()

    plt.tight_layout()
    plt.show()

    return timepoint_importance, channel_importance


# ============================================================
# 6. MASTER FUNCTION — run all extractions at once
# ============================================================
def extract_all(model, x_data, y_true_int, y_pred_int, le,
                channel_names=None, sfreq=100,
                gradcam_n_examples=3,
                feature_method='tsne'):
    """
    Runs all interpretability extractions and plots them.

    Parameters
    ----------
    model            : trained EEGNet model
    x_data           : EEG input (n_samples, channels, timepoints, 1)
    y_true_int       : true integer class labels
    y_pred_int       : predicted integer class labels
    le               : fitted LabelEncoder
    channel_names    : list of channel name strings
    sfreq            : sampling frequency in Hz
    gradcam_n_examples : how many example trials to plot for Grad-CAM
    feature_method   : 'tsne' or 'umap' for feature space plot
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
    heatmaps = compute_gradcam(model, x_data, y_true_int)
    class_names = le.inverse_transform(y_true_int[:gradcam_n_examples])
    plot_gradcam(heatmaps[:gradcam_n_examples], x_data[:gradcam_n_examples],
                 class_names, channel_names=channel_names, sfreq=sfreq)

    print("\n" + "="*60)
    print("4. TIMEPOINT & CHANNEL IMPORTANCE")
    print("="*60)
    timepoint_importance, channel_importance = plot_timepoint_importance(heatmaps, sfreq=sfreq)

    print("\n" + "="*60)
    print("5. FEATURE SPACE")
    print("="*60)
    embeddings = plot_feature_space(model, x_data, y_true_int, le, method=feature_method)

    return {
        'temporal_filters':       filters,
        'fft_power':              fft_power,
        'freqs':                  freqs,
        'spatial_filters':        spatial_filters,
        'heatmaps':               heatmaps,
        'timepoint_importance':   timepoint_importance,
        'channel_importance':     channel_importance,
        'embeddings':             embeddings,
    }


# ============================================================
# Example usage
# ============================================================
if __name__ == "__main__":
    # After running train_eegnet():
    #   model, history, le, results = train_eegnet(...)

    predicted_indices = np.argmax(model.predict(x_test), axis=1)
    true_indices      = np.argmax(y_test, axis=1)

    channel_names = ['Fp1','Fp2','F3','F4','C3','C4','P3','P4',
                     'O1','O2','F7','F8','T7','T8','P7','P8','Fz']  # adjust to your montage

    results_interp = extract_all(
        model=model,
        x_data=x_test,
        y_true_int=true_indices,
        y_pred_int=predicted_indices,
        le=le,
        channel_names=channel_names,
        sfreq=100,
        gradcam_n_examples=3,
        feature_method='tsne'
    )