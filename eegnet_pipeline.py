import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_NUM_INTEROP_THREADS'] = '1'
os.environ['TF_NUM_INTRAOP_THREADS'] = '1'

import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam
import seaborn as sns
import EEGModels_new as em  # adjust to your actual import

# Memory growth — after tf import
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)

def test_imports():
    print("Testing imports...")

def train_eegnet(
    train_df,                          # dataframe with 'index' and 'category' columns (training)
    test_df,                           # dataframe with 'index' and 'category' columns (test)
    subjects,                          # list of subject IDs e.g. ['01', '02'] or ['01']
    data_path="THINGS_EEG2",
    channels=None,                     # list of channel indices to use, None = all channels
    categories=None,                   # list of category names to include, None = all categories
    n_timepoints=100,
    train_trials=4,
    test_trials=80,
    dropoutRate=0.5,
    dropoutType="Dropout",
    batch_size=32,
    epochs=50,
    learning_rate=0.001,
    patience=10,
    use_class_weights=True,
    plot=True,
):
    """
    Full EEGNet training and evaluation pipeline for THINGS-EEG2.

    Parameters
    ----------
    train_df         : DataFrame with columns ['index', 'category'] for training stimuli
    test_df          : DataFrame with columns ['index', 'category'] for test stimuli
    subjects         : list of subject ID strings e.g. ['01', '02']
    data_path        : root path to THINGS_EEG2 folder
    channels         : list of channel indices to use (None = all)
    categories       : list of category names to filter to (None = all in df)
    n_timepoints     : number of EEG timepoints
    train_trials     : number of trials per stimulus in training set
    test_trials      : number of trials per stimulus in test set
    dropoutRate      : dropout rate for EEGNet
    dropoutType      : 'Dropout' or 'SpatialDropout2D'
    batch_size       : training batch size
    epochs           : max training epochs
    learning_rate    : Adam learning rate
    patience         : early stopping patience
    use_class_weights: whether to apply class weights during training
    plot             : whether to plot training curves and confusion matrix

    Returns
    -------
    model     : trained EEGNet model
    history   : training history
    le        : fitted LabelEncoder (use to map predictions back to category names)
    results   : dict with accuracy, loss, classification report
    """

    # ------------------------------------------------------------------ #
    # 1. Filter categories if specified
    # ------------------------------------------------------------------ #
    if categories is not None:
        train_df = train_df[train_df['category'].isin(categories)].reset_index(drop=True)
        test_df  = test_df[test_df['category'].isin(categories)].reset_index(drop=True)

    n_categories = train_df['category'].nunique()
    print(f"Training on {n_categories} categories: {sorted(train_df['category'].unique())}")

    # ------------------------------------------------------------------ #
    # 2. Load and aggregate EEG data across subjects
    # ------------------------------------------------------------------ #
    train_eeg_list, test_eeg_list = [], []

    for sub in subjects:
        sub_id = f"sub-{sub}"
        train_eeg = np.load(
            f"{data_path}/{sub_id}/preprocessed_eeg_training.npy", allow_pickle=True
        ).item()['preprocessed_eeg_data']
        test_eeg = np.load(
            f"{data_path}/{sub_id}/preprocessed_eeg_test.npy", allow_pickle=True
        ).item()['preprocessed_eeg_data']

        train_eeg_list.append(train_eeg)
        test_eeg_list.append(test_eeg)
        print(f"Loaded {sub_id} — train: {train_eeg.shape}, test: {test_eeg.shape}")

    # Average across subjects if more than one
    train_eeg_combined = np.mean(train_eeg_list, axis=0) if len(subjects) > 1 else train_eeg_list[0]
    test_eeg_combined  = np.mean(test_eeg_list,  axis=0) if len(subjects) > 1 else test_eeg_list[0]

    # ------------------------------------------------------------------ #
    # 3. Select stimuli indices from dataframes
    # ------------------------------------------------------------------ #
    train_indices = train_df['index'].to_list()
    test_indices  = test_df['index'].to_list()

    x_train = train_eeg_combined[train_indices]  # (n_train_stimuli, trials, channels, timepoints)
    x_test  = test_eeg_combined[test_indices]    # (n_test_stimuli,  trials, channels, timepoints)

    # ------------------------------------------------------------------ #
    # 4. Select channels if specified
    # ------------------------------------------------------------------ #
    if channels is not None:
        x_train = x_train[:, :, channels, :]
        x_test  = x_test[:,  :, channels, :]

    n_channels = x_train.shape[2]
    print(f"Using {n_channels} channels, {n_timepoints} timepoints")

    # ------------------------------------------------------------------ #
    # 5. Reshape: (stimuli, trials, channels, time) → (samples, channels, time, 1)
    # ------------------------------------------------------------------ #
    x_train = x_train.reshape(-1, n_channels, n_timepoints)[..., np.newaxis]
    x_test  = x_test.reshape(-1,  n_channels, n_timepoints)[..., np.newaxis]

    # ------------------------------------------------------------------ #
    # 6. Build labels
    # ------------------------------------------------------------------ #
    le = LabelEncoder()
    y_int       = le.fit_transform(train_df['category'].values)
    y_train     = to_categorical(np.repeat(y_int, train_trials), num_classes=n_categories)

    y_test_int  = le.transform(test_df['category'].values)
    y_test      = to_categorical(np.repeat(y_test_int, test_trials), num_classes=n_categories)

    print(f"x_train: {x_train.shape}, y_train: {y_train.shape}")
    print(f"x_test:  {x_test.shape},  y_test:  {y_test.shape}")

    # ------------------------------------------------------------------ #
    # 7. Class weights
    # ------------------------------------------------------------------ #
    class_weight_dict = None
    if use_class_weights:
        cw = compute_class_weight('balanced', classes=np.unique(y_int), y=y_int)
        class_weight_dict = dict(enumerate(cw))
        print(f"Class weights: { {le.classes_[k]: round(v, 3) for k, v in class_weight_dict.items()} }")

    # ------------------------------------------------------------------ #
    # 8. Build and compile model
    # ------------------------------------------------------------------ #
    model = em.EEGNet(
        nb_classes=n_categories,
        Chans=n_channels,
        Samples=n_timepoints,
        dropoutRate=dropoutRate,
        dropoutType=dropoutType
    )
    model.compile(
        loss='categorical_crossentropy',
        optimizer=Adam(learning_rate=learning_rate),
        metrics=['accuracy']
    )
    model.summary()

    # ------------------------------------------------------------------ #
    # 9. Train
    # ------------------------------------------------------------------ #
    early_stop = EarlyStopping(monitor='val_loss', patience=patience, restore_best_weights=True)

    history = model.fit(
        x=x_train,
        y=y_train,
        batch_size=batch_size,
        epochs=epochs,
        validation_split=0.2,
        shuffle=True,
        callbacks=[early_stop],
        class_weight=class_weight_dict,
        verbose=1
    )
    print(f"Training stopped at epoch {len(history.history['loss'])}")

    # ------------------------------------------------------------------ #
    # 10. Evaluate
    # ------------------------------------------------------------------ #
    loss, accuracy = model.evaluate(x_test, y_test, verbose=0)
    print(f"\nTest loss: {loss:.4f}")
    print(f"Test accuracy: {accuracy:.4f}  (chance = {1/n_categories:.4f})\n")

    predicted_indices = np.argmax(model.predict(x_test), axis=1)
    true_indices      = np.argmax(y_test, axis=1)
    report            = classification_report(true_indices, predicted_indices, target_names=le.classes_)
    print(report)

    # ------------------------------------------------------------------ #
    # 11. Plots
    # ------------------------------------------------------------------ #
    if plot:
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        # Training curves
        axes[0].plot(history.history['accuracy'],     label='Train accuracy')
        axes[0].plot(history.history['val_accuracy'], label='Val accuracy')
        axes[0].axhline(1/n_categories, color='gray', linestyle='--', label='Chance')
        axes[0].set_title('Accuracy')
        axes[0].set_xlabel('Epoch')
        axes[0].legend()

        axes[1].plot(history.history['loss'],     label='Train loss')
        axes[1].plot(history.history['val_loss'], label='Val loss')
        axes[1].set_title('Loss')
        axes[1].set_xlabel('Epoch')
        axes[1].legend()

        # Confusion matrix
        cm = confusion_matrix(true_indices, predicted_indices)
        sns.heatmap(
            cm, annot=True, fmt='d', ax=axes[2],
            xticklabels=le.classes_, yticklabels=le.classes_, cmap='Blues'
        )
        axes[2].set_title('Confusion Matrix')
        axes[2].set_xlabel('Predicted')
        axes[2].set_ylabel('True')
        plt.setp(axes[2].get_xticklabels(), rotation=45, ha='right')

        plt.tight_layout()
        plt.show()

    # ------------------------------------------------------------------ #
    # 12. Return everything useful
    # ------------------------------------------------------------------ #
    results = {
        'test_loss':     loss,
        'test_accuracy': accuracy,
        'chance':        1 / n_categories,
        'report':        report,
        'predicted_categories': le.inverse_transform(predicted_indices),
        'true_categories':      le.inverse_transform(true_indices),
        'x_test':               x_test,
        'y_test':               y_test,
    }

    return model, history, le, results


# ------------------------------------------------------------------ #
# Example usage
# ------------------------------------------------------------------ #
if __name__ == "__main__":
    # assuming train_index_to_category and test_index_to_category are already loaded

    model, history, le, results = train_eegnet(
        train_df=None,
        test_df=None,
        subjects=[],                         # single subject
        data_path="THINGS_EEG2",
        channels=None,                           # all 17 channels
        categories=None,                         # all 12 categories
        dropoutRate=0.5,
        dropoutType='SpatialDropout2D',
        batch_size=16,
        epochs=50,
        learning_rate=0.001,
        patience=10,
        use_class_weights=True,
        plot=True
    )