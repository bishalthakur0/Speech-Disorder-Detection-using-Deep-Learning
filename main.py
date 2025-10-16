# main.py

import os
import librosa
import librosa.display
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, TensorDataset
from transformers import Wav2Vec2ForSequenceClassification, Wav2Vec2Processor
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import seaborn as sns

# Configuration
DATA_DIR = 'data'
SAMPLE_RATE = 16000
N_MFCC = 40
MAX_PAD_LEN = 1000 # Adjust based on your audio file lengths

# 1. Data Collection (Placeholder - actual data loading will be here)
def load_data(data_dir):
    X = []
    y = []
    labels = []
    label_map = {}
    current_label_id = 0

    for label_folder in os.listdir(data_dir):
        label_path = os.path.join(data_dir, label_folder)
        if os.path.isdir(label_path):
            if label_folder not in label_map:
                label_map[label_folder] = current_label_id
                labels.append(label_folder)
                current_label_id += 1

            for audio_file in os.listdir(label_path):
                if audio_file.endswith('.wav'):
                    file_path = os.path.join(label_path, audio_file)
                    X.append(file_path)
                    y.append(label_map[label_folder])
    return np.array(X), np.array(y), labels, label_map

# 2. Feature Extraction
def extract_features(audio_path, sample_rate=SAMPLE_RATE, n_mfcc=N_MFCC, max_pad_len=MAX_PAD_LEN):
    try:
        audio, sr = librosa.load(audio_path, sr=sample_rate)
    except Exception as e:
        print(f"Error loading audio {audio_path}: {e}")
        return None, None

    # MFCCs
    mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc)
    if mfccs.shape[1] < max_pad_len:
        pad_width = max_pad_len - mfccs.shape[1]
        mfccs = np.pad(mfccs, pad_width=((0, 0), (0, pad_width)), mode='constant')
    else:
        mfccs = mfccs[:, :max_pad_len]

    # Spectrogram
    spectrogram = librosa.stft(audio)
    spectrogram = librosa.amplitude_to_db(np.abs(spectrogram), ref=np.max)
    if spectrogram.shape[1] < max_pad_len:
        pad_width = max_pad_len - spectrogram.shape[1]
        spectrogram = np.pad(spectrogram, pad_width=((0, 0), (0, pad_width)), mode='constant')
    else:
        spectrogram = spectrogram[:, :max_pad_len]

    return mfccs, spectrogram

# 3. Model Development (CNN + Transformer Hybrid)
def build_cnn_transformer_model(input_shape_mfcc, input_shape_spec, num_classes):
    # CNN Branch for MFCCs
    input_mfcc = layers.Input(shape=input_shape_mfcc)
    x_mfcc = layers.Conv1D(32, 3, activation='relu', padding='same')(input_mfcc)
    x_mfcc = layers.MaxPooling1D(2)(x_mfcc)
    x_mfcc = layers.Conv1D(64, 3, activation='relu', padding='same')(x_mfcc)
    x_mfcc = layers.MaxPooling1D(2)(x_mfcc)
    x_mfcc = layers.Flatten()(x_mfcc)

    # CNN Branch for Spectrograms
    input_spec = layers.Input(shape=input_shape_spec)
    x_spec = layers.Conv1D(32, 3, activation='relu', padding='same')(input_spec)
    x_spec = layers.MaxPooling1D(2)(x_spec)
    x_spec = layers.Conv1D(64, 3, activation='relu', padding='same')(x_spec)
    x_spec = layers.MaxPooling1D(2)(x_spec)
    x_spec = layers.Flatten()(x_spec)

    # Concatenate CNN outputs
    merged = layers.concatenate([x_mfcc, x_spec])

    # Transformer Block (simplified for demonstration)
    # For a full Transformer, you'd need multi-head attention, layer normalization, etc.
    # Here, we'll use a dense layer as a stand-in for the output of a simplified transformer-like processing
    transformer_output = layers.Dense(128, activation='relu')(merged)
    transformer_output = layers.Dropout(0.3)(transformer_output)

    # Classifier Head
    output = layers.Dense(num_classes, activation='softmax')(transformer_output)

    model = models.Model(inputs=[input_mfcc, input_spec], outputs=output)
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

# Wav2Vec2 Fine-tuning (Placeholder - actual implementation will involve HuggingFace)
def fine_tune_wav2vec2(audio_paths, labels, num_classes):
    # This is a conceptual placeholder. Actual implementation requires:
    # 1. Loading Wav2Vec2Processor and Wav2Vec2ForSequenceClassification from HuggingFace
    # 2. Tokenizing audio inputs
    # 3. Training the model with a custom classification head
    print("Wav2Vec2 fine-tuning not implemented in this placeholder function.")
    print("Please refer to HuggingFace transformers documentation for actual implementation.")
    return None

# 4. Model Evaluation
def evaluate_model(model, X_test_mfcc, X_test_spec, y_test, labels):
    y_pred_probs = model.predict([X_test_mfcc, X_test_spec])
    y_pred = np.argmax(y_pred_probs, axis=1)

    accuracy = accuracy_score(y_test, y_pred)
    precision, recall, f1_score, _ = precision_recall_fscore_support(y_test, y_pred, average='weighted')
    cm = confusion_matrix(y_test, y_pred)

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-Score: {f1_score:.4f}")

    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.show()

    return accuracy, precision, recall, f1_score, cm

# Main execution flow
if __name__ == "__main__":
    # Create a dummy data directory and some dummy audio files for demonstration
    # In a real scenario, you would have your actual dataset here.
    os.makedirs(os.path.join(DATA_DIR, 'healthy'), exist_ok=True)
    os.makedirs(os.path.join(DATA_DIR, 'stuttering'), exist_ok=True)
    # You would place .wav files into these directories
    # For now, we'll just simulate the data loading process.

    print("Please ensure you have your .wav files organized into subdirectories within the 'data' folder,")
    print("e.g., data/healthy/audio1.wav, data/stuttering/audio2.wav, etc.")
    # print("Skipping actual data loading and feature extraction for now as no data is present.")

    # Placeholder for data loading and feature extraction
    X_filepaths, y_labels, unique_labels, label_map = load_data(DATA_DIR)
    X_mfccs = []
    X_specs = []
    for audio_path in X_filepaths:
        mfcc, spec = extract_features(audio_path)
        if mfcc is not None:
            X_mfccs.append(mfcc)
            X_specs.append(spec)
    X_mfccs = np.array(X_mfccs)
    X_specs = np.array(X_specs)

    # Simulate data for model building and evaluation
    num_classes_simulated = len(unique_labels) # e.g., healthy, stuttering, articulation_disorder
    # Assuming MFCCs are (N_MFCC, MAX_PAD_LEN) and Spectrograms are (freq_bins, MAX_PAD_LEN)
    # For simplicity, let's assume freq_bins is around 128 for spectrograms after some processing
    input_shape_mfcc_simulated = (N_MFCC, MAX_PAD_LEN)
    input_shape_spec_simulated = (X_specs.shape[1], MAX_PAD_LEN) # Example spectrogram shape

    # Create dummy data for model training and evaluation
    # num_samples_simulated = 100
    # X_mfccs_simulated = np.random.rand(num_samples_simulated, N_MFCC, MAX_PAD_LEN)
    # X_specs_simulated = np.random.rand(num_samples_simulated, 128, MAX_PAD_LEN)
    # y_simulated = np.random.randint(0, num_classes_simulated, num_samples_simulated)
    # labels_simulated = [f'class_{i}' for i in range(num_classes_simulated)]

    # Split simulated data
    X_train_mfcc, X_test_mfcc, y_train, y_test = train_test_split(
        X_mfccs, y_labels, test_size=0.2, random_state=42
    )
    X_train_spec, X_test_spec, _, _ = train_test_split(
        X_specs, y_labels, test_size=0.2, random_state=42
    )

    # Build and train the CNN + Transformer model
    print("Building and training CNN + Transformer model...")
    model = build_cnn_transformer_model(
        input_shape_mfcc_simulated,
        input_shape_spec_simulated,
        num_classes_simulated
    )
    model.summary()

    # Dummy training (replace with actual data when available)
    history = model.fit(
        [X_train_mfcc, X_train_spec],
        y_train,
        epochs=10, # Reduced epochs for quick demonstration
        batch_size=8,
        validation_split=0.1
    )

    # Evaluate the model
    print("Evaluating CNN + Transformer model...")
    evaluate_model(model, X_test_mfcc, X_test_spec, y_test, unique_labels)

    # Wav2Vec2 fine-tuning (conceptual call)
    # fine_tune_wav2vec2(X_filepaths, y_labels, len(unique_labels))

    print("Project setup complete. Please add your audio data to the 'data' directory ")
    print("and uncomment the data loading and feature extraction sections to proceed with actual training.")