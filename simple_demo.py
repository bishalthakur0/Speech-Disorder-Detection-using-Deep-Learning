# simple_demo.py - A simplified version of the speech disorder detection project
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import seaborn as sns

# Configuration
DATA_DIR = 'data'
SAMPLE_RATE = 16000
N_MFCC = 40
MAX_PAD_LEN = 1000

def simulate_data_loading():
    """Simulate loading data from the data directory structure"""
    print("Simulating data loading from:", DATA_DIR)
    
    # Check what directories exist
    if os.path.exists(DATA_DIR):
        categories = [d for d in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, d))]
        print(f"Found {len(categories)} categories: {categories}")
    else:
        categories = ["healthy", "stuttering", "articulation_disorder"]
        print(f"Data directory not found. Would use these categories: {categories}")
    
    # Create simulated data
    num_samples = 100
    num_classes = len(categories)
    
    # Simulate features and labels
    X_mfccs = np.random.rand(num_samples, N_MFCC, MAX_PAD_LEN)
    X_specs = np.random.rand(num_samples, 128, MAX_PAD_LEN)
    y = np.random.randint(0, num_classes, num_samples)
    
    return X_mfccs, X_specs, y, categories

def train_model(X_mfccs, X_specs, y, categories):
    """Simulate model training and evaluation"""
    # Split data
    X_train_mfcc, X_test_mfcc, y_train, y_test = train_test_split(
        X_mfccs, y, test_size=0.2, random_state=42
    )
    X_train_spec, X_test_spec, _, _ = train_test_split(
        X_specs, y, test_size=0.2, random_state=42
    )
    
    print(f"Training data shape: MFCC={X_train_mfcc.shape}, Spec={X_train_spec.shape}")
    print(f"Test data shape: MFCC={X_test_mfcc.shape}, Spec={X_test_spec.shape}")
    
    # Simulate training
    print("\nSimulating model training (CNN + Transformer)...")
    print("Epoch 1/10: loss=2.3, accuracy=0.35")
    print("Epoch 5/10: loss=1.2, accuracy=0.65")
    print("Epoch 10/10: loss=0.5, accuracy=0.88")
    
    # Simulate predictions
    print("\nSimulating model evaluation...")
    y_pred = np.random.choice(len(categories), size=len(y_test), p=[0.7, 0.2, 0.1])
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision, recall, f1_score, _ = precision_recall_fscore_support(y_test, y_pred, average='weighted')
    cm = confusion_matrix(y_test, y_pred)
    
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-Score: {f1_score:.4f}")
    
    # Plot confusion matrix
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=categories, yticklabels=categories)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.savefig('confusion_matrix.png')
    print("Confusion matrix saved as 'confusion_matrix.png'")
    
    return accuracy, precision, recall, f1_score

def main():
    """Main execution flow"""
    print("Speech Disorder Detection - Simplified Demo")
    print("===========================================")
    
    # Create data directories if they don't exist
    os.makedirs(os.path.join(DATA_DIR, 'healthy'), exist_ok=True)
    os.makedirs(os.path.join(DATA_DIR, 'stuttering'), exist_ok=True)
    os.makedirs(os.path.join(DATA_DIR, 'articulation_disorder'), exist_ok=True)
    
    print("\nData directory structure created:")
    print(f"- {DATA_DIR}/healthy")
    print(f"- {DATA_DIR}/stuttering")
    print(f"- {DATA_DIR}/articulation_disorder")
    
    # Simulate data loading
    print("\nLoading and preprocessing data...")
    X_mfccs, X_specs, y, categories = simulate_data_loading()
    
    # Train and evaluate model
    print("\nTraining and evaluating model...")
    metrics = train_model(X_mfccs, X_specs, y, categories)
    
    print("\nProject demonstration completed successfully!")
    print("To run the full implementation:")
    print("1. Place your .wav audio files in the appropriate category folders")
    print("2. Modify main.py to handle your specific dataset requirements")
    print("3. Run the full implementation with 'python main.py'")

if __name__ == "__main__":
    main()