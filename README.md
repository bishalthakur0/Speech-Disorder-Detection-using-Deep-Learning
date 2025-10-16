# Speech Disorder Detection using Deep Learning

**Version**: 1.0
**Date**: October 2025
**Author**: Bishal Thakur
**Status**: Draft

## 1. Overview
Speech disorders affect millions of children worldwide, often requiring early detection for effective therapy. Traditional diagnosis involves manual analysis by speech-language pathologists, which is time-consuming and subjective.

The Speech Disorder Detection using Deep Learning project aims to build an AI model capable of classifying pediatric speech samples into different categories of speech disorders (e.g., articulation disorder, phonological disorder, stuttering) or healthy speech.

This project leverages deep learning architectures (CNN + Transformer) combined with acoustic feature extraction (MFCC, spectrograms) and pre-trained speech models (wav2vec2) to achieve high accuracy in real-world detection scenarios.

## 2. Problem Statement
Early and accurate detection of speech disorders is critical but currently relies on human experts, leading to:
* Delayed diagnosis due to limited expert availability
* Inconsistency in assessment due to subjectivity
* Lack of scalable, automated tools for screening

**Goal**: Develop a robust AI model that can classify pediatric speech samples with high accuracy, enabling early detection and supporting speech therapists with automated insights.

## 3. Objectives
| # | Objective Description |
|---|-----------------------|
| 1 | Data Collection: Gather publicly available pediatric speech datasets for disorder classification. |
| 2 | Feature Extraction: Use signal processing to generate MFCCs and spectrograms. |
| 3 | Model Development: Build a CNN + Transformer hybrid and fine-tune wav2vec2 for classification. |
| 4 | Model Evaluation: Achieve ≥85% validation accuracy with proper evaluation metrics. |
| 5 | Research Documentation: Produce structured reports including experiments, hyperparameters, and results for future publication. |

## 4. Target Users
* Speech-language pathologists – for preliminary screening support
* Researchers – for benchmarking and reproducibility
* Developers / AI Scientists – for integrating into speech therapy apps (e.g., Iyaso)
* Pediatric clinics & therapists – for real-time, objective detection assistance

## 5. Functional Requirements
| ID | Requirement | Description | Priority |
|----|-------------|-------------|----------|
| FR1 | Audio Input | Support uploading of .wav files of pediatric speech samples | High |
| FR2 | Preprocessing | Normalize audio, trim silence, extract MFCC & spectrogram features | High |
| FR3 | Model Training | Implement CNN + Transformer hybrid model | High |
| FR4 | Transfer Learning | Fine-tune wav2vec2 for classification | High |
| FR5 | Evaluation | Provide accuracy, precision, recall, F1-score, confusion matrix | High |
| FR6 | Research Logging | Store experiment configs, hyperparameters, and results | Medium |
| FR7 | UI (Optional) | Basic CLI or Streamlit interface for testing samples | Low |

## 6. Non-Functional Requirements
| Requirement | Description |
|-------------|-------------|
| Performance | Model should train on standard GPU (e.g., RTX 3060) within reasonable time |
| Accuracy | ≥85% validation accuracy on test set |
| Reproducibility | All experiments should be logged and documented for replication |
| Scalability | Model architecture should support incremental dataset updates |
| Explainability | Include visualizations of attention maps / feature activations (optional but desirable) |

## 7. Dataset
**Source**:
* UCLASS Speech Corpus
* CHAINS Corpus
* Other open pediatric speech datasets (if available)

**Types of Labels**:
* Normal speech
* Articulation disorder
* Phonological disorder
* Stuttering
* Other speech anomalies

**Preprocessing**:
* Resample to 16 kHz
* Silence trimming
* Normalization
* Feature extraction (MFCC, mel spectrograms) via Librosa
* Train-test split (80/10/10)

## 8. Technical Architecture
```mermaid
graph TD
    A[Audio Input (.wav)] --> B(Preprocessing Layer)
    B -- Librosa - MFCC, Mel --> C{CNN + Transformer Hybrid Network}
    C -- Custom CNN + Pre-trained wav2vec2 --> D[Classification]
    D -- Softmax output --> E(Evaluation Layer)
    E -- Metrics & Logs --> F[End]
```

## 9. Model Details
**Architecture**:
* **Feature Encoder**: Librosa MFCCs + Mel Spectrograms
* **CNN Layers**: Capture local temporal-frequency patterns
* **Transformer Block**: Capture long-term dependencies
* **Wav2vec2 Fine-tuning**: HuggingFace pretrained model on top of extracted embeddings
* **Classifier Head**: Dense layers → Softmax over speech disorder categories

**Training**:
* **Loss**: CrossEntropyLoss
* **Optimizer**: AdamW
* **Learning rate scheduler**: Cosine annealing
* **Epochs**: 30–50
* **Batch size**: 8–16

## 10. Success Metrics
| Metric | Target |
|--------|--------|
| Validation Accuracy | ≥ 85% |
| F1-Score | ≥ 0.85 |
| Inference Latency | ≤ 1s per audio file |
| Reproducibility | 100% via saved checkpoints and logs |

## 11. Deliverables
* 🧠 Trained model (CNN + Transformer + wav2vec2)
* 📝 Technical research report with experiments & hyperparameter tuning
* 📊 Evaluation results and visualizations (e.g., confusion matrix, attention heatmaps)
* 🧰 CLI/Streamlit testing interface (optional)
* 📦 Version-controlled repository with reproducible pipelines