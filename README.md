# Deep Learning Research: Real-Time Fake News Detection
**A Comparative Analysis of Sequence-Based and Transformer Architectures**


---

### Research Overview
This repository contains a comprehensive suite of deep learning models designed for the automated detection of misinformation. The project evaluates and benchmarks four distinct architectural approaches, ranging from traditional Recurrent Neural Networks to state-of-the-art Transformers, to achieve optimal classification accuracy across diverse news datasets.

**Key Highlights:**
- **Academic Credential:** Presented at the **IEEE Conference** and archived in **IEEE Xplore**.
- **Model Diversity:** Benchmarking of ALBERT, Bi-LSTM, CNN-RNN Hybrids, and Deep Dense Networks.
- **Benchmark Excellence:** Achieved up to **100% accuracy** on the ISOT and FakeNewsNet datasets.
- **Development Cycle:** Executed over 4 weeks in **November 2024** (1 week per architecture).

---

### ⏳ Research Timeline (Nov 2024)
The research was conducted over a 30-day sprint, focusing on iterative architectural complexity:
*   **Week 1**: Foundational EDA and **LSTM Benchmark** deployment.
*   **Week 2**: Transformer integration and **ALBERT** fine-tuning.
*   **Week 3**: Feature engineering and **CNN-RNN Hybrid** development.
*   **Week 4**: Performance optimization with **FNNet** and publication drafting.

---

### 📂 Repository Structure & Artifacts

The repository is logically partitioned to reflect the research-to-documentation pipeline:

- **`notebooks/`**: Modularized research environments for each architecture:
    - `01_LSTM_Benchmark.ipynb`: Standard sequential modeling baseline.
    - `02_ALBERT_Transformer.ipynb`: SOTA Transformer benchmarks.
    - `03_CNN_RNN_Hybrid.ipynb`: Fusion of spatial and temporal features.
    - `04_FNNet_Architecture.ipynb`: High-speed dense network experimentation.
- **`docs/`**: Official **IEEE Paper** (PDF) detailing the peer-reviewed research findings.
- **`assets/`**: Visual technical artifacts including the **IEEE Participation Certificate**.

---

### 🔬 Research Methodology & Architectures

The project investigates four distinct deep learning horizons to identify the most robust mitigation strategy for misinformation.

| Architecture | Implementation Details | Strengths |
| :--- | :--- | :--- |
| **LSTM** | Bi-LSTM (15 units) + GloVe (50d) + Global Max Pooling. | Captures global temporal dependencies in long-form news. |
| **ALBERT** | `albert-base-v2` fine-tuned for 3 epochs with a 64-token context window. | Superior semantic understanding with optimized memory footprint. |
| **CNN + RNN** | Conv1D (128 filters) + MaxPool + Bi-LSTM (128 units). | Simultaneous extraction of local phishing terms and global context. |
| **FNNet** | 4 Dense layers, ELU activations, and L1/L2 regularization on TF-IDF vectors. | High-speed inference optimized for statistical linguistic markers. |

---

### 🔬 Detailed Architectural Profiles

#### 1. LSTM Benchmark (`01_LSTM_Benchmark.ipynb`)
Designed to capture long-range dependencies in textual data using sequential modeling.
*   **Vectorization**: Tokenization with `MAX_VOCAB_SIZE = 20,000` and `MAX_SEQUENCE_LENGTH = 100`.
*   **Embeddings**: GloVe 6B 50d (pre-trained, non-trainable layer).
*   **Architecture**: Bidirectional LSTM (15 units) followed by Global Max Pooling.
*   **Output**: Dense layer with Sigmoid activation.

#### 2. ALBERT Transformer (`02_ALBERT_Transformer.ipynb`)
Utilizes a "Lite" BERT (ALBERT) for memory-efficient contextual intelligence.
*   **Base Model**: `albert-base-v2` (HuggingFace Transformers).
*   **Configuration**: `max_length = 64`, AdamW optimizer with `learning_rate = 5e-5`.
*   **Training**: 3-epoch fine-tuning with 16-batch size.

#### 3. CNN-RNN Hybrid (`03_CNN_RNN_Hybrid.ipynb`)
Combines local feature extraction from CNNs with global sequence memory from RNNs.
*   **Feature Extraction**: Conv1D (128 filters, kernel size 5) + Max Pooling (size 2).
*   **Sequence Memory**: Bidirectional LSTM (128 units) followed by a secondary LSTM layer.
*   **Regularization**: Multiple Dropout layers (0.2 and 0.5) to prevent overfitting.

#### 4. FNNet Architecture (`04_FNNet_Architecture.ipynb`)
Custom Deep Neural Network (DNN) optimized for fast inference on high-dimensional feature sets.
*   **Input**: TF-IDF Vectorization (10,000 features).
*   **Architecture**: Deep Feed-Forward network using **ELU (Exponential Linear Unit)** activations for vanishing gradient mitigation.
*   **Regularization**: Integrated L1/L2 Kernel Regularizers (0.001) and Dropout (0.4).
*   **Optimization**: RMSprop optimizer (learning rate 0.0001) for stable convergence.

---

### 📊 Dataset Provenance

To ensure generalization, models were cross-validated on diverse benchmarks:
1. **ISOT Fake News Dataset:** ~45,000 articles meticulously labeled for veracity.
2. **FakeNewsNet:** Multi-dimensional news dataset containing labels from FactCheck.org and Politifact.
3. **Kaggle BigNews:** Large-scale corpus useful for stress-testing model robustness.

---

### 🔗 Official Publication
This research was formally recognized and published in the IEEE Xplore Digital Library.

**Paper Title:** *Real-Time Detection of Fake News Using Deep Learning Techniques*  
🔗 **View on IEEE Xplore:** [https://ieeexplore.ieee.org/document/11019208](https://ieeexplore.ieee.org/document/11019208)  
📄 **Research Paper:** [docs/IEEE_Research_Paper.pdf](docs/IEEE_Research_Paper.pdf)  
🏆 **Conference Certificate:** [assets/IEEE_Conference_Certificate.jpg](assets/IEEE_Conference_Certificate.jpg)

---

### 💡 Implementation Details
- **Preprocessing:** Aggressive normalization, regex-based cleaning, and custom NLTK tokenization.
- **Embeddings:** Comparative study between Static (GloVe) and Contextual (HuggingFace) embeddings.
- **Optimization:** Implemented Adam optimization with ELU activation and Dropout for regularization.

---


