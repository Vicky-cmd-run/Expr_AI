# ExprAI: DenseNet Image Classification

### Overview
**ExprAI** is an advanced image classification project utilizing the **DenseNet** deep learning architecture. Implemented in TensorFlow/Keras, this model is specifically configured to handle fine-grained image recognition tasks, commonly associated with facial expression recognition (with its target setup capable of evaluating images arrayed into 7 distinct classes).

### Key Highlights
- **DenseNet Architecture:** Employs a dense connectivity pattern that connects each layer to every other layer in a feed-forward fashion. This significantly enhances feature propagation, encourages feature reuse, and mitigates the vanishing-gradient problem, making it highly effective for complex imagery.
- **Optimized Training Mechanics:** 
  - Works natively with customized sizes inputs (e.g., 96x96 images).
  - Integrates `EarlyStopping` dynamically to monitor validation loss, preventing overfitting.
  - Utilizes `ReduceLROnPlateau` for sophisticated, adaptive learning rate decay right when the model begins to plateau.
- **Hardware Agnostic:** Contains built-in scripts to cleanly map physical GPU devices and set dynamic memory-growth properties to sidestep common Out-of-Memory (OOM) TensorFlow crashes.

### Files
- `densenet.ipynb`: The core notebook containing the DenseNet model architecture, training loops, evaluation mechanisms, and configuration settings.

### How to use
1. Clone the repository: `git clone (https://github.com/Vicky-cmd-run/Expr_AI.git)`
2. Ensure you have Python 3 and `tensorflow` installed. A GPU environment (such as Google Colab or a local machine with CUDA setup) is highly recommended.
3. Open `densenet.ipynb` to view the implementation setup and run the model.
