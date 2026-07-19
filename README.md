# ISB-BANM

Course notebooks and teaching materials for **Business AI for Marketing & Growth** at ISB.

## Text AI Comparison

This repository includes two complementary IMDb sentiment-classification experiments.

### 1. Constrained-data CPU experiment

**Notebook:** `TextAI/TextAI-Comparison-ConstrainedData-CPU.ipynb`

This experiment is designed to run on a normal laptop without a GPU.

It compares:

- TF-IDF with Logistic Regression trained on the full IMDb training set
- DistilBERT fine-tuned on a smaller sample under CPU constraints
- One-epoch and three-epoch DistilBERT results
- Accuracy, precision, recall, F1 score, training time and inference time

The main lesson is that a more sophisticated model does not automatically perform better. Data volume, compute, tuning effort and overfitting all matter.

### 2. Full-data GPU experiment

**Notebook:** `TextAI/TextAI-Comparison-FullData-GPU.ipynb`

This experiment uses the full IMDb dataset and compares several approaches, including traditional machine-learning, recurrent-network and transformer-based models.

It demonstrates how DistilBERT performs when it is given substantially more training data and GPU compute.

## Key Learning Points

- Strong traditional baselines can be difficult to beat.
- Model architecture alone does not determine performance.
- More epochs cannot compensate for inadequate or unrepresentative data.
- Training loss and validation performance must be examined together.
- Comparisons are valid only when models use the same evaluation data.
- Accuracy must be considered alongside speed, cost, interpretability and deployment requirements.

## Viewing the Notebooks

The notebooks have been pre-run and saved with their outputs. They can be viewed directly on GitHub without executing the code.

The constrained-data notebook can be rerun on a CPU-based computer. The full-data notebook is intended for a GPU-enabled environment.

## Repository Structure

```text
ISB-BANM/
├── TextAI/
│   ├── TextAI-Comparison-ConstrainedData-CPU.ipynb
│   ├── TextAI-Comparison-FullData-GPU.ipynb
│   └── IMDB-Model-Comparison-Slides.pptx
├── README.md
└── .gitignore
```

## Data and Model Files

The IMDb dataset is downloaded by the notebooks when required.

Downloaded datasets, virtual environments, model checkpoints and trained model weights are not stored in this repository.
