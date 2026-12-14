# ML-Image-Classification-Project
Repo for our team project in machine learning, fall 2026.

Authors: Joshua C., Nicholas N., Pranali R., Usha V.

# Research Question
_How robust are classical and neural models when images contain noise,
missing regions, or less training data?_

# Approach
The research question will be explored by conducting various experiments.

## Experiment \#1 (Joshua)
* Goal: Compare performance using different amounts of training data.
### How to Run
* Create a virtual environment:
```bash
python3 -m venv .venv 
```
* Activate it:
```bash
source .venv/bin/activate
```
* Ensure the project dependencies are installed:
```bash
pip install -r requirements.txt
```
* Run Jupyter notebook:
```bash
jupyter notebook
```
* Run the cells found in `experiment_1/experiment_1.ipynb`.

## Experiment \#2 (Nick)
* Goal: Evaluate changes in input
### How to Run
* Run all cells in `experiment_2.ipynb`
* Afterward, run `plot_results.ipynb` to create the plot

## Experiment \#3 (Usha)
* Goal: Vary the number of neighbors, k, and measure kNN performance on clean and noisy test inputs.
* Setup: We split the official 60,000-image training set into 50,000 training images and 10,000 validation images using a stratified split (seed 0). We used the separate official 10,000-image test set for evaluation. Images were flattened and pixel values scaled to [0,1]. We tested k = 1, 3, 5, 7, 9, 15 using Euclidean distance and uniform voting. Clean validation accuracy selected k = 3 (85.17%). All six k values are evaluated on the test set for the ablation comparison.
* Stress test: We added Gaussian noise to test inputs only, at σ = 0.1, 0.2, 0.3, 0.5. Training and validation images remained clean, and test labels were unchanged. Each noise level used three noise seeds (0, 1, 2). Noisy results are reported as mean and standard deviation across those runs, the clean test result is a single evaluation.

```bash
pip install -r requirements.txt
cd experiment_3/knn_ablation
python run_knn_ablation.py
```

The script downloads Fashion-MNIST into experiments/knn_ablation/data/ on the first run.

**Outputs** (in experiments/knn_ablation/results/):
* knn_ablation_raw.csv: accuracy and macro-F1 for each evaluation, k, and test condition
* knn_ablation_summary.csv: noisy-test results summarized by mean and standard deviation, clean-test results are reported once
* knn_ablation_curve.png: plots accuracy and macro-F1 across the tested k values for clean test inputs and each noise level.
* settings.json: split and noise seeds, k values, noise levels, validation-selected k, and package versions

## Experiment \#4 (Pranali)
* Goal: Analyze class-level performance to explain why logistic regression (LR), kNN, and the MLP fail differently on clean, noisy, and partly missing test images.

**How to Run**
```bash
pip install -r requirements.txt
cd experiment_4
python run_class_level_analysis.py
```

To install only the packages this script needs:

```bash
pip install scikit-learn==1.9.1 "numpy>=2.5.4,<2.6" "pandas>=3.1.1,<3.2" matplotlib==3.11.2
```

**Outputs (in experiment-4/results/):**
* per_class_recall.csv: recall for each class, model, and test condition, plus overall accuracy
* top_confusions.csv: the five most frequent (true → predicted) errors for each model and condition, with their share of all errors
* model_disagreements.csv: number of test images one model classifies correctly and another does not
* confusion_clean.png, confusion_noise_0.3.png, confusion_missing_region_10.png: row-normalized confusion matrices for LR, kNN, and MLP
* per_class_recall.png: recall per class on clean test images
* errors_logreg.png, errors_knn.png, errors_mlp.png: examples of misclassified clean test images
* logreg_templates.png: logistic regression weights for each class
* validation_tuning.csv: validation accuracy for every tuned configuration and both baselines
* settings.json: split seed, test conditions, selected hyperparameters, and package versions
