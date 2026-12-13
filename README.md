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
cd experiments/knn_ablation
python run_knn_ablation.py
```

The script downloads Fashion-MNIST into experiments/knn_ablation/data/ on the first run.

**Outputs** (in experiments/knn_ablation/results/):
* knn_ablation_raw.csv: accuracy and macro-F1 for each evaluation, k, and test condition
* knn_ablation_summary.csv: noisy-test results summarized by mean and standard deviation, clean-test results are reported once
* knn_ablation_curve.png: plots accuracy and macro-F1 across the tested k values for clean test inputs and each noise level.
* settings.json: split and noise seeds, k values, noise levels, validation-selected k, and package versions

## Experiment \#4 (Pranali)
* Goal: Report class-level performance among models.
