# CS 178 Project: Classifying Clothing Images (Fashion-MNIST)

10-class image classification: given a 28 x 28 grayscale image of a clothing item, predict which of 10 types it is (T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot).

## Setup (do this once)

1. Download the Fashion-MNIST repo from GitHub (zalandoresearch/fashion-mnist) and copy the 4 files from its `data/fashion/` folder into this repo's `data/` folder:
   ```
   data/train-images-idx3-ubyte.gz
   data/train-labels-idx1-ubyte.gz
   data/t10k-images-idx3-ubyte.gz
   data/t10k-labels-idx1-ubyte.gz
   ```
   The data files are in `.gitignore`, so everyone needs their own copy.
2. Install packages: `pip install -r requirements.txt`
3. Open the notebooks from inside the `notebooks/` folder so the `..` paths work.

## Repo layout

```
src/prep.py                            shared loading + split. everyone imports load_splits() from here
src/evaluate.py                        shared scoring, grid search, learning curves, saving best settings
src/cnn.py                             the cnn (pytorch), shared by 03_neural_nets and 04_final_test
notebooks/01_eda.ipynb                 data exploration, makes figures 1 to 4
notebooks/02_baselines.ipynb           one untuned model of each type, validation scores
notebooks/03_logistic_regression.ipynb tuning: C
notebooks/03_knn.ipynb                 tuning: k, weighting, pca size (+ nearest centroid)
notebooks/03_trees_forest.ipynb        tuning: depth, leaf size, features per split, number of trees
notebooks/03_neural_nets.ipynb         tuning: mlp size and regularization, cnn filters, dropout, learning rate
notebooks/04_final_test.ipynb          run once at the end: retrain best models, score on the test set
figures/                               saved plots for the report
results/                               best settings from each 03_ notebook (json) + final test results
```

## Running the tuning notebooks on Google Colab

1. Push everything to GitHub first, so Colab can clone the latest version.
2. In Colab: File > Open notebook > GitHub tab > search `jesskw21/cs-178-fashion-MNIST` > pick the notebook.
   If the repo is private, tick "include private repos" and sign in. The setup cell also needs a token to clone a private repo (instructions are in the cell).
3. For `03_neural_nets` and `04_final_test`: Runtime > Change runtime type > **T4 GPU**.
4. Optional: set `QUICK = True` in the setup cell and Run all, to check everything works in a few minutes. Then set it back to `False`.
5. Runtime > Run all. The first cell clones the repo and downloads the data automatically.
6. The last cell downloads a zip of the new figures and `results/*.json`. Unzip it into your local repo folder and commit.
   Also File > Download > .ipynb, and replace your local copy of the notebook, so the outputs are saved in git.

Approximate Colab run times: logistic regression 10 to 20 min, kNN 20 to 40 min, trees and forest 30 to 60 min, neural nets 30 to 45 min (with GPU), final test 15 to 30 min.

## Rules so our results are comparable

* **Always get data from `load_splits()`.** Don't re-split on your own.
* **Don't change `src/prep.py` without telling the group.** It changes everyone's numbers.
* **Use `src/evaluate.py`** (`grid_search`, `learning_curve`, `save_best`) so every results table has the same columns.
* **Pick hyperparameters using the validation set only** (`X_val`, `y_val`).
* **Do not touch `X_test` / `y_test`** until the final evaluation. We run it once, together, with the best setting of each model.
* **Main metric is validation accuracy** (the classes are perfectly balanced). Macro F1 is also recorded.
* **Each person works in their own `03_` notebook** to avoid merge conflicts (notebooks merge badly in git).

## Data and split

* 70,000 images: the official 60,000 train and 10,000 test images.
* **Test** = the official 10,000 test images (the project description says to use the dataset's own test set).
* The official 60,000 training images are split 80 / 20, stratified by class, into **train (48,000)** and **validation (12,000)**, seed 178.
* Pixels are scaled from 0..255 to 0..1. No missing values, no other cleaning needed.
* Every class has exactly 4,800 train, 1,200 validation and 1,000 test images.

## Baseline results (validation set, untuned)

| Model | Train acc | Val acc |
|---|---|---|
| Majority class | 0.100 | 0.100 |
| Nearest centroid | 0.686 | 0.682 |
| Decision tree (depth 15) | 0.942 | 0.814 |
| Logistic regression | 0.881 | 0.849 |
| kNN (k=5) | 0.897 | 0.852 |
| Random forest (100 trees) | 1.000 | 0.881 |
| MLP (128 hidden) | 0.940 | 0.891 |

If your `02_baselines` numbers match these, your setup is correct.

## Suggested split of tuning work

| Person | Notebook | Models | Main hyperparameters |
|---|---|---|---|
| 1 | `03_logistic_regression.ipynb` | logistic regression | C (regularization) |
| 2 | `03_knn.ipynb` | kNN, nearest centroid | k, distance weighting, PCA components |
| 3 | `03_trees_forest.ipynb` | decision tree, random forest | max depth, min samples per leaf, number of trees |
| 4 | `03_neural_nets.ipynb` | MLP and CNN (lecture 13) | layer sizes, regularization, learning rate, filters |

## To do

- [ ] Run each `03_` notebook on Colab (code is written, not run yet) and commit outputs + `results/*.json`
- [ ] Run `04_final_test` once, after all four `03_` notebooks are done
- [ ] Fill in the "summary for the report" cell at the end of each notebook
- [ ] Find and read a published paper on this dataset (start with Xiao et al. 2017, the Fashion-MNIST paper)
- [ ] Write report sections: Summary, Data Description, Classifiers, Experimental Setup, Results, Insights, Contributions
