# Teaching one neural network to predict 22 drug properties at once

**ChBE 8803 · Team 7 project**

When a drug candidate is swallowed, it has to be absorbed, travel to the right place, survive the body's chemistry, leave
again, and not poison anyone along the way. These properties are summarised as **ADMET** (Absorption, Distribution,
Metabolism, Excretion, Toxicity). Measuring them in the lab is slow and expensive, so researchers train computer models
to predict them from a molecule's structure.

Usually you train **one model per property**. This project asks a different question:

> **If a single neural network learns all 22 ADMET properties together, does it predict each one better than 22 separate networks would?**

We compare two ways of training that shared network, **Strategy A** and **Strategy B** (explained below). We also use
**Integrated Gradients** to look inside the trained models and see which parts of a molecule they pay attention to.

---

## Contents

1. [The results in one minute](#the-results-in-one-minute)
2. [The idea, step by step](#the-idea-step-by-step)
3. [What is in this repository](#what-is-in-this-repository)
4. [How to run it](#how-to-run-it)
5. [Reading the output files](#reading-the-output-files)
6. [Glossary](#glossary)
7. [Things to know](#things-to-know)
8. [Troubleshooting](#troubleshooting)
9. [Credits and licence](#credits-and-licence)

---

## The results in one minute

All numbers are on a held-out **test set** of molecules with chemical scaffolds the models never saw during training,
averaged over 5 random seeds.

- **Sharing helps.** Both multitask strategies scored higher than the single-task control on **all 22 tasks**.
- **A and B are very close.** Strategy A scored a little higher than Strategy B on 17 of the 22 tasks, but the gaps are
  small and often inside the seed-to-seed noise.
- **Compared with the best published models** on the public [TDC ADMET leaderboard](https://tdcommons.ai/benchmark/admet_group/overview/),
  our simple models reach a median of **about 88 %** of the #1 score (A: 87.8 %, B: 87.6 %). They are within 5 % of
  #1 on 7 tasks (A) / 6 tasks (B), and match or beat #1 on 2 tasks (A) / 1 task (B). Many leaderboard entries use larger or
  more specialised models, so this is a reasonable result for a small network on basic features.
- **Looking inside the models.** Integrated Gradients shows which fingerprint bits and descriptors drive each
  prediction. The top-20 most important features overlap by roughly 70 % between differently-seeded models
  (mean overlap 0.73 for A, 0.70 for B), so the explanations are moderately, not perfectly, stable.

![Test performance of single-task networks versus Strategy A and Strategy B on every task](Final/hpt_new_results/perf_single_vs_multitask.png)

<details>
<summary><b>Full results table: our models vs. the TDC leaderboard (click to open)</b></summary>

Mean ± standard deviation over 5 seeds, in each task's official TDC metric. **AUROC, AUPRC and Spearman:
higher is better. MAE: lower is better.**

| Task | Metric | Leaderboard #1 | Strategy A | Strategy B |
|---|---|---|---|---|
| `caco2_wang` | MAE | 0.256 (CaliciBoost) | 0.455 ± 0.020 | 0.443 ± 0.021 |
| `hia_hou` | AUROC | 0.993 (MiniMol) | 0.892 ± 0.037 | 0.885 ± 0.030 |
| `pgp_broccatelli` | AUROC | 0.938 (MapLight + GNN) | 0.930 ± 0.007 | 0.929 ± 0.005 |
| `bioavailability_ma` | AUROC | 0.942 (MiniMol) | 0.704 ± 0.033 | 0.708 ± 0.019 |
| `lipophilicity_astrazeneca` | MAE | 0.456 (MiniMol) | 0.657 ± 0.017 | 0.675 ± 0.024 |
| `solubility_aqsoldb` | MAE | 0.741 (MiniMol) | 0.980 ± 0.026 | 0.998 ± 0.025 |
| `bbb_martins` | AUROC | 0.924 (MiniMol) | 0.867 ± 0.008 | 0.846 ± 0.008 |
| `ppbr_az` | MAE | 7.440 (Gradient Boost) | 8.809 ± 0.447 | 9.167 ± 0.716 |
| `vdss_lombardo` | Spearman | 0.713 (MapLight + GNN) | 0.689 ± 0.022 | 0.682 ± 0.023 |
| `cyp2d6_veith` | AUPRC | 0.790 (MapLight + GNN) | 0.665 ± 0.011 | 0.643 ± 0.008 |
| `cyp3a4_veith` | AUPRC | 0.916 (MapLight + GNN) | 0.845 ± 0.007 | 0.835 ± 0.002 |
| `cyp2c9_veith` | AUPRC | 0.859 (MapLight + GNN) | 0.775 ± 0.011 | 0.766 ± 0.010 |
| `cyp2d6_substrate_carbonmangels` | AUPRC | 0.736 (ContextPred) | 0.587 ± 0.027 | 0.579 ± 0.029 |
| `cyp3a4_substrate_carbonmangels` | AUROC | 0.667 (CFA) | 0.705 ± 0.012 | 0.713 ± 0.021 |
| `cyp2c9_substrate_carbonmangels` | AUPRC | 0.474 (MiniMol) | 0.383 ± 0.038 | 0.346 ± 0.044 |
| `half_life_obach` | Spearman | 0.576 (CFA) | 0.552 ± 0.040 | 0.537 ± 0.025 |
| `clearance_microsome_az` | Spearman | 0.630 (MapLight + GNN) | 0.534 ± 0.019 | 0.541 ± 0.031 |
| `clearance_hepatocyte_az` | Spearman | 0.536 (CFA) | 0.460 ± 0.015 | 0.442 ± 0.009 |
| `herg` | AUROC | 0.880 (MapLight + GNN) | 0.850 ± 0.023 | 0.846 ± 0.013 |
| `ames` | AUROC | 0.871 (ZairaChem) | 0.835 ± 0.003 | 0.829 ± 0.006 |
| `dili` | AUROC | 0.956 (MiniMol) | 0.792 ± 0.015 | 0.798 ± 0.024 |
| `ld50_zhu` | MAE | 0.552 (BaseBoosting) | 0.545 ± 0.010 | 0.564 ± 0.016 |

</details>

---

## The idea, step by step

### 1. The data

We use 22 ADMET datasets from the [Therapeutics Data Commons (TDC)](https://tdcommons.ai/):

- **Classification tasks** answer yes/no questions, e.g. *"Does this molecule cross the blood-brain barrier?"* (`bbb_martins`)
  or *"Is it toxic to the liver?"* (`dili`).
- **Regression tasks** predict a number, e.g. *"How soluble is it in water?"* (`solubility_aqsoldb`).

The 22 datasets are merged into one table of **46,134 unique molecules** (every molecule RDKit could parse). Most molecules only have labels for a few of
the 22 tasks. The rest are blank, and the training code simply skips blanks.

### 2. Turning a molecule into numbers

Each molecule (written as a text string called a SMILES) becomes **1,032 numbers**:

- **1,024 fingerprint bits**: a Morgan fingerprint. Each bit says whether some small circular piece of the molecule
  (an atom and its neighbours) is present.
- **8 descriptors**: simple physical properties such as molecular weight, lipophilicity (logP) and polar surface area.

### 3. A fair exam

Molecules are split **70 / 10 / 20 %** into train / validation / test using a **scaffold split**: molecules with the
same core ring structure always stay together. The test set therefore contains *new kinds of molecules*, which is a much
harder and more realistic exam than a random split. Sizes: 32,293 train, 4,613 validation, 9,228 test.

### 4. The network

```
                                   ┌─ head 1  → caco2_wang
 molecule ─► shared "trunk" ─► ────┼─ head 2  → hia_hou
 (1,032 numbers)  (learns a        │    ⋮
                  general          └─ head 22 → ld50_zhu
                  representation)
```

One **shared trunk** learns a general-purpose description of a molecule. Then 22 tiny **heads**, one per task, read that
description and produce each prediction. Because the trunk is shared, learning about one property can help the others.
That is the *multitask* idea.

### 5. Two ways to train it

| | **Strategy A: "all at once"** | **Strategy B: "one task at a time"** |
|---|---|---|
| Each training step | Combines the errors of all tasks into one number and updates the network once | Visits the tasks one by one (in random order) and updates the network after **each** task |
| Balancing tasks with lots vs. little data | Weights each task's error by `n^alpha`, where `n` is its number of labels (`alpha=0`: all tasks equal, `alpha=1`: every label equal) | Scales each task's learning rate by `(n / typical n)^alpha` |
| Best settings found | `alpha=0.5`, one 512-unit layer, dropout 0.7, learning rate 0.002, batch 128 | `alpha=0.25`, one 512-unit layer, dropout 0.7, learning rate 0.001, batch 64 |

### 6. Finding the best settings (hyperparameter search)

For each strategy we tried **144 combinations** of settings (grid search). Every combination was trained with
**5 different random seeds** (720 training runs per strategy), because one seed alone is too noisy to compare close
settings. The winner is the setting with the best score on the **validation** set. The test set is only used at the very
end.

### 7. The control group

Our **single-task baseline** is 22 completely separate networks, one per task, with nothing shared. If multitask
training really helps, A and B should beat it.

### 8. Opening the black box: Integrated Gradients

To see *why* the model makes a prediction we use **Integrated Gradients** (IG). Picture sliding from an "empty,
average" molecule to the real molecule and recording how much each input feature pushes the prediction up or down along
the way. We do this for each of the 22 tasks and each of 5 trained models, then average. The results show:

- which fingerprint bits (and so which substructures) matter for each task,
- whether descriptors such as lipophilicity matter more than their small share of the inputs suggests,
- which tasks "think alike", measured by how similar their important features are,
- how consistent the explanations are between seeds.

![Integrated Gradients summary for blood-brain-barrier prediction](Final/ig_results/ig_A_composite_abc.png)

---

## What is in this repository

```
.
├── Final/                          ← the finished, publishable work (start here)
│   ├── Strategy_A_5seedHPT.ipynb   Step 1a: hyperparameter search for Strategy A
│   ├── Strategy_B_5seedHPT.ipynb   Step 1b: hyperparameter search for Strategy B
│   ├── Performance_comparison.ipynb  Step 2: single-task vs A vs B on the test set, plus all comparison figures
│   ├── IG_StrategyA.ipynb          Step 3a: Integrated Gradients explanations for Strategy A
│   ├── IG_StrategyB.ipynb          Step 3b: Integrated Gradients explanations for Strategy B
│   ├── Train_Valid_Curves.svg      Learning-curve figure
│   ├── cache/                      Pre-computed features and labels for all 46,134 molecules
│   ├── data/                       The 22 raw TDC datasets (.tab files)
│   ├── hpt_new_results/            Outputs of steps 1 and 2 (tables, best settings, figures)
│   └── ig_results/                 Outputs of step 3 (attribution tables, figures, saved models)
│
└── Initial/                        ← earlier prototypes and 1-seed experiments (kept for the record)
```

Every notebook is **heavily commented** and starts with a short explanation of what it does. The code that builds the
dataset, defines the network and computes the metrics is identical across the notebooks, so each one can be read and run
on its own.

---

## How to run it

### What you need

- **Python 3.10** (the notebooks were run on 3.10; nearby versions should work)
- **Jupyter** (Notebook or JupyterLab)
- These packages:

  | Package | Used for |
  |---|---|
  | `torch` | the neural networks |
  | `numpy`, `pandas`, `scipy`, `scikit-learn` | data handling and metrics |
  | `matplotlib`, `pillow` | figures |
  | `rdkit` | turning molecules into fingerprints and drawing them |
  | `PyTDC` | downloading the ADMET datasets (only needed if `Final/cache/` is missing) |
  | `captum` | Integrated Gradients (only the `IG_*` notebooks) |

- A **GPU is optional**. Everything runs on CPU, just more slowly. The code picks a GPU automatically if there is one.
- **Linux or macOS** (or **WSL** on Windows) for the two `*HPT` notebooks. They use `fcntl` file locking, which Windows
  does not have. The other three notebooks run anywhere.

### Set up

```bash
conda create -n admet-hpo python=3.10 -y
conda activate admet-hpo
conda install -c conda-forge rdkit -y
pip install torch numpy pandas scipy scikit-learn matplotlib pillow jupyter ipykernel captum PyTDC
python -m ipykernel install --user --name admet-hpo --display-name "Python (admet-hpo)"
```

The last line registers a Jupyter kernel with the name the notebooks expect. If you skip it, just pick any kernel from
the environment you created when Jupyter asks.

### Run

**Important: open Jupyter from inside the `Final/` folder.** The notebooks use relative paths such as `cache/...` and
`hpt_new_results/...`.

```bash
cd Final
jupyter lab
```

All results are already saved in the repository, so you can **skip straight to reading the notebooks and the output
files**. To reproduce them, run the notebooks in this order (each cell top to bottom):

| Order | Notebook | What it does | Needs | Produces |
|---|---|---|---|---|
| 1a | `Strategy_A_5seedHPT` | Grid search for Strategy A (144 configs × 5 seeds) | `cache/` | `hpt_new_results/strategyA_5seed.csv` and `strategyA_5seed_best_config.json` |
| 1b | `Strategy_B_5seedHPT` | Same for Strategy B | `cache/` | `hpt_new_results/strategyB_5seed.*` |
| 2 | `Performance_comparison` | Retrains single-task, A and B on 5 seeds, scores them on the test set, compares with the leaderboard | best-config JSONs from step 1 | `hpt_new_results/perf_*` files |
| 3a | `IG_StrategyA` | Retrains A's best config, runs Integrated Gradients, draws the figures | best-config JSON from step 1a | `ig_results/ig_A_*` files |
| 3b | `IG_StrategyB` | Same for Strategy B | best-config JSON from step 1b | `ig_results/ig_B_*` files |

Tips:

- The grid searches are **resumable**. If you stop one, run it again and it carries on where it left off.
- For a quick test, set `MAX_CONFIGS = 2` in the settings cell of a `*HPT` notebook.
- If `Final/cache/admet_features.npz` is missing, the first cell that needs it rebuilds it from the internet using
  PyTDC. This takes a while but only happens once.

---

## Reading the output files

**`Final/hpt_new_results/`**

| File | What it is |
|---|---|
| `strategyA_5seed.csv`, `strategyB_5seed.csv` | One row per training run: the settings, the seed, and the validation scores |
| `strategyA_5seed_best_config.json`, `strategyB_5seed_best_config.json` | The winning settings for each strategy |
| `perf_test_tdc.csv` | Test scores in each task's official metric, per model and seed |
| `perf_single_vs_multitask_test.csv` | Test scores and losses, per model and seed |
| `perf_leaderboard_comparison.csv` | Our results next to the TDC leaderboard #1 |
| `perf_relative_gain_vs_ntrain.csv` | How much multitask gains over single-task, versus how much data a task has |
| `perf_test_predictions.npz` | Raw test predictions of every model (so figures can be redrawn without retraining) |
| `perf_*.png / .svg / .pdf` | The figures |
| `*.csv.lock` | Harmless lock files used while the search was writing results |

**`Final/ig_results/`**

| File | What it is |
|---|---|
| `ig_A_feature_importance.csv` (and `_B_`) | For every task and every one of the 1,032 features: its importance, direction (raises or lowers the prediction) and its spread across seeds |
| `ig_*_attributions.npz` | The raw attribution numbers |
| `ig_*_seed_stability.csv` | How consistent the top-20 features are between seeds |
| `ig_*_task_similarity.csv` | How similar the tasks' important features are |
| `ig_A_bit_fragments.csv` | The actual substructures behind selected fingerprint bits |
| `models_A/`, `models_B/` | Saved trained models (`.pt`), so the IG notebooks do not have to retrain |
| `*.png / .pdf` | The figures |

---

## Glossary

| Term | Plain-English meaning |
|---|---|
| **ADMET** | Absorption, Distribution, Metabolism, Excretion, Toxicity: what a body does to a drug and what a drug does to a body |
| **Multitask learning** | Training one model on several related tasks at once so they can help each other |
| **Trunk / head** | The shared part of the network / the small task-specific part at the end |
| **SMILES** | A text way of writing a molecule, e.g. `CCO` is ethanol |
| **Morgan fingerprint** | A list of yes/no flags describing which small substructures a molecule contains |
| **Descriptor** | A simple measured or computed property of a molecule (weight, polarity, ...) |
| **Scaffold split** | Splitting data so molecules with the same core structure stay together, which makes testing on *new* chemistry |
| **Train / validation / test** | Data for learning / for choosing settings and stopping / for the final honest score |
| **Hyperparameter** | A setting chosen by a person, not learned by the model (learning rate, dropout, ...) |
| **Grid search** | Trying every combination from a list of settings |
| **Seed** | A number that fixes the random choices in a run. Using several seeds shows how much a result depends on luck |
| **Early stopping** | Stop training when the validation score stops improving, and keep the best version |
| **Dropout** | Randomly switching off parts of the network during training so it does not just memorise |
| **AUROC / AUPRC** | Scores for yes/no predictions (1.0 = perfect). Higher is better |
| **Spearman** | How well predicted values rank molecules in the right order (1.0 = perfect). Higher is better |
| **MAE** | Average size of the prediction error. Lower is better |
| **Integrated Gradients (IG)** | A method that credits each input feature for its share of a prediction |
| **Attribution** | The credit IG assigns to one feature |
| **Jaccard overlap** | How much two lists share: 1 = identical, 0 = nothing in common |

---

## Things to know

- **The single-task control was not tuned like A and B.** It uses a fixed default learning rate (0.1), and the cell that
  would tune it is commented out in `Performance_comparison.ipynb`. Strategies A and B use tuned learning rates of about
  0.001 to 0.002. The size of the multitask advantage over single-task should be read with that in mind, because it may
  overstate the benefit of multitask learning. The A-versus-B comparison is unaffected.
- **A and B are close.** Treat "A beats B on 17 of 22 tasks" as a small edge, not a decisive win.
- **Fingerprint bits can collide.** One bit can stand for several different substructures. `ig_A_bit_fragments.csv`
  lists what is actually behind each bit that was examined.
- **IG explains the model, not chemistry.** An important feature is one the *model* relies on. It is not proof of a
  causal chemical effect.
- **Leaderboard numbers are a snapshot.** The #1 scores are hard-coded in `Performance_comparison.ipynb` and will go out of
  date as the leaderboard changes.
- **Random seeds differ between notebooks.** The sweeps and the performance comparison use seeds 2, 4, 8, 16 and 32. The
  Strategy B IG notebook uses seeds 0 to 4.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `FileNotFoundError: cache/admet_features.npz` or similar | Jupyter was started from the wrong folder. Start it from `Final/`. |
| `ModuleNotFoundError: fcntl` | You are on Windows. Run the `*HPT` notebooks under WSL. |
| `ModuleNotFoundError: captum` / `rdkit` / `tdc` | Install the missing package (see **Set up**). PyTDC is imported as `tdc`. |
| Kernel `admet-hpo` not found | Run the `ipykernel install` line in **Set up**, or choose any kernel from your environment. |
| RDKit prints deprecation warnings about fingerprints | Safe to ignore. |
| Out of GPU memory | In the `IG_*` notebooks lower `IG_BATCH`. In any notebook you can force CPU by setting `DEVICE = torch.device("cpu")` in the first code cell. |

---

## Credits and licence

- Datasets: [Therapeutics Data Commons](https://tdcommons.ai/) (Huang et al., *NeurIPS Datasets and Benchmarks*, 2021).
- Integrated Gradients: Sundararajan, Taly and Yan, *Axiomatic Attribution for Deep Networks*, ICML 2017, via the
  [Captum](https://captum.ai/) library.
- Molecule handling: [RDKit](https://www.rdkit.org/).
- Code and analysis: ChBE 8803 Team 7.
- Released under the [MIT licence](Initial/LICENSE).
