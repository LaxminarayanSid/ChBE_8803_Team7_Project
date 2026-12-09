# Final: the publishable code and results

This folder holds the finished notebooks and all of their saved outputs. The full project explanation, results summary,
glossary and setup instructions are in the [main README](../README.md).

**Run order** (open Jupyter from inside this folder, because the notebooks use relative paths):

1. `Strategy_A_5seedHPT.ipynb` and `Strategy_B_5seedHPT.ipynb`: hyperparameter searches (Linux/macOS/WSL only)
2. `Performance_comparison.ipynb`: single-task vs Strategy A vs Strategy B, plus the comparison figures
3. `IG_StrategyA.ipynb` and `IG_StrategyB.ipynb`: Integrated Gradients explanations

| Folder | Contents |
|---|---|
| `cache/` | Pre-computed features and labels (46,134 molecules × 22 tasks) |
| `data/` | The 22 raw TDC datasets |
| `hpt_new_results/` | Search results, best settings, test scores and comparison figures |
| `ig_results/` | Integrated Gradients tables, figures and saved models |
