# Model visualizations

Run from project root:

```bash
python -m evaluation.generate_model_visualizations
```

**Output folder:** `visualizations/models/`

| File pattern | Description |
|--------------|-------------|
| `*_architecture.png` | Keras `plot_model` graph (requires **Graphviz** + `pip install pydot`) |
| `*_architecture_overview.png` | Text summary as image (works without Graphviz) |
| `*_top_layers_params.png` | Bar chart of top 20 layers by parameter count |
| `*_summary.txt` | Plain-text `model.summary()` |
| `all_models_parameter_overview.png` | Bar chart comparing total parameters across all models |

**Install Graphviz (optional, for full architecture graphs):**

- Windows: [Graphviz download](https://graphviz.gitlab.io/download/), add `dot.exe` to PATH  
- Then: `pip install pydot graphviz`
