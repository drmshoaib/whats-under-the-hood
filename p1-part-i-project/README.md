# Part I project: five classifiers, 50,000 film reviews

A companion project to Part I of *What's Under the Hood?* (Lectures 1–5). It trains linear regression, logistic
regression, k-nearest neighbours, Naive Bayes and a linear support vector machine on the same bag-of-words features to
classify IMDb film reviews as positive or negative, and tests one claim from each lecture against the results. A
learning curve compares the five as the training set grows.

## Files

| File | Purpose |
|---|---|
| `p1_part_i_project.ipynb` | The notebook, saved with the outputs of a clean top-to-bottom run. |
| `p1_source.py` | Source of the notebook: plain Python with `# %%` cell markers. Edit this, not the `.ipynb`. |
| `build_notebook.py` | Converts the source to the notebook and executes it in a fresh kernel. |
| `figures/` | Figures written by the notebook. |

## Data

The Large Movie Review Dataset (Maas et al., 2011): 25,000 training and 25,000 test reviews, each labelled positive or
negative. The notebook downloads the Parquet copy published by the Stanford NLP group on Hugging Face
(`stanfordnlp/imdb`) on first run, caches it outside the repository (`~/.cache/wuth/imdb`, or the folder named by the
`WUTH_DATA` environment variable) and checks it against SHA-256 checksums written into the notebook. The data are not
committed to this repository.

Section 1 of the notebook audits and cleans the data in the open: HTML markup and character entities, duplicate
reviews within each split, and reviews that appear in both the training and the test set. Each step is logged and the
result is checked with assertions.

## Running it

```bash
python build_notebook.py
```

The first run downloads about 41 MB. A full run takes several minutes on a laptop; the k-nearest-neighbour and
learning-curve sections take most of the time. To open the notebook interactively instead, run it in Jupyter from this
folder.

Package versions used for the saved outputs: Python 3.14, NumPy 2.5, pandas 3.0, scikit-learn 1.8, matplotlib 3.10,
pyarrow 24.0 (for reading Parquet), nbformat 5.11 and nbclient 0.11 (for `build_notebook.py`).

## Reference

Maas, A. L., Daly, R. E., Pham, P. T., Huang, D., Ng, A. Y. and Potts, C. (2011). Learning word vectors for sentiment
analysis. *Proceedings of the 49th Annual Meeting of the Association for Computational Linguistics*, 142–150.
