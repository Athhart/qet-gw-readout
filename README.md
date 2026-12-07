# Energetic readout of gravitational-wave imprints on vacuum correlations

Code and data for the paper by Alexander Hartsink and Chenan Wei,
*Energetic readout of gravitational-wave imprints on vacuum correlations* (2026).

## Contents

| Folder | What it holds |
|---|---|
| `src/` | Model (`qetgw.py`), data generation, plotting and validation scripts |
| `data/` | CSV files behind every numerical figure |
| `results/` | Test report (`pytest.txt`), numerical checks (`validation.json`), environment and provenance records |
| `tests/` | `pytest` test suite |
| `figures/` | Output folder for regenerated figures |
| `manuscript/` | Output folder for the generated numerical table |

## Setup

Python 3.13 was used (see `results/environment.json`).

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Reproducing the results

```bash
python src/make_results.py    # recompute all CSVs in data/ and draw the figures (about 3 minutes)
python src/plot_results.py    # redraw the figures from the saved CSVs only (seconds)
python src/validation.py      # independent numerical cross-checks -> results/
python src/write_table.py     # Table I as LaTeX -> manuscript/numerical_example.tex
python -m pytest -q tests     # test suite (45 tests)
```

`src/make_protocol.py` rebuilds the two schematic figures (Figs. 1 and 2) from TikZ
and needs a working `pdflatex` and `pymupdf`. It is only required when editing those figures.

## Citation

If you use this code, please cite the paper (reference to be added on publication).

## License

MIT, see `LICENSE`.
