<div align="center">

# VAE-BGM Tabular Data Generator

**Latent-space mixture modeling**

[![Paper](https://img.shields.io/badge/Paper-2024-24476e)](https://doi.org/10.23919/EUSIPCO63174.2024.10715230) [![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/) [![License: MIT](https://img.shields.io/badge/License-MIT-218653)](LICENSE)

<img src="docs/overview.svg" alt="VAE-BGM Tabular Data Generator: conceptual workflow of the published method" width="100%">

[Paper](https://doi.org/10.23919/EUSIPCO63174.2024.10715230) · [Getting started](#getting-started) · [Data and reproducibility](#data-and-reproducibility) · [Citation](#citation)

</div>

## Overview

A tabular data generator that fits a Bayesian Gaussian mixture model to the learned latent space of a variational autoencoder, then decodes samples from that mixture. The study compares generative quality and utility with alternative models on mixed-type tabular data.

### What's included

- VAE-BGM and VAE-Gauss training and CTGAN baseline.
- Prepared Adult, METABRIC and STD workflows.
- Saved evaluation summaries and reproducibility instructions for the original paper.

## Getting started

The original/current documented Python environment is **3.11** (original paper: Python 3.8). Windows or Linux.

```bash
git clone https://github.com/Patricia-A-Apellaniz/vae-bgm_data_generator.git
cd vae-bgm_data_generator
python -m venv .venv
source .venv/bin/activate  # Linux/macOS; on Windows use .venv\\Scripts\\activate
python -m pip install -r requirements.txt
```

The current environment described by the project uses Python 3.11; the paper used Python 3.8. The requirements file preserves existing pins and unpinned entries. Check the installed environment before retraining. The commands below document the workflow; they are not a claim that the current environment has been independently tested.

## Running the experiments

### Show the manuscript results

Install the dependencies in `requirements.txt` and run these commands from
the repository root.

```sh
python main_generator.py
python main_sota.py
```

The default configuration in `utils.py` sets `args['train']`, `args['eval']`
and `args['mmd']` to `False`. Both scripts then read the saved `results.pkl`
files for Adult, METABRIC and STD.

| Script | Saved results | Models |
| --- | --- | --- |
| `main_generator.py` | `results/manuscript/output_generator/` | VAE-BGM and VAE-Gauss |
| `main_sota.py` | `results/manuscript/output_sota/` | CTGAN |

`SAVED_VAE_RESULTS` is the generator's report folder relative to the repository's
`results/` directory. Its default value is `manuscript/output_generator`.
To view another saved run, keep the three flags disabled and set
`SAVED_VAE_RESULTS` to that folder's path relative to `results/`. For example,
use `output_generator_paper_full_runs` to read a saved run from
`results/output_generator_paper_full_runs/`. The selected folder must contain
`<dataset>/bgm/results.pkl` and, when `args['gauss']` is enabled,
`<dataset>/gauss/results.pkl`. The CTGAN report uses its own folder.

For VAE-BGM and VAE-Gauss, each summary reports
the three seeds with the lowest Random Forest discrimination accuracy out of
the 15 saved seeds. The displayed metrics are discrimination accuracy,
statistical quality and downstream utility.

### Train and evaluate the original model

In `utils.py`, keep `RUN_DECODER_FULL = False`, set `args['train']` and
`args['eval']` to `True`, and run
`main_generator.py`. The run uses Adult, METABRIC and STD, 15 seeds, a batch
size of 500 and up to 1,000 epochs with early stopping. It writes to
`results/output_generator_paper_full_runs/`. Run `main_sota.py` afterwards
to train and evaluate CTGAN using the prepared data. CTGAN writes to
`results/output_sota_runs/`.

The manuscript summaries are included in Git. Run outputs such as weights,
synthetic datasets and figures are generated locally.

## Data and reproducibility

Benchmarks include [Adult (UCI)](https://archive.ics.uci.edu/dataset/2/adult), METABRIC, and STD. For the latter two consult the paper's references and original survival dataset providers; [PyCox](https://github.com/havakv/pycox) provides access to METABRIC. Review the preprocessing routines and source-specific terms.

- Cite the original data providers as well as the publication. Public availability is not a blanket right to redistribute data or pretrained artifacts.
- Dataset-specific licenses, consent conditions and access restrictions remain applicable. The repository software license does not override them.
- Keep experiment configurations, random seeds, package versions and the Git commit used for a run (e.g. `git rev-parse HEAD`). Save the installed environment with `python -m pip freeze` after confirming the scripts work.
- No paper-specific Git tag or archival software DOI has been established by this documentation update; cite the publication DOI and record the precise Git commit used. Existing saved models and results are provided where available. Treat regeneration and comparison against the published results as separate verification steps.

This generator is also used in [federated synthesis experiments](https://github.com/Patricia-A-Apellaniz/fed_vae).

## Citation

Patricia A. Apellániz, Juan Parras, Santiago Zazo (2024). *An Improved Tabular Data Generator with VAE-GMM Integration.* 2024 32nd European Signal Processing Conference (EUSIPCO). [DOI: 10.23919/EUSIPCO63174.2024.10715230](https://doi.org/10.23919/EUSIPCO63174.2024.10715230).

```bibtex
@inproceedings{apellaniz2024vaebgmdatagenerator,
  title = {An Improved Tabular Data Generator with VAE-GMM Integration},
  author = {Apellániz, Patricia A. and Parras, Juan and Zazo, Santiago},
  booktitle = {2024 32nd European Signal Processing Conference (EUSIPCO)},
  year = {2024},
  doi = {10.23919/EUSIPCO63174.2024.10715230}
}
```

Machine-readable citation metadata: [CITATION.cff](CITATION.cff).

## License

The repository's original software is distributed under the [MIT License](LICENSE), subject to any separate terms governing third-party materials.

## Contact

Patricia A. Apellániz · [Research website](https://patricia-a-apellaniz.github.io/) · [patricia.alonsod@upm.es](mailto:patricia.alonsod@upm.es)
