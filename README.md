# MIST: Multimodal Interpretation of Single-molecule Trajectories

[![bioRxiv](https://img.shields.io/badge/bioRxiv-10.64898%2F2026.11.05.764606-bd2736)](https://doi.org/10.64898/2026.11.05.764606)
[![BioImage Archive](https://img.shields.io/badge/BioImage%20Archive-10.6019%2FS--BIAD4520-007c82)](https://doi.org/10.6019/S-BIAD4520)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

<p align="center">
  <img src="images/MIST.png" width="989" alt="MIST">
</p>

Single-molecule tracking (SMT) measures molecular dynamics directly in living cells, but motion alone rarely specifies the underlying biological process. MIST brings the paradigm of image-based profiling to single molecules: it integrates trajectory dynamics, emitter properties and cellular context (cell geometry and nucleoid organisation) into a common, reusable phenotype space. Multimodal context more than doubles protein-specific information relative to trajectory features alone, a gap that learned trajectory representations do not close.

MIST is modular. New feature families, including learned features, can be added, and their semantic content measured with the same unsupervised and supervised analyses. Density-based clustering identifies molecular phenotypes de novo, SHAP explains them, and occupancy profiles describe the distribution of molecules on the MIST landscape. New proteins, mutants or conditions are projected into a fixed reference space.

## Pipeline

Notebooks 01–03 are pre-processing steps that prepare the input of the MIST pipeline (04).

| Notebook | Step |
|---|---|
| `01_add_imaging_data.ipynb` | Uploads the imaging data (H5) to S3 storage and adds the experiment metadata to the database |
| `02_add_mask_omnipose.ipynb` | Adds the cell masks generated in Omnipose to the database |
| `03_2ch_tracking.ipynb` | Detects localisations and links them into trajectories (trackpy), reads the second-channel (nucleoid) signal, writes csv files per field of view |
| `04_MIST_pipeline.ipynb` | MIST pipeline, see below |

### MIST pipeline

`04_MIST_pipeline.ipynb` takes the csv files written by `03_2ch_tracking.ipynb`, and the masks and metadata recorded in the database.

- **Features** (sections 2–3): features per trajectory in four families: tracking, emitter properties, cellular coordinates and morphology. Correlated features are pruned; the rest are robust-scaled, filtered for outliers, Yeo-Johnson transformed and selected by their PCA and LDA rankings.
- **Phenotype space** (sections 4, 5, 7): protein centroid distances, UMAP embedding, HDBSCAN populations, population profiles in cellular coordinates.
- **Information content and interpretation** (sections 6, 8, 10): intrinsic dimension and classification per feature family, comparison with learned features (CNN-Transformer, DeepSPT), SHAP explanations, analysis of a selected population.
- **Occupancy and unseen data** (sections 9, 11): occupancy profiles, projection of new samples into the fixed reference space, perturbation strength.

To reproduce the reference run on MISTD_v0.1, make the four selections in section 1 (output directory, input folder, DL features pickle, DeepSPT features npz), then run the cells top to bottom. The learned features are computed outside `04_MIST_pipeline.ipynb`. Figure panels (svg), checkpoint pickles, a log file and an html run summary are written to the output directory.

To use your own data, adapt the strain-to-protein maps (section 2), review the feature drop lists against the PCA and LDA rankings (section 3), and keep the native HDBSCAN labels (section 7).

## Data
MISTD v0.1, the multimodal dataset (live *E. coli*; 7.8M localisations, 0.3M trajectories, 5.7k cells, 3+ biological replicates), can be used to test the pipeline.
Raw movies (.h5), Omnipose cell masks and tracking tables are available at the BioImage Archive: [S-BIAD4520](https://doi.org/10.6019/S-BIAD4520).


## Installation

```console
git clone https://github.com/Makelalab/Multimodal-Interpretation-of-Single-molecule-Trajectories-MIST.git
cd Multimodal-Interpretation-of-Single-molecule-Trajectories-MIST
```

The notebooks need Python 3.12 or newer.

**conda**
```console
conda env create -f environment.yml
conda activate smpp
```

**CSC Roihu (Tykky container)**
```console
bash install_puhti_container.sh
```
See the CSC documentation on [Tykky](https://docs.csc.fi/computing/containers/tykky/) and on [Tykky environments in Jupyter](https://docs.csc.fi/computing/webinterface/jupyter/#tykky-installations).

**pip**
```console
pip install -r requirements.txt
```

## Configuration

Create `config.env` in the repository folder with the following variables. The file is listed in `.gitignore`, so it stays local.

- `SMPP_INPUT_DIR`: folder where the file choosers start
- `SMPP_DATABASE`: experiment database (tab-separated)
- `SMPP_DATA_DIR`: masks and metadata, with the subfolders `analysis/masks_omni`, `meta_xml` and `temp_backups`
- `SMPP_S3_ENDPOINT`, `SMPP_S3_BUCKET`: S3 storage of the imaging data
- `SMPP_CONTAINER_DIR` (optional): install location of the CSC container

boto3 reads the S3 credentials in the standard way: `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY` in `config.env`, or `~/.aws/credentials` (on CSC: `module load allas`, then `allas-conf --mode s3cm`). On some systems uploads also need `AWS_REQUEST_CHECKSUM_CALCULATION=when_required` and `AWS_RESPONSE_CHECKSUM_VALIDATION=when_required`.

## Citation

Redchuk T., Rehm L., Sui Y., Mäkelä J. Multimodal cellular context enables molecular phenotyping from single-molecule trajectories. bioRxiv (2026). https://doi.org/10.64898/2026.11.05.764606
