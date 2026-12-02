# MethylRich-ATOMseq

Analysis code for **MethylRich-ATOMseq**, a cfDNA methylation sequencing assay
for lung cancer detection. The repository covers the three analysis stages used
in the study:

1. **NGS processing** — FASTQ → fastp → UMI → HISAT-3N → deduplication →
   Bismark methylation calling → 300-bp window depth/methylation tables.
2. **Feature extraction** — window tables → region × sample matrices for four
   channels: `depth`, `meth`, `Entropy`, `MBS`.
3. **Model training** — four-channel tensors → CNN → repeated stratified
   cross-validation, consensus scores and risk tiers.

Figure generation, manuscript editing and patient-level data are **not** part of
this repository.

## Repository layout

```
config/
  config.yml                 paths, thresholds and resource settings
  sample_sheet.example.tsv   input sample sheet template
data/
  regions_demo_500.bed       500 demo windows (not the study region set)
src/methylrich/
  ngs/                       FASTQ → window tables
  features/                  window tables → four-channel matrices
  model/                     tensors → CNN / baselines → CV and metrics
  cli.py                     command line entry point
tests/                       synthetic-data tests (no patient data required)
```

## Requirements

- Python ≥ 3.8
- Python packages: `pyyaml`, `numpy`, `pandas`, `scipy`, `scikit-learn`, `pysam`
- PyTorch ≥ 1.13 (CPU is sufficient) for model training
- External tools on `PATH`:
  - [fastp](https://github.com/OpenGene/fastp)
  - [HISAT-3N](https://github.com/DaehwanKimLab/hisat2) (`hisat-3n`)
  - `samtools`, `bedtools`
  - [Bismark](https://github.com/FelixKrueger/Bismark)
    (`bismark_methylation_extractor`, `deduplicate_bismark`)
  - [mHapTk](https://github.com/InternetOfMethylation/mHapTk) for the
    `Entropy` and `MBS` channels

## Installation

```bash
git clone https://github.com/leemzheg/MethylRich-ATOMseq.git
cd MethylRich-ATOMseq

python -m venv .venv
source .venv/bin/activate
pip install -e .            # analysis stages
pip install -e ".[model]"   # adds PyTorch
```

Or install the requirements directly:

```bash
pip install -r requirements.txt
pip install -r requirements-model.txt
```

The package can also be run from a source checkout without installation:

```bash
PYTHONPATH=src python -m methylrich --help
```

## Inputs

### Sample sheet

A tab-separated file with at least `sample` and `label` columns (see
`config/sample_sheet.example.tsv`):

```
sample	label	stage
SAMPLE001	lung_cancer	IA1
SAMPLE006	healthy	unknown
```

- `label`: `lung_cancer` or `healthy` (configurable in `config/config.yml`).
- `stage`: optional pathological stage; `unknown` is allowed.

### FASTQ files

Files are expected as `<sample>_1.fq.gz` and `<sample>_2.fq.gz` under one of the
directories in `input.fastq_dirs`.

### Reference files

Set these paths in `config/config.yml`:

| Key | Content |
|---|---|
| `reference.genome_fasta` | HISAT-3N index prefix |
| `reference.bismark_genome` | Bismark bisulfite genome directory |
| `reference.window_bed` | 300-bp windows with a `CG_num` column (column 4 = region ID) |
| `reference.genome_file` | two-column `chrom<TAB>length` genome file |
| `reference.cpg_bed` | CpG positions (autosomes) |
| `reference.region_bed` | region subset used for the matrices |

`data/regions_demo_500.bed` contains **500 demo windows** for testing the code
path. It is a random subset, not the region set used in the study. For a full
analysis, provide your own region BED and set `model.h_size` / `model.w_size`
to match its dimensions. A region BED can also be rebuilt from a window BED:

```bash
python -m methylrich features --build-region-bed
```

The default demo configuration uses a 20 × 25 grid (500 regions). For a full
region set, change these values in `config/config.yml` (for example 200 × 200
for 40,000 regions).

## Quick start

Edit `config/config.yml` first (sample sheet, reference paths, FASTQ directory,
resource limits). Then:

```bash
# 1) NGS: smoke test with 2 Gb per library
python -m methylrich ngs --samples SAMPLE001 --data-gb 2

# full run for all samples in the sheet
python -m methylrich ngs

# 2) Four-channel feature matrices
python -m methylrich features --samples SAMPLE001

# 3) CNN: 5-fold cross-validation, repeated (8 workers x 7 threads)
python -m methylrich model --shards 8

# Optional: logistic-regression baseline on the same folds
python -m methylrich model --method lr

# Optional: window-position permutation control
python -m methylrich model --permute-windows 7
```

`--data-gb 2` keeps only ~2 Gb of reads per library. A subset is useful to test
the whole chain quickly; it is **not** enough for the final feature matrices
because many CpG sites will fall below the 5× depth threshold.

## Resource model

The default configuration is tuned for a 64-core / 125-GB node:

- 4 samples processed in parallel;
- 14 threads per HISAT-3N alignment (4 × 14 = 56);
- 4 threads for sort/dedup/methylation post-processing;
- total 60 threads, leaving headroom for the OS.

The scheduler acquires CPU and memory per stage, retries OOM-killed stages with
reduced resources, and writes one log per sample and stage. For a smaller
machine, lower `resources.cpu_total`, `max_samples_parallel`, and
`stage.align.threads`.

## Outputs

```
results/
  ngs/
    <sample>/01.fastp/ ...
    <sample>/02.umi/ ...
    <sample>/03.align/ ...
    region_depth/<sample>.300bp_depth.txt
    region_meth/<sample>.300bp_meth.txt
  features/
    depth.<tag>.txt
    meth.<tag>.txt
    mHapTk/03.summary_stat/<tag>.Entropy.tsv
    mHapTk/03.summary_stat/<tag>.MBS.tsv
  model/
    predictions.tsv          outer-fold predictions
    inner_predictions.tsv    inner-fold predictions (threshold derivation)
    fold_metrics.tsv         per-fold AUC, threshold and epoch
    consensus.tsv            per-sample mean score across repeats
    tiers.tsv                low/intermediate/high risk tiers
    fold_thresholds.tsv      leave-one-fold-out thresholds
    summary.json             AUC, CI, sensitivity and tier counts
    resolved_config.yml      exact configuration used for the run
```

## Model protocol

- Outer loop: stratified 5-fold cross-validation, repeated 50 times
  (seeds 42–91).
- Inner loop: each outer training fold is split again (stratified, 20%) for
  early stopping. Scaling statistics are computed on the inner training set only.
- Thresholds: leave-one-fold-out. For each fold, the 98%-sensitivity and
  90%-specificity thresholds are derived from the consensus scores of the other
  four folds, so the tiered samples never contribute to their own threshold.
- Consensus score: mean out-of-fold score across all repeats.
- Confidence intervals: patient-level bootstrap (2,000 resamples).
- Risk tiers: `< t_low` low, `[t_low, t_high)` intermediate, `≥ t_high` high.

Performance is cohort-dependent, so this repository does not report a headline
AUC or include fitted models.

`Entropy` and `MBS` must be computed with the official mHapTk implementation.
The native implementation in `features/mhap.py` is retained for cross-checking
only.

## Tests

The tests use synthetic data and do not require patient data or reference
genomes. The model smoke test requires PyTorch and is skipped otherwise.

```bash
python tests/run_all.py
```

The NGS stage needs the external tools and real FASTQ files; a 2-Gb smoke run is
the recommended first check on a new server.

## Data availability

No patient data, FASTQ files, individual-level genotypes or study region sets
are included. `data/regions_demo_500.bed` contains 500 demo windows with
reference-genome coordinates only.

## Citation

If you use this code, please cite the corresponding MethylRich-ATOMseq
publication.

## License

MIT License; see [LICENSE](LICENSE).
