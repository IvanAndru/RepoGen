# RepoGen Data and Resource Installation Guide

This guide explains how to install all RepoGen resources in the correct order so the full pipeline can run.

It covers:
- automatic downloads handled by `repogen setup-resources`
- manual resources that require user action
- derived resources that are generated after manual files are present
- both local (Linux/WSL) and HPC workflows

This document matches the current `configs/resources.yaml` and current code paths in `repogen/data/resources.py`.

## 1) Before you start

You need:
- a Linux shell (native Linux, WSL, or HPC login node)
- the RepoGen repository cloned locally
- enough disk space for large resources

Approximate disk footprint for all resources can exceed 100 GB depending on GTEx and PredictDB selections.

Recommended minimum free space:
- branch A/B only: 40 to 60 GB
- full resources including GTEx and MetaBrain: 120+ GB

## 2) Use a consistent repo root

All commands below assume you are in the repository root, for example:
- local or WSL: `~/RepoGen`
- HPC: `/path/to/RepoGen`

Set:

```bash
cd /path/to/RepoGen
```

## 3) Prepare the environment

Create and activate the environment:

```bash
conda env create -f envs/repogen.yaml
conda activate repogen
pip install -e .
```

Check CLI:

```bash
repogen info
```

## 4) Run automatic resource setup first

Run:

```bash
repogen setup-resources --config configs/resources.yaml --target-dir .
```

What this does:
- downloads automatic resources
- skips manual resources and prints where to place them
- generates derived resources only if source files already exist

Important:
- this command is idempotent
- rerunning is safe and is the standard way to re-check status

## 5) Install manual resources (in order)

Install manual resources in the order below, then rerun `setup-resources`.

### 5.1 `ncbi_gene_loc` (required for MAGMA proximity annotation)

Target path:
- `resources/reference/NCBI37.3.gene.loc`

Expected format:
- MAGMA gene location text file (tab-delimited)
- no compression at final path

Source:
- MAGMA website: <https://cncr.nl/research/magma/>
- historical direct URL used in many MAGMA tutorials: `https://ctg.cncr.nl/software/MAGMA/aux_files/NCBI37.3.zip`

Notes:
- the historical direct URL may redirect depending on server behavior
- if it redirects, download from the MAGMA page manually

Example command sequence:

```bash
mkdir -p resources/reference /tmp/repogen_dl
curl -L "https://ctg.cncr.nl/software/MAGMA/aux_files/NCBI37.3.zip" -o /tmp/repogen_dl/NCBI37.3.zip
file /tmp/repogen_dl/NCBI37.3.zip
unzip -j /tmp/repogen_dl/NCBI37.3.zip "NCBI37.3.gene.loc" -d resources/reference/
```

The `file` command must report a zip archive, not HTML text.

Validation:

```bash
test -s resources/reference/NCBI37.3.gene.loc && head -n 3 resources/reference/NCBI37.3.gene.loc
```

### 5.2 `biomart_dico1`, `biomart_dico2`, `biomart_dico3` (required for gene ID conversion)

Target paths:
- `resources/reference/biomart_dico1`
- `resources/reference/biomart_dico2`
- `resources/reference/biomart_dico3`

Source:
- Ensembl BioMart: <https://www.ensembl.org/biomart/martview>

Dataset and build:
- database: Ensembl Genes
- dataset: Human genes (GRCh37 archive for hg19 compatibility)

Export each file as plain TSV with exactly 2 columns:

`biomart_dico1`:
- column 1: Ensembl Gene ID
- column 2: Gene symbol

`biomart_dico2`:
- column 1: Gene symbol
- column 2: Ensembl Gene ID

`biomart_dico3`:
- column 1: UniProtKB/Swiss-Prot ID
- column 2: Ensembl Gene ID

Critical formatting rule:
- remove any header row
- files must be two-column TSV text files

Validation:

```bash
awk -F'\t' 'NF<2{bad=1} END{exit bad}' resources/reference/biomart_dico1
awk -F'\t' 'NF<2{bad=1} END{exit bad}' resources/reference/biomart_dico2
awk -F'\t' 'NF<2{bad=1} END{exit bad}' resources/reference/biomart_dico3
head -n 3 resources/reference/biomart_dico1
```

### 5.3 `pdsp_ki` (optional source in drug loader)

Target path:
- `resources/drugs/pdsp_ki.csv`

Source:
- The PDSP Ki database, from the NIMH Psychoactive Drug Screening Program.
  The page this file was obtained from,
  `https://pdsp.unc.edu/databases/kidb.php`, no longer resolved as of
  2026-12-02, and the file carries no version of its own, so the copy in use
  is identified by the checksum pinned in `configs/resources.yaml`. Keep that
  copy: a different export of the database would change drug-target pairs
  and so the results.

Expected format:
- CSV
- include drug and target columns (loader auto-detects common names)

Columns the loader reads beyond those two, each optional and each detected by
name. An export missing one still loads, with the consequence given:

| column in the shipped export | what it is used for | if it is absent |
|---|---|---|
| `Species` | keeps human rows, and excludes rows the file marks as doubtful with a question mark | every species is kept |
| `Unigene` | the gene where the curated target dictionary is silent, which is most of the file | only the dictionary maps, leaving about two thirds of human rows unmapped |
| `ki Note` | tells a measurement from a bound: `Ki >` reports no binding and makes no pair, `Ki <` keeps the pair without an exact value | every Ki is read as an exact measurement, so bounds enter as values |
| `Hotligand` | tells a binding assay from a functional read-out, which is typed `functional` rather than `Ki` | every value is read as a binding constant |
| `Number` | names the row a kept affinity came from | rows are named by position in the file |

A Ki outside 0.01 to 100,000 nM is dropped, which is the range ChEMBL
accepts; the file contains values far outside it.

Validation:

```bash
python - <<'PY'
import pandas as pd
df = pd.read_csv("resources/drugs/pdsp_ki.csv", nrows=5)
print(df.columns.tolist())
print(df.head(3).to_string(index=False))
PY
```

### 5.4 LINCS manual resources (`lincs_l1000`, `lincs_gene_metadata`, `lincs_compound_metadata`)

Target paths:
- `resources/drug_signatures/level5_beta_trt_cp_n720216x12328.gctx`
- `resources/drug_signatures/geneinfo_beta.txt`
- `resources/drug_signatures/compoundinfo_beta.txt`

Source:
- CMap 2020 page: <https://clue.io/data/CMap2020>

Expected formats:
- `.gctx` for L1000 matrix
- tab-delimited `.txt` metadata files

Important:
- use these exact filenames at these exact paths
- `lincs_gene_info.tsv` is derived from `geneinfo_beta.txt` during `setup-resources`

Validation:

```bash
ls -lh resources/drug_signatures/level5_beta_trt_cp_n720216x12328.gctx
ls -lh resources/drug_signatures/geneinfo_beta.txt
ls -lh resources/drug_signatures/compoundinfo_beta.txt
head -n 1 resources/drug_signatures/geneinfo_beta.txt
head -n 1 resources/drug_signatures/compoundinfo_beta.txt
```

### 5.5 PredictDB resources (`predixcan_models`, `predixcan_covariances`)

Target directories:
- `resources/predixcan_models/`
- `resources/predixcan_models/covariances/`

Source:
- PredictDB portal: <https://predictdb.org/>

RepoGen filename contract for model type `mashr`:
- model DB: `mashr_<Tissue>.db`
- covariance: `mashr_<Tissue>.txt.gz`

Default brain tissue preset (`brain_13`) requires these tissues:
- `Brain_Amygdala`
- `Brain_Anterior_cingulate_cortex_BA24`
- `Brain_Caudate_basal_ganglia`
- `Brain_Cerebellar_Hemisphere`
- `Brain_Cerebellum`
- `Brain_Cortex`
- `Brain_Frontal_Cortex_BA9`
- `Brain_Hippocampus`
- `Brain_Hypothalamus`
- `Brain_Nucleus_accumbens_basal_ganglia`
- `Brain_Putamen_basal_ganglia`
- `Brain_Spinal_cord_cervical_c-1`
- `Brain_Substantia_nigra`

Validation:

```bash
tissues=(
  Brain_Amygdala
  Brain_Anterior_cingulate_cortex_BA24
  Brain_Caudate_basal_ganglia
  Brain_Cerebellar_Hemisphere
  Brain_Cerebellum
  Brain_Cortex
  Brain_Frontal_Cortex_BA9
  Brain_Hippocampus
  Brain_Hypothalamus
  Brain_Nucleus_accumbens_basal_ganglia
  Brain_Putamen_basal_ganglia
  Brain_Spinal_cord_cervical_c-1
  Brain_Substantia_nigra
)
for t in "${tissues[@]}"; do
  test -f "resources/predixcan_models/mashr_${t}.db" || echo "Missing model: $t"
  test -f "resources/predixcan_models/covariances/mashr_${t}.txt.gz" || echo "Missing covariance: $t"
done
```

### 5.6 `eqtlgen` (required for default MR source)

Target directory:
- `resources/eqtl/eqtlgen/`

Source:
- eQTLGen landing page: <https://www.eqtlgen.org/cis-eqtls.html>

Expected format:
- tab-delimited text (optionally gzipped)
- must contain required columns:
  - `Pvalue`
  - `SNP`
  - `SNPChr`
  - `SNPPos`
  - `AssessedAllele`
  - `OtherAllele`
  - `Zscore`
  - `Gene`
  - `NrSamples`

Recommended:
- keep one main cis-eQTL file in this folder to avoid loading the wrong file by accident

Validation:

```bash
zcat resources/eqtl/eqtlgen/*.gz | head -n 1
```

If uncompressed:

```bash
head -n 1 resources/eqtl/eqtlgen/*.txt
```

### 5.7 `metabrain_cortex` (raw files) and derived `metabrain_cortex_normalized`

Target directory for raw files:
- `resources/eqtl/metabrain/`

Source:
- MetaBrain files page: <https://download.metabrain.nl/files.html>

Expected raw files:
- 22 chromosome files matching pattern `*cortex*chr*.txt.gz`
- keep original filenames (for reliable pattern matching)

Derived output generated by setup:
- `resources/eqtl/metabrain/metabrain_cortex_normalized.tsv.gz`

Validation:

```bash
ls resources/eqtl/metabrain/*cortex*chr*.txt.gz | wc -l
```

Expected:
- `22`

### 5.8 `gtex_v8_eqtl` (manual, future MR use)

Target directory:
- `resources/eqtl/gtex_v8/`

Source:
- GTEx datasets page: <https://gtexportal.org/home/datasets>

Access:
- some files require controlled-access authorization (dbGaP)

Current note:
- this is kept as a manual resource in `resources.yaml`
- use when you explicitly configure GTEx as an MR source

### 5.9 `chembl_sqlite`: the tables the drug loader reads

ChEMBL is installed by the automatic setup in section 4, not by hand, so this
is not an install step. It is here because a trimmed or partial export loads
without complaint and silently costs specific fields, and the log line that
says so is easy to miss.

Besides the pharmacology tables the drug and affinity queries need
(`activities`, `assays`, `target_dictionary`, `target_components`,
`component_sequences`, `drug_mechanism`), the loader describes each drug from
the molecule ChEMBL describes it on. Those reads are independent, and a
missing table costs its own field and nothing else:

| table | what it is used for | if it is absent |
|---|---|---|
| `molecule_dictionary` | the molecule type and the clinical phase, read from the parent so a drug's rows agree | neither is written, and every row keeps the phase its own query gave it |
| `molecule_hierarchy` | which molecule describes a drug, so a salt is described as its parent, and which family a warning belongs to | every molecule is its own parent: salts describe themselves, and a warning on a salt does not reach the parent |
| `compound_structures` | the InChIKey and the SMILES, read from the parent | neither is written, so Branch B matches LINCS compounds by PubChem identifier and name only |
| `drug_warning` | tells a withdrawal from a black-box warning, over the parent's family | both flags stay false for every drug |

Two of these are worth knowing about even when the table is present.
`drug_warning` holds two kinds of row, 1,136 black-box warnings and 540
withdrawals in ChEMBL 35, and only the withdrawals set `is_withdrawn`; a
boxed warning marks a drug that stays on the market and sets
`has_boxed_warning` instead. And the clinical phase is read from the parent's
own record, so a missing phase is written as 0, ChEMBL's 0.5 (early phase 1)
as 0, and its -1 (clinical, phase unknown) is passed through unchanged.

### 5.10 `b3db_classification`: curated blood-brain barrier labels

Installed by the automatic setup in section 4. One file,
`resources/drugs/b3db/B3DB_classification.tsv`, with its licence beside it;
the project also publishes a regression table, which is not fetched because it
is redundant (its rows are exactly the rows of this file that carry a `logBB`).

The download is pinned to a repository commit rather than a branch, because
two versions of these files have been published and a branch name is whatever
it points at on the day. `repogen validate` reports the file, with its
checksum, under Branch A.

This file fills the curated barrier label and some of the barrier `logBB`
values. It is matched to our drugs **by PubChem CID only**, so it is useful
only once the UniChem mapping of section 5.3 has filled `drug_pubchem_cid`:
without that mapping the label columns stay empty even when this file is
present. Matching by structure was measured and rejected, because it reaches
only two molecules the identifier route does not.

Two things to know before using the columns.

Only the dataset's groups A and B are read as curated labels. Group C carries
a label whose source does not state the threshold it used, so it is kept
separately and excluded from every headline summary, and group D is not read
at all.

**The label is not a measurement, and it disagrees with measured values.** Of
the control drugs this project scores against, it places three of the ten it
classifies on the wrong side. Two of those are drugs whose brain entry is
limited by efflux rather than by physicochemistry, which the label has no way
of seeing; the third is the opposite error, a penetrant drug labelled
restricted. A measured unbound brain-to-plasma ratio is the quantity to
prefer wherever a drug has one.

### 5.11 Reading the barrier columns

The drug-target table and Branch A's enrichment table carry the barrier
evidence in groups, one group per quantity, because these quantities are not
interchangeable. An unbound brain-to-plasma ratio and a total ratio differ by
orders of magnitude for a drug that is heavily bound in either compartment,
and the two must never be compared with each other or pooled into one column.

| columns | what they hold |
| --- | --- |
| `barrier_kp_uu*` | unbound brain-to-plasma ratio, the quantity that corresponds to target engagement |
| `barrier_total_ratio*` | total brain-to-plasma ratio |
| `barrier_logbb`, `barrier_logbb_source` | the total quantity on a log scale, from ChEMBL where it has one and the curated file otherwise |
| `barrier_label*` | the curated penetration label and the group whose threshold produced it |
| `barrier_score`, `barrier_score_terms` | the calculated desirability score and how many of its six terms had an input |
| `efflux_ratio*` | P-glycoprotein efflux readout |
| `barrier_call`, `barrier_call_source` | the resolved call and the kind of evidence that produced it |

Each measured group carries its own provenance: `_n` the number of
measurements reduced to the value, `_type` the standard type as recorded,
`_species` the assay organism, `_n_species` how many organisms contributed,
and `_activity_id` the row the value came from. Where `_n` is even the value
is the mean of the two central measurements and `_activity_id` names the
lower-valued of them. Where `_n_species` is greater than one the value pools
organisms, which is worth knowing before quoting it.

**Start from `barrier_call_source`, not from `barrier_call`.** The call is
filled from the first kind of evidence the drug has, in the order unbound
ratio, total ratio, curated label, and the kinds are not equally good. Two
drugs both called penetrant are not equally well established if one was called
from a measured unbound ratio and the other from a curated label.

The calculated score is **deliberately outside that order**. It exists for
every drug with enough properties, so including it would have given almost
every drug a call, and on this project's control drugs it placed four of
thirteen on the wrong side with no matched pair correct on both sides. An
analysis can use it, but only by asking for it.

`efflux_ratio` is there to explain a wrong call rather than to make one. A
drug whose physicochemistry says penetrant but which does not reach the brain
is usually a transporter substrate, and that shows up here while the other
columns give no hint of it.

**What these columns are worth.** Every evidence kind here failed this
project's matched-pair control, but not equally. The unbound ratio got every
control drug it classified right and placed both sides of the antihistamine
pair correctly; the measured-ratio kind's one wrong call came from a total
ratio, the curated label got three of the ten it classifies wrong, and the
score four of thirteen. So the one kind that has never been wrong here is also
the one that exists for the fewest drugs.

**Read the two call columns as three states, not two.** A call of `penetrant`
or `restricted` with a source is a decision. `unknown` with an **empty**
source means nothing admitted was found, which is the case for almost every
drug. `unknown` **with** a source means that kind was consulted and could not
decide: an unbound ratio at or above 0.1 but below 0.3, the band where the
literature gives no cut. The hierarchy deliberately stops there instead of
falling through to a weaker kind, because the kind saying "I cannot tell" is
the kind that has never been wrong here. On the shipped configuration 59 of
those drugs carry a total ratio or a logBB, and 8 a curated label, that a
fall-through would have used to produce a call.

No state here ever means the drug is restricted. On the shipped SCZ
configuration the three states are 3,194 drugs decided, 103 consulted and
undecided, and 628,694 with nothing the hierarchy admits. Most of that last
group is not empty: 594,913 of them have a calculated score, which is
evidence the hierarchy does not accept rather than no evidence at all.

**Coverage, so the columns are not over-read.** Of 631,991 drugs, an unbound
ratio exists for 488 (0.08 per cent), a total ratio for 2,136, a logBB from
either source for 2,478, a curated label for 1,646 and an efflux ratio for 58.
The calculated score exists for 598,770, which is 94.7 per cent, and that
lopsidedness is the reason it is outside the resolution order: admitting it
would hand almost every drug in the table a call from the least accurate kind.

Nothing in RepoGen weights, ranks or filters by any of these columns. They are
reported for a reader to use with the provenance in front of them.

## 6) Regenerate derived resources and re-check status

If a derived file was generated before a code fix, delete it first so it is rebuilt cleanly:

```bash
rm -f resources/drug_signatures/lincs_gene_info.tsv
rm -f resources/eqtl/metabrain/metabrain_cortex_normalized.tsv.gz
```

After placing manual files, run:

```bash
repogen setup-resources --config configs/resources.yaml --target-dir .
```

You should see:
- `lincs_gene_info` as `generated` or `ok`
- `metabrain_cortex_normalized` as `generated` or `ok`
- no missing resources

If any file is still reported missing:
- confirm exact filename and path
- rerun the command

## 7) Recommended config alignment after resource install

Ensure your `configs/reference.yaml` points to installed resources. At minimum:
- `genome_dir`, `bfile_prefix`, `gene_loc_file`
- BioMart dictionary paths
- `predixcan_model_dir` and `predixcan_covariance_dir`

Recommended additions in `reference` section:

```yaml
ncbi_gene_info: "resources/reference/gene_info.gz"
ncbi_gene_history: "resources/reference/gene_history.gz"
```

Also ensure GWAS input is set in `configs/config.yaml`:
- `study.gwas_input: "resources/gwas/<your_file>.gz"`

## 8) HPC-specific workflow

Use this order on HPC:

1. Clone repo on project storage.
2. Create/activate the conda env.
3. Run automatic setup on a login node.
4. Download browser-only/manual files either:
   - directly on login node if possible, or
   - on local machine, then transfer with `scp` or `rsync`.
5. Place files under the same relative `resources/...` paths in the HPC repo.
6. Rerun `setup-resources` to generate derived outputs.

### Memory

The full three-branch workflow on a GWAS the size of PGC3 SCZ wave 3 peaks at
about 48 GiB of resident memory, measured with `--cores 8` and snakemake's own
budget at `--resources mem_mb=46000`. Ask the scheduler for at least 56 GB.
48 GB is not enough: the same workflow has been observed to exceed it.

The figure is the whole job's peak with several rules running at once, not any
one rule's, and which rules contribute how much has not been measured; the
workflow records a benchmark for only two of its rules, and neither is near the
peak. Treat the number as a requirement, not as a description of where the
memory goes.

The snakemake budget and the scheduler's allocation do different jobs and
should be set separately. `mem_mb` caps how much declared rule memory may run
at once, so lowering it serializes the heavier rules instead of letting a
32 GB and a 16 GB rule overlap, which lowers the peak at the cost of wall
time. The scheduler allocation needs headroom above whatever peak that budget
permits.

Transfer examples from your local machine to HPC:

```bash
scp resources/drug_signatures/geneinfo_beta.txt user@hpc:/path/to/RepoGen/resources/drug_signatures/
rsync -avP resources/eqtl/metabrain/ user@hpc:/path/to/RepoGen/resources/eqtl/metabrain/
```

Important:
- run `scp` from the machine that has the source file
- do not run `scp` on HPC while pointing to `C:\...` Windows paths

## 9) Final quick checklist

Run:

```bash
repogen setup-resources --config configs/resources.yaml --target-dir .
repogen validate --config configs/config.yaml --reference configs/reference.yaml
```

When complete:
- `setup-resources` should report resources as `ok` (and no unresolved missing items)
- `validate` should report configuration as valid
