# Changelog

All notable changes to RepoGen are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- Every row of a drug now describes the drug the same way. Only the ChEMBL
  mechanism query read a structure, an InChIKey, a molecule type or a safety
  warning, so affinity-only rows carried none of them, and each row took its
  description from the molecule that row came from rather than from the drug,
  leaving whichever row survived de-duplication to decide what the pair
  reported. A new per-drug annotation reads each drug's description from the
  molecule ChEMBL describes it on, the parent where there is one, and writes
  it on every row of that drug whatever the row's source. On the shipped SCZ
  configuration this takes the drugs with an InChIKey from 2,122 to 598,622
  of 631,991, and the same for structures.

  The annotation runs after de-duplication, like the PubChem identifier and
  mechanism annotations before it, so it cannot change which row survives.
  Adding the fields to the affinity query instead would have changed how many
  fields an affinity-only row fills, and with it the surviving row, the
  pair's interaction type, its clinical phase and its affinity. Drugs ChEMBL
  has no record for are left exactly as they were.

- A black-box warning is no longer reported as a withdrawal. ChEMBL records
  two kinds of drug warning, and the loader read both as `is_withdrawn`,
  although a boxed warning marks a drug that may cause a serious condition
  and stays on the market, and it is the commoner of the two: 1,136 rows
  against 540 in ChEMBL 35. `is_withdrawn` now means a withdrawal, the new
  `has_boxed_warning` column means a boxed warning, and both are read over
  the parent's family, so a warning recorded against a salt reaches the
  parent. On the shipped SCZ configuration 200 drugs lose a withdrawal flag
  they should never have had, and 574 are reported as carrying a boxed
  warning for the first time.

- A drug's clinical phase is read from its parent's own ChEMBL record
  instead of from whichever row survived de-duplication, so a drug's rows no
  longer disagree about it. The existing cast of that value is unchanged: a
  missing phase is 0, ChEMBL's 0.5 is 0, and its -1, clinical with the phase
  unknown, passes through.

- The curated mechanism pairs written beside the drug table carried no
  structure at all, so a pair whose only evidence is a curated mechanism had
  no InChIKey reported for it. They are now described the same way as the
  table's own rows.

- A PDSP target name is now read through one lookup that folds case,
  whitespace and hyphens, and the file's own gene column is read where the
  curated dictionary is silent. The dictionary was consulted by exact string,
  so names it already held were missed on a capital letter or a space:
  `alpha1A` against `Alpha1A`, `Beta 1` and `beta1` against `Beta1`, `5-HT5a`
  against `5-HT5A`. Folding recovers those without any new curation, since no
  two of the dictionary's keys fold together onto different genes and the
  folded mapping agrees with the file's own gene column on every row carrying
  both.

  The gene column itself agrees with ChEMBL's record of the same paper and
  value on 99.1 per cent of the rows that can be checked, once two entries are
  corrected: it put the cholecystokinin A receptor on `CCKBR`, where ChEMBL
  puts `CCKAR`, and `CGRP1` on `RAMP1`, where the receptor is built from
  `CALCRL` and `RAMP1` and so names no single gene. Those corrections, three
  further names that resolve a family to one of its members, twenty-one
  retired or miscased symbols, and sixteen spellings and splice forms of
  receptors already mapped are all listed in the code rather than guessed at.

  Six names that stood for a receptor assembly no longer map at all: `GABAA`,
  `BZP`, `BZP Rat Brain`, `NMDA`, `AMPA` and `Kainate`. A measurement on an
  assembly is not a measurement on one of its subunits, and ChEMBL's own
  curated benzodiazepine site names seven subunits rather than `GABRA1`
  alone. Rows whose species the file itself marks as doubtful are excluded,
  and a symbol the gene converter cannot resolve is dropped, so no PDSP row
  reaches the table without an Ensembl identifier.

  Together these take PDSP from 11,516 mapped rows on 37 genes and 9,449
  drug-gene pairs to 30,480 rows on 250 genes and 23,189 pairs. PDSP target
  signatures therefore become far more distinct, so fewer PDSP-only drugs
  collapse into a shared signature, more drug gene sets are tested, and
  **every Branch A q-value moves** because the false-discovery correction runs
  over a larger pool. Branch B's matchable universe grows and Branch C can
  gain binders on genes it previously had none for.

- A PDSP row that is not a binding assay no longer reports a `Ki`. The loader
  wrote `Ki` on every row as a constant because the file has no type column.
  It has no column of that name, but its radioligand column says when a row
  is a functional read-out: it reads `Functional`, or names a read-out such
  as a GTP-gamma-S or cyclic AMP assay, or on a monoamine transporter names
  the amine being transported. Of 203 such rows checked against ChEMBL's
  record of the same paper and value, 181 are an IC50. The row keeps its pair
  and its value and takes the type `functional`, which the per-pair affinity
  rule ranks below every binding type, so a pair holding a binding
  measurement still reports that one.

- A PDSP value is now held to the bounds ChEMBL enforces, 0.01 to 100,000 nM.
  A ChEMBL activity reaches the table only if it carries no validity comment,
  while a PDSP value faced no check at all, so values that cannot be real
  entered as measurements: the worst was 2 x 10^-70 nM, a pChEMBL of 78.7.
  Twenty-two such rows are dropped, which costs fifteen drug-gene pairs that
  rested on them alone.

- Which ChEMBL molecule a PDSP drug name means no longer depends on the order
  the data arrived in. A molecule's InChIKey is taken over all of its rows
  rather than from whichever row survived a de-duplication, which had lost
  the key on 2,032 rows; the key is read through the identifier chosen for
  that name, so a row can no longer carry one molecule's identifier with
  another's key; and a name that more than one compound carries now goes to
  the compound whose ChEMBL record holds the strictly highest clinical phase,
  or keeps a placeholder identifier where none does, with the refusals
  counted. Four of the affected names are approved drugs whose whole
  screening profile Branch A would otherwise have discarded, because it drops
  a ChEMBL-sourced molecule below phase 1 together with every row it carries.

- The affinity a drug-gene pair reports is now chosen from every measurement
  of that pair, in a step of its own, instead of being whatever the row that
  survived de-duplication happened to carry. De-duplication ranks rows by
  how many fields they fill and settled ties by the order the rows arrived
  in, so the kept value was neither the strongest measurement nor any stated
  statistic, and it could differ between two runs of the same data on
  different machines: a local run and a cluster run of one release differed
  in the affinity of 1,056 pairs, and shuffling the input moved a value on
  7,656.

  The rule is now written down and tested. Equilibrium constants (Kd, Ki)
  are used where a pair has any, otherwise IC50, otherwise EC50, since an
  IC50 depends on assay conditions and is not interchangeable with a Ki, and
  types are never averaged together. Within the type used, the value kept is
  the lower median of the pair's exact measurements: one measurement that
  exists, rather than the maximum, which is biased upward the more
  measurements a pair has. Censored values never enter the statistic. Every
  remaining tie is settled by source and then by record identifier, so no
  result depends on row order. A pair's clinical phase is now the highest
  its rows carry rather than the surviving row's, and the table's rows come
  out in a fixed order.

  Affinity values change wherever a pair has more than one measurement,
  usually downward, so Branch A's reported `mean_pchembl` and drug ordering
  change, a small number of drugs cross Branch A's clinical-phase floor and
  so enter or leave its tested set, and Branch C can gain or lose binders
  near a potency floor. Numbers are in the release notes for the version
  this ships in.

- The PDSP loader now reads the qualifier the file records beside each Ki,
  instead of taking every number as an exact measurement. PDSP is a
  screening panel, so about half of the rows reaching the drug table said
  "Ki > 10000", meaning no binding was found up to 10 uM. Each of those was
  stored as a measured Ki of 10000 nM, pChEMBL 5.0, at "high" confidence,
  and became a drug-gene pair: a result reporting the absence of an
  interaction was recorded as a weak interaction. Such a row now makes no
  pair. A lower bound, "Ki < x", keeps its pair, because the drug does bind
  at least that strongly, but carries no exact value. An export without a
  qualifier column behaves as before.

  Branch A's drug gene sets change, so its drug-gene and ATC results change;
  PDSP target signatures change, so the collapse of PDSP duplicates and
  therefore the tested-drug count and every q-value change. Branch C reports
  fewer binders where one rested on a bound. Numbers are in the release
  notes for the version this ships in.

### Added

- A curated blood-brain barrier dataset is installed as a resource,
  `resources/drugs/b3db/B3DB_classification.tsv`, with its licence beside it
  and its checksum pinned. The download is pinned to a repository commit
  rather than a branch, because two versions of the file have been published
  and a branch name resolves to whichever is current; the project's companion
  regression table is not fetched, its rows being exactly the rows of this
  file that already carry a numeric value. `repogen validate` reports the
  file under Branch A, so a run without it is not silent, and the pipeline
  still runs without it in the same way it runs without the UniChem mapping.
  `docs/data_requirements.md` section 5.10 records what the file is matched on
  and how far its labels can be trusted.

- Twenty-six columns in the drug table, and in Branch A's enrichment table,
  record what is known about each drug's brain delivery. There is one group
  of columns per quantity, never one barrier value: an unbound
  brain-to-plasma ratio, a total ratio, the same total quantity on a log
  scale, the curated label, the calculated desirability score and a
  P-glycoprotein efflux readout. Each measured group carries the number of
  measurements behind its value, the standard type as recorded, the assay
  organism, how many organisms were pooled and the activity the value came
  from. Only exact measurements are admitted, as for the affinity fields; a
  bound is not a measurement.

  `barrier_call` carries a single resolved call and `barrier_call_source`
  names the kind of evidence it came from, because the kinds are not equally
  reliable and a call without its source cannot be weighed. The two are three
  states rather than two: a call with a source is a decision, `unknown` with
  an empty source means nothing admitted was found, and `unknown` with a
  source means that kind was consulted and could not decide, which is what an
  unbound ratio inside its indeterminate band does. The resolution stops at
  that kind instead of falling through to a weaker one. No state ever means
  the drug is restricted. The
  calculated score is excluded from that resolution: it exists for nearly
  every drug, so including it would have given nearly every drug a call, and
  on this project's control drugs it placed four of thirteen on the wrong side
  with no matched pair correct on both sides. The efflux readout is there to
  explain a drug whose other evidence says penetrant but which does not reach
  the brain.

  Nothing in RepoGen weights, ranks or filters by any of these columns, and
  no existing column changes. `docs/data_requirements.md` section 5.11 is the
  guidance for reading them, including which kinds placed the control drugs
  wrongly and how often.

- Nine columns in the drug table say where each affinity came from and why
  one is absent: `affinity_source`, `affinity_record_id`,
  `affinity_assay_id`, `affinity_assay_type` and `affinity_relation` name
  the measurement; `affinity_n` and `affinity_spread` give the number of
  exact measurements of that measurement's own type and their range in log
  units;
  `affinity_route` records how a measurement reaches the gene; and
  `affinity_missing_reason` gives one of `source_without_affinity`,
  `censored_only`, `mechanism_without_measurement` or `no_measurement`.
  Nothing in the pipeline reads them; they are there so that a value can be
  traced to its record and so that a missing value can be told apart from a
  value of zero evidence. Four columns written since 2.1.0
  (`dgidb_sources`, `target_route`, `mechanism_action`,
  `mechanism_direction`) are also now listed in the schema's optional
  columns, where they were missing.

- `repogen validate` now reports whether a drug resource is the pinned
  version, not only whether the file is there. The PDSP file, the DGIdb
  download and the UniChem mapping carry a sha256 in
  `configs/resources.yaml`, and a file that is present but does not match it
  is reported as a failure, because a run using a different download of the
  same file produces results that are not comparable with earlier ones.
  ChEMBL stays pinned by its release number instead: releases are immutable
  and the database is 26 GB, so hashing it on every check would cost minutes
  for no added certainty.
- `repogen validate` also checks for the UniChem mapping itself, which was
  not checked before. It fills `drug_pubchem_cid`, and Branch B matches LINCS
  compounds on those identifiers; without the file the loader logs a warning
  and leaves the column empty, which changes Branch B's tested set silently.

### Changed

- `docs/data_requirements.md` no longer points at the PDSP database page,
  which stopped resolving. The copy in use is identified by its pinned
  checksum instead.

- `docs/data_requirements.md` now states the workflow's memory requirement,
  which nothing recorded before. The full three-branch run on a GWAS the size
  of PGC3 SCZ wave 3 peaks at about 48 GiB and needs an allocation of at least
  56 GB. The peak measured roughly 6 GiB higher after the per-drug description
  added in this release than before it, on two runs given the same snakemake
  memory budget, which is enough that a 48 GB allocation that used to be
  sufficient no longer is. The figure is the whole job's peak with several
  rules running at once; which rules account for it is not measured. The note
  also separates snakemake's `mem_mb` budget, which decides how many heavy
  rules run at once, from the scheduler allocation that has to cover the
  resulting peak.

## [2.1.0] - 2026-11-20

Branch C's drug layer judges each drug match by its evidence and by the
route through which the drug reaches the gene, and the drug table gains the
columns it reads. Branch C's drug matches and verdicts change, and so do
the exports, plots and report built on them; its gene-level results and
Branches A and B do not. Result tables gain columns and lose none, hence a
minor version.

### Added

- The drug table, `drug_targets.parquet`, gains four columns for Branch C's
  drug layer; no existing value changes, and Branches A and B do not read
  them. `dgidb_sources` lists each pair's DGIdb claims as
  `source:interaction type`. `target_route` says how a curated ChEMBL
  mechanism reaches the gene: a single protein, a nucleic-acid target with
  one gene, a subunit of a complex's curated binding site, a member of a
  complex or family, a complex member outside the binding site, or none.
  `mechanism_action` and `mechanism_direction` give the curated action
  types and their direction in ChEMBL's own classification, taken from the
  parent compound, so a direction curated on a salt is no longer lost.
- `drug_targets_routes.parquet`, written beside the table, holds the
  curated mechanism pairs the table lacks (members of complexes and
  families, nucleic-acid targets) for Branch C.
- Branch C writes `mr_drug_compounds` (each drug across its genes:
  beneficial, adverse, mixed or undirected) and `mr_drug_calibration.json`
  (whether eligible genes are drug targets more often than tested genes
  with as many instruments, and how the main list's directed calls divide).

### Changed

- Branch C's drug layer judges each match by its evidence. A drug's
  direction comes from its curated ChEMBL mechanism in ChEMBL's own
  classification, so partial agonists count as raising and releasing agents
  as lowering their target's activity, and RNAi, antisense and gene
  therapies are matched to their genes. Calls through members of complexes
  and families form a second list, with members outside a curated binding
  site marked `off_site`. DGIdb claims count as target evidence only from
  sources that assert drug-target interactions, with the drug's phase from
  ChEMBL; an `antibody` claim has no direction. Binders are reported only
  above a potency floor set by target family (`drug_match.binder_floor`),
  and can be given a direction from activity data
  (`drug_match.binder_direction_classes`: off by default, all three classes
  in the example config, where reading ChEMBL's activities adds about 50
  minutes to the step). The step reads the ChEMBL database and the routes
  file. Results change.
- Cross-branch convergence, the export and the MR drug summary plot leave
  out Branch C's second list and `off_site` rows.

## [2.0.0] - 2026-09-28

Branch C, the Mendelian randomisation branch, is revised throughout:
instrument choice, the estimate, significance, colocalisation, the Steiger
test and the drug layer. Its results change and its result tables drop
columns, hence the major version. Branches A and B are unchanged.

### Changed

- Branch C runs faster with identical results. The GWAS is indexed by rsID
  and by position once per run instead of being copied for every gene, and
  PLINK clumping reads a per-chromosome copy of the reference panel, written
  beside it on first use with allele order kept.
- Branch C chooses instruments among SNPs the GWAS can use. Candidates are
  matched to the GWAS before LD clumping, so a strong eQTL SNP missing from
  the GWAS no longer clumps away its usable neighbours; the lead instrument
  and the clumping order follow the eQTL |z| rather than eQTLGen's floored P
  values, and where clumping is needed only SNPs in the LD reference panel
  are kept. Palindromic SNPs are kept when allele frequencies in the eQTL data
  and the GWAS confirm their strand, and a position join is attempted only
  between data on the same genome build. Results change.
- Branch C's estimate for each gene is the Wald ratio of its lead
  instrument, the test SMR makes, and it alone decides significance. Genes
  with several instruments no longer switch to an additive random-effects
  IVW when their instruments disagree; IVW with fixed and with
  multiplicative random effects, Cochran's Q, MR-Egger and the weighted
  median are reported beside it. MR-Egger floors its residual standard
  error at 1 and the weighted median interpolates with second-order
  weights, both as TwoSampleMR does. The forest plot labels each estimate
  with its lead SNP. Results change.
- Branch C calls a gene significant at 0.05 over the genes of its eQTL
  source that produced a P value, the correction PGC3's SMR used, instead of
  over every gene in the eQTL file, and colocalises every gene that passes.
  Results change.
- Branch C's colocalisation now equals R's coloc.abf: the outcome's prior SD
  is 0.2 for a case-control trait, H0 and H3 are combined as coloc combines
  them, and coloc's prior cap applies to regions of 10,000 SNPs or more.
- Branch C's Steiger test uses the lead instrument, and for a case-control
  outcome the liability scale at `study.population_prevalence` (TwoSampleMR's
  `get_r_from_lor`) with cases plus controls as its sample size;
  `steiger_binary_calibration` reads `liability`. Without a prevalence the
  test is not run for a case-control outcome. The example config sets 0.0072,
  schizophrenia's lifetime morbid risk.
- A gene whose eQTL sources disagree in sign is decided by the source named
  in `mr.disease_relevant_source` (brain cortex in the example config); with
  none named it stays excluded from drug matching, as before.
- Branch C's drug matches carry a `match_status`, and only a drug that acts
  against the genetic risk, on interaction evidence the drug loader rates
  medium or high, for a gene outside the MHC whose Steiger direction holds
  at some prevalence, is a `candidate`. Gene verdicts become `candidate`,
  `predicted_adverse_only`, `binder_only`, `low_evidence_only`,
  `mhc_region` or `steiger_invalid` in place of `actionable`, which counted
  any drug with a direction, including drugs predicted to raise risk. The
  interaction types `expression_down` and `expression_up` now carry a
  direction and any other type counts as unknown rather than discordant.
  Results change.
- CI builds and tests the container image on every pull request and push
  to `main`; images are still published only for release tags.

### Added

- `prepare_data/gwas_mr.parquet`, the GWAS preparation Branch C reads: the
  same QC as `gwas_standardized.parquet` without reference-panel
  harmonisation, which removes every palindromic SNP.
- The setup-resources entry `eqtlgen_allele_frequency` and the config key
  `mr.eqtl_sources[].allele_frequency_path`: eQTLGen's own allele
  frequencies, used for its z-to-beta conversion and the palindromic check.
- Per-gene result columns describing the instrument set: the lead
  instrument, whether it is palindromic or outside the LD panel, candidate
  and usable SNP counts, palindromic SNPs kept and dropped, and the distance
  from the gene to the nearest instrument.
- Branch C result columns `ivw_fe_se`, `ivw_mre_se` and `ivw_mre_pval`.
- Config keys `mr.steiger_prevalence_sensitivity` and
  `mr.disease_relevant_source`, and Branch C result columns
  `steiger_invalid_all_k`, `steiger_k_sensitive` and `tissue_discordant`.
- `locus_colocalised_genes` on Branch C results, drug matches and verdicts:
  the other colocalised genes whose lead SNP is the same or in LD with the
  gene's own. Drug matches gain `match_status`, verdicts `n_candidates`.

### Removed

- Branch C result columns `ivw_re_beta` and `ivw_re_pval`, which held the
  additive random-effects IVW.
- Branch C result columns `bonferroni_threshold_tested` and
  `mr_significant_bonferroni_tested`, which the primary threshold now equals.

### Fixed

- GWAS preparation stopped with an error on a case-control GWAS whose
  per-variant sample size varies, as PGC3 schizophrenia wave 3's does: it
  logged the median without calling it. The 1.0.1 image is affected.
- Branch C read whichever `*.txt*` or `*.tsv*` file the eQTLGen directory
  listed first. It now ignores README and checksum files and stops with an
  error if more than one table remains.
- Branch C's strict drug join could attach another gene's drugs through a
  shared Entrez or UniProt ID (RPS17L took RPS17's); a join by either now
  keeps only rows without an Ensembl ID or with the gene's own.
- A Branch C run with no drug matches left an earlier run's
  `mr_drug_matches.csv` in place beside an empty parquet; the CSV is now
  always rewritten.

## [1.0.1] - 2026-08-04

### Fixed

- The documented container pull command used the wrong tag. The git tag is
  `v1.0.0`, but the published image tags drop the leading `v`, so
  `docker://ghcr.io/ivanandru/repogen:v1.0.0` does not resolve. Use `1.0.0`.
- Tests that read repository files resolved them against the working
  directory, so the suite only passed when run from a checkout root. They now
  resolve against the test file's location and pass from anywhere, including
  from a writable directory alongside a read-only container image.

### Added

- Installation notes for running the image on a cluster: bind the filesystem
  a symlinked scratch path points at, not just the symlink, and run from a
  writable directory because Apptainer mounts images read-only.

## [1.0.0] - 2026-06-21

First public release. RepoGen identifies drug repurposing candidates from GWAS
summary statistics along three independent lines of evidence.

### Added

**Branch A, gene and drug-target enrichment**
- MAGMA gene-level and gene-set analysis, with proximity or H-MAGMA
  chromatin-interaction annotation
- Drug-target enrichment against ChEMBL, optionally augmented with PDSP Ki and
  DGIdb
- ATC drug-class enrichment with a Wilcoxon concordance check and an optional
  drug-label permutation null
- Two-tier gene-count thresholds, so class-level tests can draw on a more
  inclusive drug pool than individual-drug headlines

**Branch B, expression signature reversal**
- S-PrediXcan imputed expression association across 13 brain tissues
- LINCS L1000 drug signature extraction with cell-line-aware consensus
  weighting
- Negative-correlation scoring with per-tissue FDR and a genomic-control
  calibration sidecar

**Branch C, Mendelian randomisation**
- cis-eQTL MR against eQTLGen and MetaBrain
- Colocalisation with configurable priors, plus Steiger directionality
  filtering
- Weak-instrument filtering on the F statistic

**Cross-branch**
- Convergence analysis reporting drugs supported by more than one branch
- Publication-ready figures as PNG and PDF
- Self-contained HTML report, plus CSV, JSON, and Excel exports
- JSON metadata sidecars on every analysis, recording parameters, input
  checksums, and external tool versions

**Deployment**
- Snakemake workflow covering all branches, with per-rule CPU, memory, and
  runtime budgets
- SLURM submission through Snakemake profiles; `profiles/create` targets
  King's College London CREATE and is documented for adaptation to other sites
- `repogen setup-resources` downloads and verifies external data, with
  `--branch` to fetch only what a given branch needs
- `repogen validate` checks configuration and confirms required resources are
  present before a run starts
- Pinned conda and pip lock files for reproducible environments
- Container image built and published by CI on tagged releases

### Validated

All three branches were run end to end on a SLURM cluster (KCL CREATE) against
PGC3 schizophrenia wave 3, 7.66M variants.

Per-rule CPU, memory and runtime budgets were set from those runs and are
documented in `workflows/rules/common.smk`.

### Notes

- MAGMA is not redistributed. Its licence permits free academic use but
  forbids redistribution, so `setup-resources` fetches it from the authors'
  site. It is absent from both the conda environment and the container image.
- 13 of the 32 catalogued resources require manual acquisition because they sit
  behind registration or data-use agreements. `setup-resources` reports exactly
  which, and where to get them.
- macOS is not supported; several external tools ship as Linux binaries only.

[2.1.0]: https://github.com/IvanAndru/RepoGen/releases/tag/v2.1.0
[2.0.0]: https://github.com/IvanAndru/RepoGen/releases/tag/v2.0.0
[1.0.1]: https://github.com/IvanAndru/RepoGen/releases/tag/v1.0.1
[1.0.0]: https://github.com/IvanAndru/RepoGen/releases/tag/v1.0.0
