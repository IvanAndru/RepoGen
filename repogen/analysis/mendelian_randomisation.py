"""Cis-eQTL Mendelian Randomisation (Branch C).

Implements native cis-MR using eQTL instruments, including:
- Wald ratio (k=1), IVW fixed/random-effects (k≥2)
- MR-Egger and weighted-median sensitivity analyses (k≥3)
- Steiger directionality test
- Colocalisation via native coloc.abf reimplementation
- Directional drug matching with confidence tiering
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import scipy.special
import scipy.stats
from statsmodels.stats.multitest import multipletests

from repogen import native
from repogen.config.schema import (
    EQTLSourceConfig,
    MRConfig,
    MRDrugMatchConfig,
    ReferenceConfig,
)
from repogen.data.chembl_drug_info import (
    BINDER_DIRECTION_CLASSES,
    DGIDB_BINDING_SOURCES,
    DGIDB_TARGET_SOURCES,
    FAMILY_FLOORS,
    ChemblDrugInfo,
    dgidb_direction,
    load_chembl_drug_info,
    parse_dgidb_claims,
)
from repogen.data.drug_mechanisms import MAIN_LIST_ROUTES, MEMBER_ROUTES
from repogen.data.mhc_annotation import add_mhc_flag, load_mhc_gene_annotation
from repogen.data.schemas import GWASMetadata
from repogen.utils.constants import mhc_interval
from repogen.utils.logging import setup_logging
from repogen.utils.provenance import plink_provenance

logger = setup_logging(__name__)

# ---------------------------------------------------------------------------
# Direction lookup constants
# ---------------------------------------------------------------------------

DOWNREGULATING_TYPES = frozenset(
    {"inhibitor", "antagonist", "blocker", "negative_modulator", "expression_down"}
)
UPREGULATING_TYPES = frozenset({"agonist", "activator", "positive_modulator", "expression_up"})
AMBIGUOUS_TYPES = frozenset({"partial_agonist", "modulator", "other", "expression_perturbation"})
# Direction-inferable = the MR sign can be interpreted against the interaction sign.
# This is distinct from "has a curated mechanism_of_action text". Any other
# interaction type, known or not, leaves the direction unknown.
INFERABLE_TYPES = DOWNREGULATING_TYPES | UPREGULATING_TYPES

# Interaction evidence a drug candidate needs: the drug loader rates a ChEMBL
# row medium or high (a curated mechanism, a measured affinity, or both) and
# a DGIdb row medium only when the claim cites a publication.
CANDIDATE_EVIDENCE = frozenset({"medium", "high"})

COMPLEMENT = {"A": "T", "T": "A", "C": "G", "G": "C"}


# ---------------------------------------------------------------------------
# MAF resolution helpers (Branch-C only, in-memory)
# ---------------------------------------------------------------------------


def _normalize_to_maf(af: pd.Series) -> pd.Series:
    """Coerce allele frequencies to minor-allele scale (0, 0.5]."""
    af = pd.to_numeric(af, errors="coerce")
    af = af.where((af > 0) & (af < 1))
    return af.where(af <= 0.5, 1.0 - af)


def _resolve_maf(
    gwas_df: pd.DataFrame,
    ref_freq_path: Path | None = None,
) -> tuple[pd.Series, dict[str, int]]:
    """Derive per-SNP MAF from available GWAS columns.

    Precedence (strict; later steps only fill still-missing rows):

    1. Existing ``MAF`` column (normalized to minor-allele scale).
    2. ``FCON`` - control allele frequency (best population proxy
       for case-control studies).
    3. Weighted case/control AF from ``FCAS``, ``FCON``, ``N_CAS``,
       ``N_CON``.
    4. Reference ``.frq`` lookup by SNP (for still-unresolved rows).
    5. Remaining NaN left unresolved (formulas apply 0.3 per-entry).

    Returns ``(maf_series, counters)`` aligned to *gwas_df* index.
    """
    maf = pd.Series(np.nan, index=gwas_df.index, dtype=float)
    counters: dict[str, int] = {}

    if "MAF" in gwas_df.columns:
        existing = _normalize_to_maf(gwas_df["MAF"])
        filled = existing.notna() & maf.isna()
        maf = maf.where(~filled, existing)
        counters["input_maf"] = int(filled.sum())

    if "FCON" in gwas_df.columns:
        fcon = _normalize_to_maf(gwas_df["FCON"])
        filled = fcon.notna() & maf.isna()
        maf = maf.where(~filled, fcon)
        counters["fcon"] = int(filled.sum())

    has_weighted = all(
        c in gwas_df.columns for c in ("FCAS", "FCON", "N_CAS", "N_CON")
    )
    if has_weighted:
        n_cas = pd.to_numeric(gwas_df["N_CAS"], errors="coerce")
        n_con = pd.to_numeric(gwas_df["N_CON"], errors="coerce")
        fcas = pd.to_numeric(gwas_df["FCAS"], errors="coerce")
        fcon_raw = pd.to_numeric(gwas_df["FCON"], errors="coerce")
        total_n = n_cas + n_con
        weighted = (fcas * n_cas + fcon_raw * n_con) / total_n
        weighted_maf = _normalize_to_maf(weighted)
        filled = weighted_maf.notna() & maf.isna()
        maf = maf.where(~filled, weighted_maf)
        counters["weighted_af"] = int(filled.sum())

    if ref_freq_path is not None and ref_freq_path.exists() and "SNP" in gwas_df.columns:
        unresolved_mask = maf.isna()
        n_unresolved = int(unresolved_mask.sum())
        if n_unresolved > 0:
            try:
                freq_df = pd.read_csv(
                    ref_freq_path, sep=r"\s+", dtype={"SNP": str},
                    usecols=["SNP", "MAF"],
                )
                freq_df = freq_df.drop_duplicates(subset="SNP")
                unresolved_snps = gwas_df.loc[unresolved_mask, "SNP"]
                lookup = unresolved_snps.to_frame().merge(
                    freq_df, on="SNP", how="left",
                )
                ref_maf = _normalize_to_maf(lookup.set_index(unresolved_snps.index)["MAF"])
                filled = ref_maf.notna()
                maf.loc[unresolved_mask] = maf.loc[unresolved_mask].where(
                    ~filled, ref_maf,
                )
                counters["ref_frq"] = int(filled.sum())
            except Exception as exc:
                logger.warning("Reference .frq MAF lookup failed: %s", exc)
                counters["ref_frq"] = 0

    counters["unresolved"] = int(maf.isna().sum())
    return maf, counters


# ---------------------------------------------------------------------------
# Reference frequency file
# ---------------------------------------------------------------------------


def _detect_plink_binary() -> Path:
    """Find PLINK 1.9 binary on PATH."""
    plink = shutil.which("plink")
    if plink is None:
        plink = shutil.which("plink1.9")
    if plink is None:
        raise FileNotFoundError(
            "PLINK 1.9 not found on PATH. Install via conda: conda install -c bioconda plink=1.9"
        )
    return Path(plink)


def ensure_ref_freq(bfile_full_path: Path, plink_binary: Path) -> Path:
    """Ensure reference .frq file exists; generate via PLINK if missing.

    CRITICAL: Do NOT use bfile_full_path.with_suffix(".frq") - Python's
    with_suffix() replaces the last dot-suffix, which silently corrupts
    dotted prefixes (e.g. ``data_maf0.01`` -> ``data_maf0.frq``).
    """
    frq_path = Path(str(bfile_full_path) + ".frq")
    if not frq_path.exists():
        logger.info("Generating reference frequency file: %s", frq_path)
        result = subprocess.run(
            [str(plink_binary), "--bfile", str(bfile_full_path),
             "--freq", "--out", str(bfile_full_path)],
            check=True, capture_output=True, text=True,
        )
        logger.debug("PLINK --freq stdout: %s", result.stdout)
        if not frq_path.exists():
            raise FileNotFoundError(
                f"PLINK --freq did not produce expected output: {frq_path}"
            )
    return frq_path


_SPLIT_CHROMOSOMES = tuple(range(1, 23))


def _chromosome_bfile(
    bfile_full_path: Path, chrom: object, chromosomes: tuple[int, ...] = _SPLIT_CHROMOSOMES,
) -> Path | None:
    """Per-chromosome copy of the reference panel, if ``ensure_ref_split`` made one."""
    if not isinstance(chrom, (int, np.integer)) or int(chrom) not in chromosomes:
        return None
    prefix = Path(f"{bfile_full_path}.chr{int(chrom)}")
    if all(Path(f"{prefix}{ext}").exists() for ext in (".bed", ".bim", ".fam")):
        return prefix
    return None


def ensure_ref_split(
    bfile_full_path: Path, plink_binary: Path, chromosomes: tuple[int, ...] = _SPLIT_CHROMOSOMES,
) -> None:
    """Write one PLINK fileset per autosome beside the reference panel, once.

    PLINK parses the whole ``.bim`` on every call, and clumping calls it once
    per gene; with a per-chromosome fileset each call reads one chromosome.
    Variant order and allele coding are kept (``--keep-allele-order``), so
    clumping results are unchanged. Each fileset is written under a
    temporary name and renamed into place, so a partial write is never used.
    """
    for chrom in chromosomes:
        if _chromosome_bfile(bfile_full_path, chrom, chromosomes) is not None:
            continue
        final = Path(f"{bfile_full_path}.chr{chrom}")
        tmp = Path(f"{final}.tmp{os.getpid()}")
        logger.info("Writing per-chromosome reference panel: %s", final)
        subprocess.run(
            [str(plink_binary), "--bfile", str(bfile_full_path), "--chr", str(chrom),
             "--keep-allele-order", "--make-bed", "--out", str(tmp)],
            check=True, capture_output=True, text=True,
        )
        for ext in (".bed", ".bim", ".fam"):
            os.replace(f"{tmp}{ext}", f"{final}{ext}")
        for ext in (".log", ".nosex"):
            Path(f"{tmp}{ext}").unlink(missing_ok=True)


def _bim_snp_ids(bim_path: Path) -> pd.Series:
    return pd.read_csv(bim_path, sep="\t", header=None, usecols=[1], dtype=str).iloc[:, 0]


def _ids_in(snps: pd.Series, ids: pd.Series) -> np.ndarray:
    """Whether each of ``snps`` is among ``ids``, by a hash join.

    ``Series.isin`` turns each Arrow-backed value it searches for into a
    Python object first, over a minute for a panel's 22.7 million IDs.
    """
    left = pd.DataFrame({"SNP": snps.reset_index(drop=True)})
    left["row"] = np.arange(len(left))
    right = ids.dropna().drop_duplicates().to_frame("SNP")
    found = left.dropna(subset=["SNP"]).merge(right, on="SNP", how="inner")["row"]
    in_ids = np.zeros(len(left), dtype=bool)
    in_ids[found.to_numpy()] = True
    return in_ids


def _in_ld_panel(gwas_df: pd.DataFrame, bfile_full_path: Path) -> np.ndarray:
    """Whether each GWAS SNP is in the LD panel clumping reads, by SNP ID.

    Read one chromosome at a time from the split panel when every autosome
    has one, matching each GWAS row against its own chromosome as clumping
    does; otherwise from the full ``.bim``.
    """
    snps = gwas_df["SNP"]
    if all(_chromosome_bfile(bfile_full_path, c) is not None for c in _SPLIT_CHROMOSOMES):
        chroms = pd.to_numeric(gwas_df["CHR"], errors="coerce").to_numpy(dtype=float)
        in_panel = np.zeros(len(gwas_df), dtype=bool)
        for chrom in _SPLIT_CHROMOSOMES:
            rows = np.flatnonzero(chroms == chrom)
            ids = _bim_snp_ids(Path(f"{_chromosome_bfile(bfile_full_path, chrom)}.bim"))
            in_panel[rows] = _ids_in(snps.iloc[rows], ids)
        return in_panel
    return _ids_in(snps, _bim_snp_ids(Path(f"{bfile_full_path}.bim")))


# ---------------------------------------------------------------------------
# eQTL loading
# ---------------------------------------------------------------------------


def _find_eqtlgen_file(eqtl_dir: Path) -> Path:
    """Return the one eQTLGen table in ``eqtl_dir``.

    Directory listings come back in no fixed order, so taking the first
    ``*.txt*`` or ``*.tsv*`` match could read a README or a second release
    instead of the table. README and checksum files are ignored; anything
    other than exactly one remaining candidate is an error.
    """
    candidates = sorted(
        p for p in set(eqtl_dir.glob("*.txt*")) | set(eqtl_dir.glob("*.tsv*"))
        if not p.name.lower().startswith("readme")
        and not p.name.lower().endswith((".md5", ".sha256"))
    )
    if not candidates:
        raise FileNotFoundError(f"No eQTLGen files found in {eqtl_dir}")
    if len(candidates) > 1:
        raise ValueError(
            f"Expected one eQTLGen table in {eqtl_dir}, found {len(candidates)}: "
            + ", ".join(p.name for p in candidates)
        )
    return candidates[0]


def load_eqtl_source(
    source_config: EQTLSourceConfig,
    ref_freq_path: Path | None = None,
) -> pd.DataFrame:
    """Load and standardise eQTL summary statistics from a given source.

    Returns DataFrame with columns: SNP, gene, chr, pos, a1, a2, beta, se,
    pval, n
    """
    source = source_config.source.lower()
    eqtl_dir = source_config.path

    if source == "eqtlgen":
        return _load_eqtlgen(eqtl_dir, ref_freq_path)
    elif source.startswith("metabrain"):
        return _load_metabrain(eqtl_dir)
    else:
        raise ValueError(f"Unknown eQTL source: {source_config.source}")


def _load_eqtlgen(eqtl_dir: Path, ref_freq_path: Path | None) -> pd.DataFrame:
    """Load eQTLGen cis-eQTL data with Z-to-beta conversion via MAF lookup."""
    eqtl_path = _find_eqtlgen_file(eqtl_dir)
    logger.info("Loading eQTLGen from %s", eqtl_path)

    df = pd.read_csv(eqtl_path, sep="\t", dtype={"SNP": str, "Gene": str})

    col_map = {
        "Pvalue": "pval", "SNP": "SNP", "SNPChr": "chr", "SNPPos": "pos",
        "AssessedAllele": "a1", "OtherAllele": "a2", "Zscore": "zscore",
        "Gene": "gene", "NrSamples": "n",
        "GeneChr": "gene_chr", "GenePos": "gene_pos",
    }
    available = {k: v for k, v in col_map.items() if k in df.columns}
    df = df.rename(columns=available)

    required = {"SNP", "chr", "pos", "a1", "a2", "zscore", "gene", "n"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"eQTLGen missing required columns: {missing}")

    if ref_freq_path is None:
        raise ValueError(
            "ref_freq_path is required for eQTLGen Z-to-beta conversion. "
            "Generate via ensure_ref_freq()."
        )

    freq_df = pd.read_csv(ref_freq_path, sep=r"\s+", dtype={"SNP": str})
    freq_df = freq_df[["SNP", "MAF"]].drop_duplicates(subset="SNP")

    n_before = len(df)
    df = df.merge(freq_df, on="SNP", how="inner")
    n_excluded = n_before - len(df)
    if n_excluded > 0:
        logger.warning(
            "Excluded %d eQTLGen SNPs not in reference .frq file", n_excluded
        )

    maf = df["MAF"].values
    z = df["zscore"].values
    n = df["n"].values.astype(float)

    denom = np.sqrt(2.0 * maf * (1.0 - maf) * (n + z**2))
    mask = denom > 0
    df = df.loc[mask].copy()
    denom = denom[mask]
    z = z[mask]

    df["beta"] = z / denom
    df["se"] = 1.0 / denom
    df["pval"] = df.get("pval", 2 * scipy.stats.norm.sf(np.abs(z)))

    df["chr"] = df["chr"].astype(int)
    df["pos"] = df["pos"].astype(int)
    df["a1"] = df["a1"].str.upper()
    df["a2"] = df["a2"].str.upper()

    for col in ("gene_chr", "gene_pos"):
        if col in df.columns:
            df[col] = df[col].astype(int)

    logger.info(
        "Loaded %d eQTLGen cis-eQTL records for %d genes",
        len(df), df["gene"].nunique(),
    )

    out_cols = ["SNP", "gene", "chr", "pos", "a1", "a2", "beta", "se", "pval", "n"]
    for extra in ("gene_chr", "gene_pos"):
        if extra in df.columns:
            out_cols.append(extra)
    return df[out_cols]


def _load_metabrain(eqtl_dir: Path) -> pd.DataFrame:
    """Load MetaBrain cortex eQTL data from the normalized file.

    Expects ``metabrain_cortex_normalized.tsv.gz`` produced by
    ``setup-resources`` (derived from raw per-chromosome files).
    """
    normalized = eqtl_dir / "metabrain_cortex_normalized.tsv.gz"
    if not normalized.exists():
        raise FileNotFoundError(
            f"MetaBrain normalized file not found at {normalized}. "
            "Run 'repogen setup-resources' to generate it from the "
            "raw per-chromosome files in this directory."
        )

    logger.info("Loading MetaBrain from %s", normalized)
    df = pd.read_csv(normalized, sep="\t", dtype={"SNP": str, "gene": str})

    required = {"SNP", "gene", "chr", "pos", "a1", "a2", "beta", "se", "pval"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"MetaBrain normalized file missing columns: {missing}")

    if "n" not in df.columns:
        df["n"] = 2970

    df["chr"] = pd.to_numeric(df["chr"], errors="coerce").astype("Int64")
    df["pos"] = pd.to_numeric(df["pos"], errors="coerce").astype("Int64")
    df["a1"] = df["a1"].str.upper()
    df["a2"] = df["a2"].str.upper()

    for col in ("gene_chr", "gene_pos"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")

    # The normalized MetaBrain file stores composite ``chr:pos:rsid:alleles``
    # SNP tokens. Parse them to bare rsIDs and drop exact duplicates so this legacy
    # loader is consistent with the chunked MR path (multiallelic collisions are kept
    # for harmonisation to resolve, mirroring _load_metabrain_chunked).
    df, _norm_counts = _normalise_metabrain_snp_ids(df)
    df, _dedup_counts = _dedup_metabrain_instruments(df, collapse_multiallelic=False)

    logger.info(
        "Loaded %d MetaBrain cis-eQTL records for %d genes",
        len(df), df["gene"].nunique(),
    )

    out_cols = ["SNP", "gene", "chr", "pos", "a1", "a2", "beta", "se", "pval", "n"]
    for extra in ("gene_chr", "gene_pos"):
        if extra in df.columns:
            out_cols.append(extra)
    return df[out_cols]


# ---------------------------------------------------------------------------
# Memory-safe chunked eQTL loaders
# ---------------------------------------------------------------------------

_EQTLGEN_USECOLS = [
    "Pvalue", "SNP", "SNPChr", "SNPPos", "AssessedAllele",
    "OtherAllele", "Zscore", "Gene", "NrSamples", "GeneChr", "GenePos",
]

_EQTLGEN_DTYPES = {
    "Pvalue": float, "SNP": str, "SNPChr": "Int64", "SNPPos": "Int64",
    "AssessedAllele": str, "OtherAllele": str, "Zscore": float,
    "Gene": str, "NrSamples": "Int64", "GeneChr": "Int64", "GenePos": "Int64",
}

_METABRAIN_USECOLS = [
    "gene", "SNP", "chr", "pos", "a1", "a2", "beta", "se", "pval", "n",
    "gene_chr", "gene_pos", "eaf",
]


def _eqtl_chunks(
    path: Path, chunksize: int, genes: tuple[str, set[str]] | None = None, **read_csv_options,
) -> Iterator[pd.DataFrame]:
    """``pd.read_csv(path, sep="\\t", chunksize=...)``, keeping a Parquet copy.

    The eQTL tables are large gzip files that every run reads twice, and
    decompressing and parsing them is most of that time. The first full read
    writes the parsed chunks to ``.repogen_cache/`` beside the file; later
    reads take the same chunks, with the same values and dtypes, from there.
    A copy made from a file of another size or date, or read with other
    columns, dtypes or chunk size, is ignored and replaced. If it cannot be
    written (a read-only directory, a full disk) the table is simply read as
    before.

    ``genes`` (column, values) says the caller needs only those genes: rows
    of other genes may be left out.
    """
    cache = path.parent / ".repogen_cache" / f"{path.name}.parquet"
    stat = path.stat()
    header = pd.read_csv(path, sep="\t", nrows=0, **read_csv_options)
    columns = ",".join(f"{name}={dtype}" for name, dtype in header.dtypes.items())
    made_from = f"{stat.st_size}:{stat.st_mtime_ns}:{chunksize}:{columns}".encode()
    try:
        source = pq.ParquetFile(cache)
        usable = (source.schema_arrow.metadata or {}).get(b"repogen_source") == made_from
    except (OSError, pa.ArrowInvalid):
        usable = False
    if usable:
        logger.info("Reading the Parquet copy of %s", path.name)
        for group in range(source.num_row_groups):
            table = source.read_row_group(group)
            if genes is not None:
                column, wanted = genes
                table = table.filter(pc.is_in(table[column], pa.array(sorted(wanted), table.schema.field(column).type)))
            yield table.to_pandas()
        return

    tmp = cache.with_suffix(f".tmp{os.getpid()}")
    writer = None
    keep = True
    try:
        for chunk in pd.read_csv(path, sep="\t", chunksize=chunksize, **read_csv_options):
            if keep:
                try:
                    table = pa.Table.from_pandas(chunk, preserve_index=False)
                    if writer is None:
                        cache.parent.mkdir(exist_ok=True)
                        schema = table.schema.with_metadata(
                            {**(table.schema.metadata or {}), b"repogen_source": made_from}
                        )
                        writer = pq.ParquetWriter(tmp, schema, compression="zstd")
                    writer.write_table(table.replace_schema_metadata(schema.metadata), row_group_size=chunksize)
                except (OSError, pa.ArrowException, ValueError) as e:
                    logger.warning("No Parquet copy of %s kept: %s", path.name, e)
                    keep = False
            yield chunk
        if keep and writer is not None:
            try:
                writer.close()
                os.replace(tmp, cache)
                logger.info("Parquet copy of %s written to %s", path.name, cache)
            except (OSError, pa.ArrowException) as e:
                logger.warning("No Parquet copy of %s kept: %s", path.name, e)
    finally:
        if writer is not None:
            try:
                writer.close()
            except (OSError, pa.ArrowException):
                pass
        tmp.unlink(missing_ok=True)


def _get_peak_rss_mb() -> float:
    """Return peak RSS in MB (Linux only; returns 0.0 on other platforms)."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) / 1024.0
    except (OSError, ValueError):
        pass
    return 0.0


def load_eqtlgen_allele_frequencies(path: Path) -> pd.DataFrame:
    """eQTLGen's own allele frequencies, indexed by SNP.

    Reads the consortium's file (SNP, AlleleA, AlleleB, AlleleB_all, where
    AlleleB is the assessed allele and AlleleB_all its frequency across
    eQTLGen's cohorts). Returns columns ``allele_b``, ``allele_a`` and
    ``freq_b``, one row per SNP.
    """
    af = pd.read_csv(
        path, sep="\t", usecols=["SNP", "AlleleA", "AlleleB", "AlleleB_all"],
        dtype={"SNP": str, "AlleleA": str, "AlleleB": str, "AlleleB_all": float},
    )
    af = af.drop_duplicates(subset="SNP").set_index("SNP")
    af = af.rename(columns={"AlleleA": "allele_a", "AlleleB": "allele_b", "AlleleB_all": "freq_b"})
    af["allele_a"] = af["allele_a"].str.upper().astype("category")
    af["allele_b"] = af["allele_b"].str.upper().astype("category")
    logger.info("eQTLGen allele frequencies loaded: %d SNPs from %s", len(af), path)
    return af


def _eqtlgen_frequencies(
    chunk: pd.DataFrame,
    allele_frequencies: pd.DataFrame | None,
    maf_index: pd.Series | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Minor-allele and effect-allele frequency for each eQTLGen row.

    With eQTLGen's own frequencies, the effect-allele frequency is the
    frequency of the row's assessed allele (``a1``), turned round when the
    file lists that allele as AlleleA; a row whose alleles match neither way
    gets NaN and is dropped. With only the 1000 Genomes panel, the MAF has
    no allele attached and the effect-allele frequency is unknown (NaN).
    """
    if allele_frequencies is None:
        maf = chunk["SNP"].map(maf_index).to_numpy(dtype=float)
        return maf, np.full(len(chunk), np.nan)
    f = allele_frequencies.reindex(chunk["SNP"])
    a1 = chunk["a1"].str.upper().to_numpy()
    freq_b = f["freq_b"].to_numpy(dtype=float)
    eaf = np.where(
        a1 == f["allele_b"].astype(object).to_numpy(), freq_b,
        np.where(a1 == f["allele_a"].astype(object).to_numpy(), 1.0 - freq_b, np.nan),
    )
    return np.minimum(eaf, 1.0 - eaf), eaf


def _load_eqtlgen_chunked(
    eqtl_dir: Path,
    ref_freq_path: Path,
    instrument_pval: float,
    chunksize: int = 2_000_000,
    allele_frequencies: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, dict], int]:
    """Memory-safe chunked eQTLGen loader for MR instrument extraction.

    ``allele_frequencies`` (from ``load_eqtlgen_allele_frequencies``) supplies
    the frequencies for the z-to-beta conversion and each row's effect-allele
    frequency ``eaf``; without it the 1000 Genomes ``.frq`` MAF is used and
    ``eaf`` is NaN. Rows without a frequency are dropped.

    Returns
    -------
    instruments_df : DataFrame
        Rows with pval < instrument_pval, after the frequency lookup and Z-to-beta.
        Columns: SNP, gene, chr, pos, a1, a2, beta, se, pval, n, eaf, gene_chr, gene_pos
    gene_metadata : dict[str, dict]
        Per-gene anchor metadata {gene_id: {"chr": int, "start": int}}.
        Uses gene_pos (TSS) when available; falls back to min(SNP pos).
    n_genes_valid : int
        Total unique genes after loader validity transforms (Bonferroni denominator).
    """
    eqtl_path = _find_eqtlgen_file(eqtl_dir)

    if ref_freq_path is None and allele_frequencies is None:
        raise ValueError(
            "eQTLGen Z-to-beta conversion needs eQTLGen's allele frequencies "
            "or the reference .frq (ref_freq_path)."
        )

    logger.info(
        "Loading eQTLGen (chunked) from %s [instrument_pval=%.1e, chunksize=%d, frequencies=%s]",
        eqtl_path, instrument_pval, chunksize,
        "eQTLGen" if allele_frequencies is not None else "1000G .frq",
    )

    maf_index = None
    if allele_frequencies is None:
        freq_df = pd.read_csv(
            ref_freq_path, sep=r"\s+", dtype={"SNP": str}, usecols=["SNP", "MAF"],
        )
        freq_df = freq_df.drop_duplicates(subset="SNP")
        maf_index = freq_df.set_index("SNP")["MAF"]
        logger.info("Reference .frq loaded: %d SNPs (%.2f GB)",
                    len(freq_df), freq_df.memory_usage(deep=True).sum() / 1e9)

    valid_genes: set[str] = set()
    gene_metadata: dict[str, dict] = {}
    min_snp_pos: dict[str, int] = {}
    instrument_chunks: list[pd.DataFrame] = []
    total_rows_read = 0
    total_rows_valid = 0
    total_rows_retained = 0

    col_map = {
        "Pvalue": "pval", "SNP": "SNP", "SNPChr": "chr", "SNPPos": "pos",
        "AssessedAllele": "a1", "OtherAllele": "a2", "Zscore": "zscore",
        "Gene": "gene", "NrSamples": "n", "GeneChr": "gene_chr", "GenePos": "gene_pos",
    }

    reader = _eqtl_chunks(
        eqtl_path, chunksize, usecols=_EQTLGEN_USECOLS, dtype=_EQTLGEN_DTYPES,
    )

    t0 = time.time()
    for chunk_idx, chunk in enumerate(reader):
        total_rows_read += len(chunk)

        available = {k: v for k, v in col_map.items() if k in chunk.columns}
        chunk = chunk.rename(columns=available)

        # Frequency lookup (equivalent to an inner join: rows without one are dropped)
        chunk["MAF"], chunk["eaf"] = _eqtlgen_frequencies(chunk, allele_frequencies, maf_index)
        chunk = chunk.dropna(subset=["MAF"])
        if chunk.empty:
            continue

        maf = chunk["MAF"].values
        z = chunk["zscore"].values
        n = chunk["n"].values.astype(float)
        denom = np.sqrt(2.0 * maf * (1.0 - maf) * (n + z**2))
        mask = denom > 0
        chunk = chunk.loc[mask].copy()
        if chunk.empty:
            continue
        denom = denom[mask]
        z = z[mask]

        chunk["beta"] = z / denom
        chunk["se"] = 1.0 / denom
        chunk["pval"] = chunk.get("pval", 2 * scipy.stats.norm.sf(np.abs(z)))
        chunk["chr"] = chunk["chr"].astype(int)
        chunk["pos"] = chunk["pos"].astype(int)

        for col in ("gene_chr", "gene_pos"):
            if col in chunk.columns:
                chunk[col] = pd.to_numeric(chunk[col], errors="coerce").astype("Int64")

        total_rows_valid += len(chunk)
        chunk_genes = chunk["gene"].unique()
        valid_genes.update(chunk_genes)

        # Vectorized gene metadata extraction via grouped pass
        has_gene_pos = "gene_pos" in chunk.columns and "gene_chr" in chunk.columns
        new_genes = [g for g in chunk_genes if g not in gene_metadata]
        continuing_fallback_genes = [g for g in chunk_genes if g in min_snp_pos]

        if new_genes:
            new_gene_chunk = chunk.loc[chunk["gene"].isin(new_genes)]
            grp = new_gene_chunk.groupby("gene", sort=False)
            first_rows = grp.nth(0).set_index("gene")
            pos_mins = grp["pos"].min()

            for g in new_genes:
                if g not in first_rows.index:
                    continue
                row0 = first_rows.loc[g]
                if (
                    has_gene_pos
                    and pd.notna(row0.get("gene_chr"))
                    and pd.notna(row0.get("gene_pos"))
                ):
                    gene_metadata[g] = {
                        "chr": int(row0["gene_chr"]),
                        "start": int(row0["gene_pos"]),
                    }
                else:
                    pos_min = int(pos_mins[g])
                    gene_metadata[g] = {"chr": int(row0["chr"]), "start": pos_min}
                    min_snp_pos[g] = pos_min

        if continuing_fallback_genes:
            fallback_chunk = chunk.loc[chunk["gene"].isin(continuing_fallback_genes)]
            chunk_mins = fallback_chunk.groupby("gene", sort=False)["pos"].min()
            for g in continuing_fallback_genes:
                if g in chunk_mins.index:
                    chunk_min = int(chunk_mins[g])
                    if chunk_min < min_snp_pos[g]:
                        min_snp_pos[g] = chunk_min
                        gene_metadata[g]["start"] = chunk_min

        # Extract instruments (apply a1/a2 uppercasing only to retained rows)
        sig_mask = chunk["pval"] < instrument_pval
        if sig_mask.any():
            instruments = chunk.loc[sig_mask].copy()
            instruments["a1"] = instruments["a1"].str.upper()
            instruments["a2"] = instruments["a2"].str.upper()
            out_cols = ["SNP", "gene", "chr", "pos", "a1", "a2", "beta", "se", "pval", "n"]
            for extra in ("eaf", "gene_chr", "gene_pos"):
                if extra in instruments.columns:
                    out_cols.append(extra)
            instrument_chunks.append(instruments[out_cols])
            total_rows_retained += len(instruments)

        if (chunk_idx + 1) % 5 == 0:
            elapsed = time.time() - t0
            logger.info(
                "  eQTLGen chunk %d: %d rows read, %d valid, %d instruments, "
                "%d genes | %.1fs elapsed",
                chunk_idx + 1, total_rows_read, total_rows_valid,
                total_rows_retained, len(valid_genes), elapsed,
            )

    elapsed = time.time() - t0
    n_genes_valid = len(valid_genes)

    if instrument_chunks:
        instruments_df = pd.concat(instrument_chunks, ignore_index=True)
    else:
        out_cols = ["SNP", "gene", "chr", "pos", "a1", "a2", "beta", "se", "pval", "n", "eaf",
                    "gene_chr", "gene_pos"]
        instruments_df = pd.DataFrame(columns=out_cols)

    logger.info(
        "eQTLGen chunked load complete: %d rows read, %d valid, "
        "%d instruments retained, %d genes (Bonf denom) | %.1fs",
        total_rows_read, total_rows_valid, len(instruments_df),
        n_genes_valid, elapsed,
    )

    return instruments_df, gene_metadata, n_genes_valid


# ---------------------------------------------------------------------------
# MetaBrain SNP normalisation & deduplication
# ---------------------------------------------------------------------------

# Exact bare-rsID pattern (case-insensitive, whole token). MetaBrain distributes a
# composite SNP identifier ``chr:pos:rsid:alleles`` (e.g. "10:100000012:rs12345:A_G");
# the GWAS and eQTLGen sources use bare rsIDs ("rs12345"). We parse *field-aware*
# (bare token, or the 3rd colon-field of the composite) rather than extracting any
# ``rs\d+`` substring, so malformed tokens are dropped rather than silently accepted.
_METABRAIN_BARE_RSID_RE = r"rs\d+"


def _normalise_metabrain_snp_ids(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Parse MetaBrain composite SNP tokens to bare, lowercase rsIDs (field-aware).

    MetaBrain's ``SNP`` column carries a composite ``chr:pos:rsid:alleles`` token
    (e.g. ``10:100000012:rs12345:A_G``), whereas the GWAS and eQTLGen sources use
    bare rsIDs (``rs12345``). Left unparsed, MetaBrain instruments never join the
    GWAS on ``SNP`` and the source silently collapses to a handful of positionally
    recovered rows. This helper resolves the rsID *field-aware*:

    - a whole token matching ``^rs\\d+$`` (case-insensitive) is treated as a bare rsID;
    - otherwise the token is split on ``:`` and the third field (index 2, the
      ``rsid`` slot of ``chr:pos:rsid:alleles``) is used, but only if it itself
      matches ``^rs\\d+$``;
    - any other token (no rsID in the expected slot, e.g. positional-only
      ``chr:pos:ref:alt``) is dropped and counted.

    This is stricter than substring extraction: it will not lift an ``rs\\d+`` out of
    an unexpected field, so parse-recovery counters are not overstated. The helper is
    *idempotent* (bare rsIDs pass through), trims whitespace, canonicalises ``RS``->``rs``,
    and preserves the original token in an additive internal ``variant_id`` column.

    Returns ``(normalised_df, counts)`` where ``counts`` has keys:
    ``metabrain_snp_bare_rsid``, ``metabrain_snp_composite_parsed``,
    ``metabrain_snp_dropped_non_rsid``, ``metabrain_rows_after_snp_normalisation``.
    """
    counts = {
        "metabrain_snp_bare_rsid": 0,
        "metabrain_snp_composite_parsed": 0,
        "metabrain_snp_dropped_non_rsid": 0,
        "metabrain_rows_after_snp_normalisation": 0,
    }

    out = df.copy()
    if out.empty or "SNP" not in out.columns:
        if "variant_id" not in out.columns:
            out["variant_id"] = pd.Series(dtype=object)
        counts["metabrain_rows_after_snp_normalisation"] = len(out)
        return out, counts

    snp_raw = out["SNP"].astype("string")
    snp_trimmed = snp_raw.str.strip()
    # Provenance: keep the original (untrimmed) token.
    out["variant_id"] = snp_raw

    # Bare rsID (whole token).
    bare_mask = snp_trimmed.str.fullmatch(f"(?i){_METABRAIN_BARE_RSID_RE}").fillna(False)

    # Composite: split on ':' (cap at 4 fields), take field index 2 (the rsid slot).
    parts = snp_trimmed.str.split(":", n=3, expand=True)
    if parts.shape[1] >= 3:
        field2 = parts[2]
        field2_mask = field2.str.fullmatch(
            f"(?i){_METABRAIN_BARE_RSID_RE}"
        ).fillna(False)
    else:
        field2 = pd.Series(pd.NA, index=snp_trimmed.index, dtype="string")
        field2_mask = pd.Series(False, index=snp_trimmed.index)

    composite_mask = (~bare_mask) & field2_mask

    resolved = pd.Series(pd.NA, index=snp_trimmed.index, dtype="string")
    resolved[bare_mask] = snp_trimmed[bare_mask].str.lower()
    resolved[composite_mask] = field2[composite_mask].str.lower()
    matched = resolved.notna()

    counts["metabrain_snp_bare_rsid"] = int(bare_mask.sum())
    counts["metabrain_snp_composite_parsed"] = int(composite_mask.sum())
    counts["metabrain_snp_dropped_non_rsid"] = int((~matched).sum())

    out["SNP"] = resolved
    out = out.loc[matched].reset_index(drop=True)
    # Restore plain-object str dtype to match GWAS/eQTLGen 'SNP' convention.
    out["SNP"] = out["SNP"].astype(str)
    out["variant_id"] = out["variant_id"].astype(str)

    counts["metabrain_rows_after_snp_normalisation"] = len(out)
    return out, counts


def _dedup_metabrain_instruments(
    df: pd.DataFrame,
    collapse_multiallelic: bool = True,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """De-duplicate MetaBrain rows sharing an rsID within a gene.

    After composite->rsID normalisation, MetaBrain rows can share a single rsID
    within a gene in two ways:

    - Exact duplicates - identical ``(gene, SNP, a1, a2)``. These are always
      collapsed to the lowest-p row: ``harmonise_gwas_eqtl`` would otherwise keep
      *both* (both allele-compatible and identical), over-weighting ``k``.
    - Multiallelic collisions - same ``(gene, SNP)`` but different allele pairs.

    Handling of multiallelic collisions is controlled by ``collapse_multiallelic``:

    - ``True`` (colocalisation path): collapse to one row per ``(gene, SNP)``,
      keeping the lowest p-value with a deterministic allele tiebreak. This is
      correct for ``coloc_abf`` (which is orientation-invariant - it uses squared
      z-scores - and must not double-count a SNP).
    - ``False`` (MR-instrument path): keep multiallelic rows and let
      ``harmonise_gwas_eqtl`` select the single GWAS-allele-compatible pair
      downstream. Collapsing by p-value alone here is unsafe: if the lowest-p pair
      is allele-incompatible/palindromic while a higher-p pair would harmonise, the
      valid instrument would be lost. ``clump_instruments`` de-duplicates its PLINK
      input, so the surviving multiallelic rows do not destabilise clumping.

    Returns ``(deduped_df, counts)`` where ``counts`` has keys:
    ``metabrain_exact_duplicate_rows``, ``metabrain_multiallelic_collisions``,
    ``metabrain_rows_after_dedup``.
    """
    counts = {
        "metabrain_exact_duplicate_rows": 0,
        "metabrain_multiallelic_collisions": 0,
        "metabrain_rows_after_dedup": 0,
    }
    key = ["gene", "SNP"]
    if df.empty or not set(key).issubset(df.columns):
        counts["metabrain_rows_after_dedup"] = len(df)
        return df, counts

    n_before = len(df)

    exact_subset = [c for c in ("gene", "SNP", "a1", "a2") if c in df.columns]
    counts["metabrain_exact_duplicate_rows"] = int(
        df.duplicated(subset=exact_subset).sum()
    )

    if {"a1", "a2"}.issubset(df.columns):
        allele_pair = df["a1"].astype(str) + "/" + df["a2"].astype(str)
        allele_nunique = allele_pair.groupby([df["gene"], df["SNP"]]).nunique()
        counts["metabrain_multiallelic_collisions"] = int((allele_nunique > 1).sum())

    sort_cols = list(key)
    ascending = [True, True]
    if "pval" in df.columns:
        sort_cols.append("pval")
        ascending.append(True)
    for tb in ("a1", "a2"):
        if tb in df.columns:
            sort_cols.append(tb)
            ascending.append(True)

    # Dedup key: full (gene, SNP) when collapsing multiallelic; else exact-only.
    dedup_subset = key if collapse_multiallelic else exact_subset
    out = (
        df.sort_values(sort_cols, ascending=ascending, kind="mergesort")
        .drop_duplicates(subset=dedup_subset, keep="first")
        .reset_index(drop=True)
    )
    counts["metabrain_rows_after_dedup"] = len(out)

    if counts["metabrain_multiallelic_collisions"] > 0 or counts[
        "metabrain_exact_duplicate_rows"
    ] > 0:
        logger.warning(
            "MetaBrain dedup (collapse_multiallelic=%s): %d multiallelic "
            "(gene,SNP) collisions, %d exact duplicate rows (%d -> %d rows)",
            collapse_multiallelic,
            counts["metabrain_multiallelic_collisions"],
            counts["metabrain_exact_duplicate_rows"],
            n_before,
            len(out),
        )
    return out, counts


def _load_metabrain_chunked(
    eqtl_dir: Path,
    instrument_pval: float,
    chunksize: int = 2_000_000,
    stats_out: dict[str, int] | None = None,
) -> tuple[pd.DataFrame, dict[str, dict], int]:
    """Memory-safe chunked MetaBrain loader for MR instrument extraction.

    Returns same tuple structure as _load_eqtlgen_chunked.
    """
    normalized = eqtl_dir / "metabrain_cortex_normalized.tsv.gz"
    if not normalized.exists():
        raise FileNotFoundError(
            f"MetaBrain normalized file not found at {normalized}. "
            "Run 'repogen setup-resources' to generate it."
        )

    logger.info(
        "Loading MetaBrain (chunked) from %s [instrument_pval=%.1e, chunksize=%d]",
        normalized, instrument_pval, chunksize,
    )

    usecols = [c for c in _METABRAIN_USECOLS]
    dtypes = {"SNP": str, "gene": str}

    valid_genes: set[str] = set()
    gene_metadata: dict[str, dict] = {}
    min_snp_pos: dict[str, int] = {}
    instrument_chunks: list[pd.DataFrame] = []
    total_rows_read = 0
    total_rows_retained = 0

    reader = _eqtl_chunks(
        normalized, chunksize, dtype=dtypes, usecols=lambda c: c in usecols,
    )

    t0 = time.time()
    for chunk_idx, chunk in enumerate(reader):
        total_rows_read += len(chunk)

        if "n" not in chunk.columns:
            chunk["n"] = 2970

        chunk["chr"] = pd.to_numeric(chunk["chr"], errors="coerce").astype("Int64")
        chunk["pos"] = pd.to_numeric(chunk["pos"], errors="coerce").astype("Int64")

        for col in ("gene_chr", "gene_pos"):
            if col in chunk.columns:
                chunk[col] = pd.to_numeric(chunk[col], errors="coerce").astype("Int64")

        chunk_genes = chunk["gene"].unique()
        valid_genes.update(chunk_genes)

        # Vectorized gene metadata extraction via grouped pass
        has_gene_pos = "gene_pos" in chunk.columns and "gene_chr" in chunk.columns
        new_genes = [g for g in chunk_genes if g not in gene_metadata]
        continuing_fallback_genes = [g for g in chunk_genes if g in min_snp_pos]

        if new_genes:
            new_gene_chunk = chunk.loc[chunk["gene"].isin(new_genes)]
            grp = new_gene_chunk.groupby("gene", sort=False)
            first_rows = grp.nth(0).set_index("gene")
            pos_mins = grp["pos"].min()

            for g in new_genes:
                if g not in first_rows.index:
                    continue
                row0 = first_rows.loc[g]
                if (
                    has_gene_pos
                    and pd.notna(row0.get("gene_chr"))
                    and pd.notna(row0.get("gene_pos"))
                ):
                    gene_metadata[g] = {
                        "chr": int(row0["gene_chr"]),
                        "start": int(row0["gene_pos"]),
                    }
                else:
                    pos_val = pos_mins.get(g)
                    if pd.notna(pos_val):
                        pos_min = int(pos_val)
                        gene_metadata[g] = {"chr": int(row0["chr"]), "start": pos_min}
                        min_snp_pos[g] = pos_min

        if continuing_fallback_genes:
            fallback_chunk = chunk.loc[chunk["gene"].isin(continuing_fallback_genes)]
            chunk_mins = fallback_chunk.groupby("gene", sort=False)["pos"].min()
            for g in continuing_fallback_genes:
                if g in chunk_mins.index:
                    pos_val = chunk_mins[g]
                    if pd.notna(pos_val):
                        chunk_min = int(pos_val)
                        if chunk_min < min_snp_pos[g]:
                            min_snp_pos[g] = chunk_min
                            gene_metadata[g]["start"] = chunk_min

        # Extract instruments (apply a1/a2 uppercasing only to retained rows)
        sig_mask = chunk["pval"] < instrument_pval
        if sig_mask.any():
            instruments = chunk.loc[sig_mask].copy()
            instruments["a1"] = instruments["a1"].str.upper()
            instruments["a2"] = instruments["a2"].str.upper()
            out_cols = ["SNP", "gene", "chr", "pos", "a1", "a2", "beta", "se", "pval", "n"]
            for extra in ("eaf", "gene_chr", "gene_pos"):
                if extra in instruments.columns:
                    out_cols.append(extra)
            instrument_chunks.append(instruments[out_cols])
            total_rows_retained += len(instruments)

        if (chunk_idx + 1) % 10 == 0:
            elapsed = time.time() - t0
            logger.info(
                "  MetaBrain chunk %d: %d rows read, %d instruments, "
                "%d genes | %.1fs elapsed",
                chunk_idx + 1, total_rows_read,
                total_rows_retained, len(valid_genes), elapsed,
            )

    elapsed = time.time() - t0
    n_genes_valid = len(valid_genes)

    if instrument_chunks:
        instruments_df = pd.concat(instrument_chunks, ignore_index=True)
    else:
        out_cols = ["SNP", "gene", "chr", "pos", "a1", "a2", "beta", "se", "pval", "n", "eaf",
                    "gene_chr", "gene_pos"]
        instruments_df = pd.DataFrame(columns=out_cols)

    # Parse composite SNP tokens to bare rsIDs, then remove *exact*
    # duplicate rows only. Multiallelic (gene,SNP) collisions are deliberately kept
    # so harmonise_gwas_eqtl can select the GWAS-allele-compatible pair downstream
    # (collapsing by p-value alone could discard the compatible instrument).
    instruments_df, norm_counts = _normalise_metabrain_snp_ids(instruments_df)
    instruments_df, dedup_counts = _dedup_metabrain_instruments(
        instruments_df, collapse_multiallelic=False,
    )
    if stats_out is not None:
        stats_out.update(norm_counts)
        stats_out.update(dedup_counts)

    logger.info(
        "MetaBrain SNP normalisation: %d bare, %d composite parsed, %d dropped "
        "(non-rsID); %d rows after normalisation, %d after dedup "
        "(%d exact dups, %d multiallelic collisions)",
        norm_counts["metabrain_snp_bare_rsid"],
        norm_counts["metabrain_snp_composite_parsed"],
        norm_counts["metabrain_snp_dropped_non_rsid"],
        norm_counts["metabrain_rows_after_snp_normalisation"],
        dedup_counts["metabrain_rows_after_dedup"],
        dedup_counts["metabrain_exact_duplicate_rows"],
        dedup_counts["metabrain_multiallelic_collisions"],
    )

    logger.info(
        "MetaBrain chunked load complete: %d rows read, %d instruments retained, "
        "%d genes (Bonf denom) | %.1fs",
        total_rows_read, len(instruments_df), n_genes_valid, elapsed,
    )

    return instruments_df, gene_metadata, n_genes_valid


def _load_eqtl_coloc_genes(
    eqtl_dir: Path,
    ref_freq_path: Path | None,
    gene_set: set[str],
    source: str,
    chunksize: int = 2_000_000,
    allele_frequencies: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Reload full locus data for specific genes (coloc Phase 3).

    Re-streams the source file, retaining ALL rows for genes in gene_set.
    Applies same validity transforms as the respective full loader,
    including the same eQTLGen allele frequencies.
    """
    if not gene_set:
        return pd.DataFrame()

    if source == "eqtlgen":
        return _reload_eqtlgen_for_coloc(
            eqtl_dir, ref_freq_path, gene_set, chunksize, allele_frequencies,
        )
    elif source.startswith("metabrain"):
        return _reload_metabrain_for_coloc(eqtl_dir, gene_set, chunksize)
    else:
        raise ValueError(f"Unknown eQTL source for coloc reload: {source}")


def _reload_eqtlgen_for_coloc(
    eqtl_dir: Path,
    ref_freq_path: Path,
    gene_set: set[str],
    chunksize: int,
    allele_frequencies: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Re-stream eQTLGen retaining all rows for specified genes."""
    eqtl_path = _find_eqtlgen_file(eqtl_dir)

    maf_index = None
    if allele_frequencies is None:
        freq_df = pd.read_csv(
            ref_freq_path, sep=r"\s+", dtype={"SNP": str}, usecols=["SNP", "MAF"],
        )
        maf_index = freq_df.drop_duplicates(subset="SNP").set_index("SNP")["MAF"]

    col_map = {
        "Pvalue": "pval", "SNP": "SNP", "SNPChr": "chr", "SNPPos": "pos",
        "AssessedAllele": "a1", "OtherAllele": "a2", "Zscore": "zscore",
        "Gene": "gene", "NrSamples": "n", "GeneChr": "gene_chr", "GenePos": "gene_pos",
    }

    logger.info("Coloc reload: streaming eQTLGen for %d genes", len(gene_set))
    retained_chunks: list[pd.DataFrame] = []
    t0 = time.time()

    reader = _eqtl_chunks(
        eqtl_path, chunksize, genes=("Gene", gene_set),
        usecols=_EQTLGEN_USECOLS, dtype=_EQTLGEN_DTYPES,
    )

    for chunk in reader:
        available = {k: v for k, v in col_map.items() if k in chunk.columns}
        chunk = chunk.rename(columns=available)

        chunk = chunk.loc[chunk["gene"].isin(gene_set)].copy()
        if chunk.empty:
            continue

        chunk["MAF"], _ = _eqtlgen_frequencies(chunk, allele_frequencies, maf_index)
        chunk = chunk.dropna(subset=["MAF"])
        if chunk.empty:
            continue

        maf = chunk["MAF"].values
        z = chunk["zscore"].values
        n = chunk["n"].values.astype(float)
        denom = np.sqrt(2.0 * maf * (1.0 - maf) * (n + z**2))
        mask = denom > 0
        chunk = chunk.loc[mask].copy()
        if chunk.empty:
            continue
        denom = denom[mask]
        z = z[mask]

        chunk["beta"] = z / denom
        chunk["se"] = 1.0 / denom
        chunk["pval"] = chunk.get("pval", 2 * scipy.stats.norm.sf(np.abs(z)))
        chunk["chr"] = chunk["chr"].astype(int)
        chunk["pos"] = chunk["pos"].astype(int)
        chunk["a1"] = chunk["a1"].str.upper()
        chunk["a2"] = chunk["a2"].str.upper()

        for col in ("gene_chr", "gene_pos"):
            if col in chunk.columns:
                chunk[col] = pd.to_numeric(chunk[col], errors="coerce").astype("Int64")

        out_cols = ["SNP", "gene", "chr", "pos", "a1", "a2", "beta", "se", "pval", "n"]
        for extra in ("gene_chr", "gene_pos"):
            if extra in chunk.columns:
                out_cols.append(extra)
        retained_chunks.append(chunk[out_cols])

    elapsed = time.time() - t0
    if retained_chunks:
        result = pd.concat(retained_chunks, ignore_index=True)
    else:
        result = pd.DataFrame()

    logger.info(
        "Coloc reload complete: %d rows for %d genes | %.1fs",
        len(result), result["gene"].nunique() if not result.empty else 0, elapsed,
    )
    return result


def _reload_metabrain_for_coloc(
    eqtl_dir: Path,
    gene_set: set[str],
    chunksize: int,
) -> pd.DataFrame:
    """Re-stream MetaBrain retaining all rows for specified genes."""
    normalized = eqtl_dir / "metabrain_cortex_normalized.tsv.gz"

    usecols = [c for c in _METABRAIN_USECOLS]
    dtypes = {"SNP": str, "gene": str}

    logger.info("Coloc reload: streaming MetaBrain for %d genes", len(gene_set))
    retained_chunks: list[pd.DataFrame] = []
    t0 = time.time()

    reader = _eqtl_chunks(
        normalized, chunksize, genes=("gene", gene_set),
        dtype=dtypes, usecols=lambda c: c in usecols,
    )

    for chunk in reader:
        chunk = chunk.loc[chunk["gene"].isin(gene_set)]
        if chunk.empty:
            continue

        if "n" not in chunk.columns:
            chunk["n"] = 2970

        chunk["chr"] = pd.to_numeric(chunk["chr"], errors="coerce").astype("Int64")
        chunk["pos"] = pd.to_numeric(chunk["pos"], errors="coerce").astype("Int64")
        chunk["a1"] = chunk["a1"].str.upper()
        chunk["a2"] = chunk["a2"].str.upper()

        for col in ("gene_chr", "gene_pos"):
            if col in chunk.columns:
                chunk[col] = pd.to_numeric(chunk[col], errors="coerce").astype("Int64")

        out_cols = ["SNP", "gene", "chr", "pos", "a1", "a2", "beta", "se", "pval", "n"]
        for extra in ("gene_chr", "gene_pos"):
            if extra in chunk.columns:
                out_cols.append(extra)
        retained_chunks.append(chunk[out_cols])

    elapsed = time.time() - t0
    if retained_chunks:
        result = pd.concat(retained_chunks, ignore_index=True)
    else:
        result = pd.DataFrame()

    # Apply the same SNP normalisation used in Phase 1 so the coloc merge
    # keys (SNP) line up with the GWAS rsIDs. Collapse multiallelic collisions to
    # one row per (gene, SNP) here - coloc_abf is orientation-invariant (uses z²) and
    # must not double-count a SNP, so lowest-p selection is correct for coloc.
    result, norm_counts = _normalise_metabrain_snp_ids(result)
    result, dedup_counts = _dedup_metabrain_instruments(
        result, collapse_multiallelic=True,
    )

    logger.info(
        "Coloc reload complete: %d rows for %d genes | %.1fs "
        "(%d composite parsed, %d dropped non-rsID, %d multiallelic collisions)",
        len(result), result["gene"].nunique() if not result.empty else 0, elapsed,
        norm_counts["metabrain_snp_composite_parsed"],
        norm_counts["metabrain_snp_dropped_non_rsid"],
        dedup_counts["metabrain_multiallelic_collisions"],
    )
    return result


# ---------------------------------------------------------------------------
# Instrument selection & clumping
# ---------------------------------------------------------------------------


def select_instruments(
    eqtl_df: pd.DataFrame,
    gene: str,
    cis_window_kb: int,
    gene_start: int,
    gene_chr: int,
    pval_threshold: float,
    f_stat_threshold: float,
) -> pd.DataFrame:
    """Select cis-eQTL instruments for a single gene."""
    gene_eqtl = eqtl_df.loc[eqtl_df["gene"] == gene].copy()
    if gene_eqtl.empty:
        return gene_eqtl

    window = cis_window_kb * 1000
    gene_eqtl = gene_eqtl.loc[
        (gene_eqtl["chr"] == gene_chr)
        & (gene_eqtl["pos"] >= gene_start - window)
        & (gene_eqtl["pos"] <= gene_start + window)
    ]

    gene_eqtl = gene_eqtl.loc[gene_eqtl["pval"] < pval_threshold]

    if gene_eqtl.empty:
        return gene_eqtl

    gene_eqtl["f_stat"] = f_statistic(
        gene_eqtl["beta"].values, gene_eqtl["se"].values
    )
    gene_eqtl = gene_eqtl.loc[gene_eqtl["f_stat"] >= f_stat_threshold]

    return gene_eqtl


def clump_instruments(
    instruments: pd.DataFrame,
    bfile_full_path: Path,
    clump_r2: float,
    clump_kb: int,
    plink_binary: Path,
    gene_chr: int | None = None,
) -> pd.DataFrame:
    """LD-clump instruments using PLINK 1.9 subprocess.

    Parameters
    ----------
    gene_chr : int | None
        If provided (≥1), restricts PLINK to this chromosome via --chr,
        materially reducing reference panel scan time.
    """
    if len(instruments) <= 1:
        return instruments

    tmpdir = None
    try:
        tmpdir = tempfile.mkdtemp(prefix="repogen_clump_")
        clump_file = Path(tmpdir) / "clump_input.txt"
        extract_file = Path(tmpdir) / "extract_snps.txt"
        out_prefix = Path(tmpdir) / "clumped"

        clump_data = instruments[["SNP", "pval"]].rename(columns={"pval": "P"})
        if clump_data["SNP"].duplicated().any():
            # Multiallelic rsIDs (e.g. MetaBrain) would otherwise appear
            # multiple times in the PLINK --clump input; keep one row per SNP
            # (lowest P) so clumping ranks cleanly and does not choke on duplicate
            # IDs. The returned frame still keeps all rows for retained rsIDs, and
            # harmonise_gwas_eqtl then selects the single allele-compatible pair.
            clump_data = (
                clump_data.sort_values("P", kind="mergesort")
                .drop_duplicates(subset="SNP", keep="first")
            )
        clump_data.to_csv(clump_file, sep="\t", index=False)

        extract_snps = instruments["SNP"].dropna().unique()
        extract_file.write_text("\n".join(extract_snps) + "\n")

        # Same panel restricted to one chromosome when a split copy exists
        # (ensure_ref_split); --chr below then selects every variant in it.
        bfile = _chromosome_bfile(bfile_full_path, gene_chr) or bfile_full_path
        cmd = [
            str(plink_binary),
            "--bfile", str(bfile),
            "--extract", str(extract_file),
            "--clump", str(clump_file),
            "--clump-p1", "1",
            "--clump-r2", str(clump_r2),
            "--clump-kb", str(clump_kb),
            "--out", str(out_prefix),
        ]

        if gene_chr is not None and isinstance(gene_chr, int) and gene_chr >= 1:
            cmd.extend(["--chr", str(gene_chr)])
        elif gene_chr is not None:
            logger.warning(
                "Invalid gene_chr=%r for PLINK --chr; running without chromosome scope",
                gene_chr,
            )
        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True)
        except subprocess.CalledProcessError as e:
            combined = (e.stdout or "") + (e.stderr or "")
            log_path = out_prefix.with_suffix(".log")
            if log_path.exists():
                combined += log_path.read_text(errors="replace")
            combined_lower = combined.lower()
            if "no variants remaining" in combined_lower or "0 variants remaining" in combined_lower:
                logger.debug(
                    "PLINK clumping: no variants remaining after filters for "
                    "gene_chr=%s. Returning empty instruments.", gene_chr,
                )
                return instruments.iloc[0:0]
            raise RuntimeError(
                f"PLINK clumping failed (returncode={e.returncode}): "
                f"{(e.stderr or '')[:500]}"
            ) from e

        clumped_path = Path(str(out_prefix) + ".clumped")
        if not clumped_path.exists():
            logger.info(
                "PLINK produced no .clumped file - no variants matched "
                "reference panel. Returning empty instruments."
            )
            return instruments.iloc[0:0]

        clumped_df = pd.read_csv(clumped_path, sep=r"\s+")
        if "SNP" not in clumped_df.columns:
            raise ValueError(
                f"Malformed PLINK .clumped output: 'SNP' column missing. "
                f"Columns found: {list(clumped_df.columns)}"
            )

        retained_snps = set(clumped_df["SNP"].dropna())
        clumped = instruments.loc[instruments["SNP"].isin(retained_snps)]

        logger.debug(
            "Clumped %d -> %d instruments", len(instruments), len(clumped)
        )
        return clumped

    finally:
        if tmpdir is not None:
            import shutil as _shutil
            _shutil.rmtree(tmpdir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Variant harmonisation
# ---------------------------------------------------------------------------


def _complement_allele(allele: str) -> str:
    return "".join(COMPLEMENT.get(b, b) for b in allele)


class _SortedKeys:
    """Rows holding each key, found by bisection in a sorted copy of the keys.

    A pandas index answers a lookup by hashing only while its keys are
    unique; with repeated keys (chr:pos at multi-allelic sites) it scans all
    of them on every call. Bisection costs the same either way.
    """

    def __init__(self, keys: np.ndarray) -> None:
        present = np.flatnonzero(pd.notna(keys))
        self._rows = present[np.argsort(keys[present], kind="stable")]
        self._sorted = keys[self._rows]

    def rows(self, targets: pd.Series) -> np.ndarray:
        wanted = pd.unique(targets.dropna().to_numpy())
        lo = np.searchsorted(self._sorted, wanted, side="left")
        hi = np.searchsorted(self._sorted, wanted, side="right")
        found = [self._rows[a:b] for a, b in zip(lo, hi) if b > a]
        return np.sort(np.concatenate(found)) if found else np.empty(0, dtype=np.intp)


class _GwasJoinIndex:
    """Row positions of the GWAS by rsID and by chr:pos, built once per run.

    Joining an eQTL frame against only the GWAS rows these indexes return
    gives the same frame as joining against the whole GWAS: an inner join
    keeps just the matching rows, in the order of the eQTL rows, and the
    returned positions keep the GWAS order among them. It saves copying the
    GWAS and rebuilding its chr:pos keys for every gene. Everything is built
    here, in the calling thread; worker threads only read it.
    """

    def __init__(self, gwas_df: pd.DataFrame) -> None:
        self._snps = _SortedKeys(gwas_df["SNP"].to_numpy())
        self.pos_keys = (
            gwas_df["CHR"].astype(str) + ":" + gwas_df["POS"].astype(str)
        ).to_numpy()
        self._positions = _SortedKeys(self.pos_keys)

    def rows_for_snps(self, snps: pd.Series) -> np.ndarray:
        return self._snps.rows(snps)

    def rows_for_positions(self, keys: pd.Series) -> np.ndarray:
        return self._positions.rows(keys)


def _contiguous_string_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Store each Arrow-backed string column as a single chunk.

    Parquet is read into many chunks per column, and taking a few rows from
    a chunked Arrow column costs time in proportion to the whole column, so
    every per-gene join would pay for millions of GWAS rows. Values and
    dtypes are unchanged.
    """
    for col in df.columns:
        dtype = df[col].dtype
        if isinstance(dtype, pd.StringDtype) and dtype.storage == "pyarrow":
            df[col] = pd.Series(df[col].to_numpy(), index=df.index, dtype=dtype)
    return df


def _merge_eqtl_gwas_two_stage(
    eqtl_df: pd.DataFrame,
    gwas_df: pd.DataFrame,
    gwas_cols: list[str],
    suffixes: tuple[str, str] = ("_eqtl", "_gwas"),
    lookup: _GwasJoinIndex | None = None,
    positional: bool = True,
) -> pd.DataFrame:
    """Two-stage merge: rsID first, then chr:pos for eQTL rows the rsID join missed.

    Shared by harmonisation and coloc to avoid divergent join strategies.
    ``lookup``, built once from the same ``gwas_df``, restricts both joins to
    the GWAS rows that can match; the result is identical. ``positional``
    False skips the chr:pos stage; callers pass False when the eQTL source
    is on another genome build than the GWAS, where equal numbers are
    different places.
    """
    if lookup is not None:
        gwas_snp = gwas_df.iloc[lookup.rows_for_snps(eqtl_df["SNP"])]
    else:
        gwas_snp = gwas_df.loc[gwas_df["SNP"].notna()]
    merged = eqtl_df.merge(
        gwas_snp[["SNP"] + gwas_cols],
        on="SNP", how="inner", suffixes=suffixes,
    )

    n_rsid = len(merged)
    unmatched = eqtl_df.loc[~eqtl_df["SNP"].isin(merged["SNP"])]

    if positional and len(unmatched) > 0:
        eqtl_pos = unmatched.copy()
        eqtl_pos["_chrpos"] = (
            eqtl_pos["chr"].astype(str) + ":" + eqtl_pos["pos"].astype(str)
        )
        if lookup is not None:
            rows = lookup.rows_for_positions(eqtl_pos["_chrpos"])
            gwas_pos = gwas_df.iloc[rows][gwas_cols].copy()
            gwas_pos.insert(0, "_chrpos", lookup.pos_keys[rows])
        else:
            gwas_pos = gwas_df.copy()
            gwas_pos["_chrpos"] = (
                gwas_pos["CHR"].astype(str) + ":" + gwas_pos["POS"].astype(str)
            )
        pos_merged = eqtl_pos.merge(
            gwas_pos[["_chrpos"] + gwas_cols],
            on="_chrpos", how="inner", suffixes=suffixes,
        )
        if len(pos_merged) > 0:
            pos_merged = pos_merged.drop(columns=["_chrpos"], errors="ignore")
            merged = pd.concat([merged, pos_merged], ignore_index=True)
            logger.info(
                "Two-stage merge: %d via rsID, %d via positional (chr:pos) join",
                n_rsid, len(pos_merged),
            )

    return merged


# Palindromic SNPs whose effect-allele frequency lies within this margin of
# 0.5 in either data set cannot have their strand checked, so they are
# dropped. The margin is TwoSampleMR's default (harmonise_data tolerance).
_PALINDROMIC_MARGIN = 0.08

_COLOC_GWAS_COLS = ["A1", "A2", "BETA", "SE", "P", "N", "CHR", "POS", "MAF"]


def _source_build(source_name: str) -> str | None:
    """Genome build an eQTL source reports positions on, if known."""
    name = str(source_name).lower()
    for prefix, build in _EQTL_SOURCE_BUILD.items():
        if name.startswith(prefix):
            return build
    return None


def _positional_join_allowed(source_name: str, gwas_metadata: GWASMetadata) -> bool:
    """A chr:pos join is meaningful only when both sides use the same build."""
    build = _source_build(source_name)
    return build is not None and build == getattr(gwas_metadata, "genome_build", None)


def _build_instrument_set(
    candidates: pd.DataFrame,
    gwas_df: pd.DataFrame,
    config: MRConfig,
    bfile_full_path: Path,
    plink_binary: Path,
    gene_chr: int | None = None,
    lookup: _GwasJoinIndex | None = None,
    allow_positional: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """Instruments for one gene: match to the GWAS first, then clump by eQTL strength.

    Every candidate is harmonised with the GWAS before clumping, so a strong
    eQTL SNP the GWAS lacks cannot clump away its usable neighbours, as SMR
    likewise takes its top SNP among those both data sets share (Zhu et al.
    2016). Usable SNPs are ranked by eQTL |z|, ties broken by SNP ID; P
    values are not used because eQTLGen floors them, which left the choice
    among ties to file order. PLINK clumps only SNPs in the LD reference
    panel, so when several SNPs are usable the instruments are the clumped
    panel SNPs and the lead is the first index SNP, the strongest of them;
    a gene with none in the panel has no instruments. A single usable SNP
    needs no clumping and is kept whether or not the panel has it.

    Returns the harmonised instrument rows, lead first, and the per-gene
    counts and flags reported in the results.
    """
    info: dict = {
        "n_candidate_snps": int(candidates["SNP"].nunique()),
        "n_usable_snps": 0,
        "lead_instrument_snp": None,
        "lead_instrument_palindromic": None,
        "lead_instrument_in_panel": None,
    }
    harmonised = harmonise_gwas_eqtl(
        gwas_df, candidates, lookup=lookup, allow_positional=allow_positional,
    )
    pal = harmonised.attrs.get("palindromic", {})
    for key in ("kept", "dropped_no_frequency", "dropped_near_half", "dropped_disagree"):
        info[f"palindromic_{key}"] = int(pal.get(key, 0))
    if harmonised.empty:
        return harmonised, info

    abs_z = (harmonised["beta_exposure"] / harmonised["se_exposure"]).abs()
    usable = (
        harmonised.assign(abs_z=abs_z)
        .sort_values(["abs_z", "SNP"], ascending=[False, True], kind="mergesort")
        .drop_duplicates(subset="SNP", keep="first")
        .drop(columns="abs_z")
        .reset_index(drop=True)
    )
    info["n_usable_snps"] = len(usable)
    if len(usable) == 1:
        instruments = usable
        in_panel = usable.loc[0, "in_panel"]
        info["lead_instrument_in_panel"] = None if pd.isna(in_panel) else bool(in_panel)
    else:
        # PLINK orders index SNPs by the P column; a rank-based value keeps
        # the |z| order and stays far below --clump-p2 (0.01).
        to_clump = pd.DataFrame({"SNP": usable["SNP"], "pval": (np.arange(len(usable)) + 1) * 1e-12})
        clumped = clump_instruments(
            to_clump, bfile_full_path,
            clump_r2=config.clump_r2,
            clump_kb=config.cis_window_kb,
            plink_binary=plink_binary,
            gene_chr=gene_chr,
        )
        instruments = usable.loc[usable["SNP"].isin(set(clumped["SNP"]))].reset_index(drop=True)
        if instruments.empty:
            return instruments, info
        info["lead_instrument_in_panel"] = True
    info["lead_instrument_snp"] = instruments.loc[0, "SNP"]
    info["lead_instrument_palindromic"] = bool(instruments.loc[0, "palindromic"])
    return instruments, info


def _panel_variants(prefix: Path, snps: pd.Series) -> tuple[pd.DataFrame, np.ndarray, int] | None:
    """The panel's rows for ``snps``, its genotype bytes and its sample count.

    None when the fileset is one PLINK would treat differently from
    ``native.clump_many``: a ``.bed`` that is not variant-major, or samples
    with parents in the panel, whom PLINK leaves out of LD.
    """
    fam = pd.read_csv(f"{prefix}.fam", sep=r"\s+", header=None, dtype=str)
    bed = np.memmap(f"{prefix}.bed", dtype=np.uint8, mode="r")
    if bytes(bed[:3]) != b"\x6c\x1b\x01" or not (fam[[2, 3]] == "0").all(axis=None):
        return None
    bim = pd.read_csv(f"{prefix}.bim", sep="\t", header=None, usecols=[1, 3], dtype={1: str, 3: np.int64})
    bim.columns = ["SNP", "panel_bp"]
    bim["panel_row"] = np.arange(len(bim))
    if len(bed) - 3 != len(bim) * ((len(fam) + 3) // 4):
        return None
    wanted = snps.drop_duplicates().to_frame("SNP")
    return bim.merge(wanted, on="SNP", how="inner"), bed[3:], len(fam)


def _build_instrument_sets(
    instruments_df: pd.DataFrame,
    gene_info_map: dict[str, dict],
    gwas_df: pd.DataFrame,
    config: MRConfig,
    bfile_full_path: Path,
    lookup: _GwasJoinIndex,
    allow_positional: bool,
    threads: int,
) -> dict[str, tuple[pd.DataFrame, dict]]:
    """``select_instruments`` and ``_build_instrument_set`` for many genes at once.

    One join and one native clumping call per chromosome replace a join and a
    PLINK process per gene; the instruments, their order and the counts are
    the same. Genes missing from the returned dict are left to the per-gene
    code: those off the autosomes, or with a SNP that has no ID or appears
    twice in the panel, and every gene when the native kernels are not built.
    """
    sets: dict[str, tuple[pd.DataFrame, dict]] = {}
    if native.load() is None:
        return sets

    known = {
        g: i for g, i in gene_info_map.items()
        if _chromosome_bfile(bfile_full_path, i.get("chr")) is not None and i.get("start") is not None
    }
    rows = instruments_df.loc[instruments_df["gene"].isin(set(known))]
    rows = rows.loc[~rows["gene"].isin(set(rows.loc[rows["SNP"].isna(), "gene"]))]
    window = config.cis_window_kb * 1000

    for chrom, on_chrom in rows.groupby(rows["gene"].map({g: int(i["chr"]) for g, i in known.items()})):
        genes = on_chrom["gene"].unique()
        start = on_chrom["gene"].map({g: known[g]["start"] for g in genes})
        selected = (
            (on_chrom["chr"] == chrom)
            & (on_chrom["pos"] >= start - window) & (on_chrom["pos"] <= start + window)
            & (on_chrom["pval"] < config.instrument_pval)
        )
        candidates = on_chrom.loc[selected.fillna(False).astype(bool)]
        strong = f_statistic(candidates["beta"].values, candidates["se"].values) >= config.f_stat_threshold
        candidates = candidates.loc[strong]
        nothing = {g: (pd.DataFrame(), {}) for g in genes}
        harmonised = harmonise_gwas_eqtl(
            gwas_df, candidates, lookup=lookup, allow_positional=allow_positional, by_gene=True,
        )
        if harmonised.empty:
            sets.update(nothing)
            continue
        palindromic = harmonised.attrs.pop("palindromic")

        # Rank as _build_instrument_set does, within each gene.
        abs_z = (harmonised["beta_exposure"] / harmonised["se_exposure"]).abs()
        usable = (
            harmonised.assign(abs_z=abs_z)
            .sort_values(["gene", "abs_z", "SNP"], ascending=[True, False, True], kind="mergesort")
            .drop_duplicates(subset=["gene", "SNP"], keep="first")
            .drop(columns="abs_z")
            .reset_index(drop=True)
        )
        panel = _panel_variants(_chromosome_bfile(bfile_full_path, chrom), usable["SNP"])
        if panel is None:
            logger.info("Chromosome %d: reference panel needs PLINK, clumping gene by gene", chrom)
            continue
        variants, bed, n_samples = panel
        repeated = set(variants.loc[variants["SNP"].duplicated(), "SNP"])
        variants = variants.drop_duplicates(subset="SNP")
        located = usable[["SNP"]].merge(variants, on="SNP", how="left")

        gene_of = usable["gene"].to_numpy()
        first = np.flatnonzero(np.r_[True, gene_of[1:] != gene_of[:-1]])
        offsets = np.r_[first, len(usable)]
        n_usable = np.diff(offsets)
        keep = native.clump_many(
            bed, n_samples, offsets,
            located["panel_row"].fillna(-1).to_numpy(np.int64), located["panel_bp"].fillna(0).to_numpy(np.int32),
            r2=config.clump_r2, kb=config.cis_window_kb, threads=threads,
        )
        # A single usable SNP is kept whether or not the panel has it.
        keep |= np.repeat(n_usable == 1, n_usable)
        instruments = usable.loc[keep].drop(columns="gene")
        last = np.cumsum(np.add.reduceat(keep, first, dtype=np.int64))
        by_plink = set(usable.loc[usable["SNP"].isin(repeated), "gene"]) if repeated else set()

        n_candidates = candidates.groupby("gene")["SNP"].nunique()
        for i, gene in enumerate(gene_of[first]):
            del nothing[gene]
            if gene in by_plink:
                continue
            chosen = instruments.iloc[last[i - 1] if i else 0:last[i]].reset_index(drop=True)
            info = {
                "n_candidate_snps": int(n_candidates[gene]),
                "n_usable_snps": int(n_usable[i]),
                "lead_instrument_snp": None,
                "lead_instrument_palindromic": None,
                "lead_instrument_in_panel": None,
                **{f"palindromic_{key}": int(n) for key, n in palindromic.loc[gene].items()},
            }
            if not chosen.empty:
                in_panel = chosen.loc[0, "in_panel"]
                info["lead_instrument_snp"] = chosen.loc[0, "SNP"]
                info["lead_instrument_palindromic"] = bool(chosen.loc[0, "palindromic"])
                info["lead_instrument_in_panel"] = (
                    True if n_usable[i] > 1 else None if pd.isna(in_panel) else bool(in_panel)
                )
            sets[gene] = (chosen, info)
        sets.update(nothing)
    return sets


def _coloc_shared_snps(
    eqtl_gene_df: pd.DataFrame,
    gwas_df: pd.DataFrame,
    lookup: _GwasJoinIndex | None = None,
    allow_positional: bool = True,
) -> pd.DataFrame:
    """SNPs shared by a gene's eQTL region and the GWAS, for colocalisation.

    coloc.abf uses squared z scores, so allele orientation does not matter,
    but a joined row must be the same variant: when both sides carry
    alleles, rows whose alleles do not match in any orientation are
    dropped. Each SNP is counted once.
    """
    gwas_cols = [c for c in _COLOC_GWAS_COLS if c in gwas_df.columns]
    shared = _merge_eqtl_gwas_two_stage(
        eqtl_gene_df, gwas_df, gwas_cols, suffixes=("_eqtl", "_gwas"),
        lookup=lookup, positional=allow_positional,
    )
    if shared.empty:
        return shared
    if {"a1", "a2", "A1", "A2"}.issubset(shared.columns):
        m = _allele_matches(shared)
        same_variant = m["direct"] | m["flipped"] | m["comp_direct"] | m["comp_flipped"]
        shared = shared.loc[same_variant]
    return shared.drop_duplicates(subset="SNP", keep="first").reset_index(drop=True)


def _allele_matches(merged: pd.DataFrame) -> dict[str, np.ndarray]:
    """Compare eQTL alleles (a1, a2) with GWAS alleles (A1, A2) row by row.

    A large frame repeats a few distinct allele combinations, so each is
    compared once and its answer given to every row that has it.
    """
    if len(merged) > 10_000:
        combination = merged.groupby(["a1", "a2", "A1", "A2"], sort=False, dropna=False).ngroup()
        _, first, row_of = np.unique(combination.to_numpy(), return_index=True, return_inverse=True)
        if len(first) <= 10_000:
            return {k: v[row_of] for k, v in _allele_matches(merged.iloc[first]).items()}
    e_a1 = merged["a1"].str.upper().values
    e_a2 = merged["a2"].str.upper().values
    g_a1 = merged["A1"].str.upper().values
    g_a2 = merged["A2"].str.upper().values
    comp_a1 = np.array([_complement_allele(a) for a in e_a1])
    comp_a2 = np.array([_complement_allele(a) for a in e_a2])
    return {
        "direct": (e_a1 == g_a1) & (e_a2 == g_a2),
        "flipped": (e_a1 == g_a2) & (e_a2 == g_a1),
        "comp_direct": (comp_a1 == g_a1) & (comp_a2 == g_a2),
        "comp_flipped": (comp_a1 == g_a2) & (comp_a2 == g_a1),
        "palindromic": np.array([
            (set(a) == {"A", "T"} or set(a) == {"C", "G"}) for a in zip(e_a1, e_a2)
        ], dtype=bool),
    }


def harmonise_gwas_eqtl(
    gwas_df: pd.DataFrame,
    instruments: pd.DataFrame,
    lookup: _GwasJoinIndex | None = None,
    allow_positional: bool = True,
    by_gene: bool = False,
) -> pd.DataFrame:
    """Align GWAS and eQTL alleles for MR instruments.

    Non-palindromic SNPs match directly, swapped, or on the other strand.
    A palindromic SNP (A/T or C/G) cannot show a strand flip in its letters,
    so it is matched on the forward strand, which PGC3, MetaBrain and
    eQTLGen all use, and kept only when the check the letters cannot make
    is possible by frequency: the eQTL effect-allele frequency (``eaf``) and
    the GWAS control frequency (``FCON``) of that allele are both known,
    both at least ``_PALINDROMIC_MARGIN`` from 0.5, and on the same side of
    it, the check MR-Base describes (Hemani et al. 2018); a disagreement is
    dropped rather than flipped. Without those frequencies palindromic SNPs
    are dropped. The counts are in ``result.attrs["palindromic"]``.

    ``lookup`` and ``allow_positional`` are passed to the join (see
    ``_merge_eqtl_gwas_two_stage``). ``by_gene`` is for instruments of many
    genes at once: the result gains a ``gene`` column and the counts become a
    frame with one row per gene. No step looks beyond a row and its GWAS
    match, so each gene's rows are those it would get on its own.
    """
    if instruments.empty:
        return pd.DataFrame()

    gwas_cols = ["A1", "A2", "BETA", "SE", "P", "N", "CHR", "POS", "MAF", "FCAS", "FCON", "IN_PANEL"]
    gwas_cols = [c for c in gwas_cols if c in gwas_df.columns]
    merged = _merge_eqtl_gwas_two_stage(
        instruments, gwas_df, gwas_cols, suffixes=("_exp", "_out"), lookup=lookup,
        positional=allow_positional,
    )

    if merged.empty:
        return pd.DataFrame()

    m = _allele_matches(merged)
    direct, flipped, palindromic = m["direct"], m["flipped"], m["palindromic"]
    compatible = direct | flipped | m["comp_direct"] | m["comp_flipped"]

    eaf_eqtl = (
        pd.to_numeric(merged["eaf"], errors="coerce").to_numpy(dtype=float)
        if "eaf" in merged.columns else np.full(len(merged), np.nan)
    )
    fcon = (
        pd.to_numeric(merged["FCON"], errors="coerce").to_numpy(dtype=float)
        if "FCON" in merged.columns else np.full(len(merged), np.nan)
    )
    # GWAS frequency of the eQTL effect allele, on the forward strand.
    eaf_gwas = np.where(direct, fcon, np.where(flipped, 1.0 - fcon, np.nan))
    pal = palindromic & (direct | flipped)
    has_freq = np.isfinite(eaf_eqtl) & np.isfinite(eaf_gwas)
    near_half = has_freq & (
        (np.abs(eaf_eqtl - 0.5) < _PALINDROMIC_MARGIN)
        | (np.abs(eaf_gwas - 0.5) < _PALINDROMIC_MARGIN)
    )
    agree = (eaf_eqtl < 0.5) == (eaf_gwas < 0.5)
    pal_keep = pal & has_freq & ~near_half & agree
    outcomes = {
        "kept": pal_keep,
        "dropped_no_frequency": pal & ~has_freq,
        "dropped_near_half": pal & near_half,
        "dropped_disagree": pal & has_freq & ~near_half & ~agree,
    }
    if by_gene:
        counts = pd.DataFrame(outcomes).groupby(merged["gene"].to_numpy()).sum()
    else:
        counts = {key: int(rows.sum()) for key, rows in outcomes.items()}

    keep = (compatible & ~palindromic) | pal_keep
    flip_sign = np.where(palindromic, flipped, flipped | m["comp_flipped"])

    # Expected for most genes now that every candidate is harmonised (e.g. the
    # second allele pair of a multi-allelic SNP), so not a warning.
    n_excluded_nomatch = int((~compatible & ~palindromic).sum())
    if n_excluded_nomatch > 0:
        logger.debug("Excluded %d SNPs with incompatible alleles", n_excluded_nomatch)

    merged = merged.loc[keep].copy()
    flip_sign = flip_sign[keep]

    gwas_beta = merged["BETA"].values.copy()
    gwas_beta[flip_sign] *= -1

    result = pd.DataFrame({
        "SNP": merged["SNP"].values,
        "pos": merged["pos"].values if "pos" in merged.columns else np.nan,
        "beta_exposure": merged["beta"].values,
        "se_exposure": merged["se"].values,
        "beta_outcome": gwas_beta,
        "se_outcome": merged["SE"].values,
        "pval_exposure": merged["pval"].values if "pval" in merged.columns else np.nan,
        "n_exposure": merged["n"].values if "n" in merged.columns else np.nan,
        "n_outcome": merged["N"].values if "N" in merged.columns else np.nan,
        "maf": merged["MAF"].values if "MAF" in merged.columns else np.nan,
        # Case and control frequencies of the GWAS allele A1, as reported;
        # the liability-scale R^2 they enter does not depend on orientation.
        "fcas": pd.to_numeric(merged["FCAS"], errors="coerce").values if "FCAS" in merged.columns else np.nan,
        "fcon": pd.to_numeric(merged["FCON"], errors="coerce").values if "FCON" in merged.columns else np.nan,
        "palindromic": palindromic[keep],
        "in_panel": merged["IN_PANEL"].values if "IN_PANEL" in merged.columns else None,
    })
    if by_gene:
        result.insert(0, "gene", merged["gene"].values)
    result.attrs["palindromic"] = counts

    return result


# ---------------------------------------------------------------------------
# MR estimation functions
# ---------------------------------------------------------------------------


def f_statistic(beta_exp: np.ndarray, se_exp: np.ndarray) -> np.ndarray:
    """Per-SNP F-statistic. F = (beta/se)^2."""
    return (beta_exp / se_exp) ** 2


def wald_ratio(
    beta_exp: float, se_exp: float, beta_out: float, se_out: float,
) -> tuple[float, float, float]:
    """Single-instrument MR via Wald ratio with full delta-method SE."""
    beta_mr = beta_out / beta_exp
    var_mr = (se_out**2 / beta_exp**2) + (beta_mr**2 * se_exp**2 / beta_exp**2)
    se_mr = np.sqrt(var_mr)
    z = beta_mr / se_mr
    pval = 2.0 * scipy.stats.norm.sf(abs(z))
    return float(beta_mr), float(se_mr), float(pval)


def ivw_fixed_effects(
    beta_exp: np.ndarray, se_exp: np.ndarray,
    beta_out: np.ndarray, se_out: np.ndarray,
) -> tuple[float, float, float]:
    """IVW fixed-effects (Burgess et al. 2013). k≥2 instruments."""
    w = 1.0 / se_out**2
    beta_mr = np.sum(w * beta_exp * beta_out) / np.sum(w * beta_exp**2)
    se_mr = 1.0 / np.sqrt(np.sum(w * beta_exp**2))
    z = beta_mr / se_mr
    pval = 2.0 * scipy.stats.norm.sf(abs(z))
    return float(beta_mr), float(se_mr), float(pval)


def cochrans_q(
    beta_exp: np.ndarray, se_exp: np.ndarray,
    beta_out: np.ndarray, se_out: np.ndarray,
    beta_ivw: float,
) -> tuple[float, float]:
    """Cochran's Q for heterogeneity. Returns (q_stat, q_pval). k≥2."""
    w = 1.0 / se_out**2
    q = float(np.sum(w * (beta_out - beta_ivw * beta_exp) ** 2))
    df = len(beta_exp) - 1
    q_pval = float(scipy.stats.chi2.sf(q, df=df))
    return q, q_pval


def ivw_multiplicative_random_effects(
    beta_exp: np.ndarray, se_exp: np.ndarray,
    beta_out: np.ndarray, se_out: np.ndarray,
) -> tuple[float, float, float]:
    """IVW with multiplicative random effects. Two or more instruments.

    The fixed-effect estimate, with its SE scaled by the residual standard
    error sqrt(Q / (k - 1)) floored at 1, so heterogeneity widens the
    interval and underdispersion never narrows it (the default of the MR
    guidelines, Burgess et al. 2023, and of TwoSampleMR's mr_ivw).
    """
    beta_mr, se_fe, _ = ivw_fixed_effects(beta_exp, se_exp, beta_out, se_out)
    q, _ = cochrans_q(beta_exp, se_exp, beta_out, se_out, beta_mr)
    se_mr = se_fe * max(1.0, float(np.sqrt(q / (len(beta_exp) - 1))))
    pval = 2.0 * scipy.stats.norm.sf(abs(beta_mr / se_mr))
    return float(beta_mr), float(se_mr), float(pval)


def mr_egger(
    beta_exp: np.ndarray, se_exp: np.ndarray,
    beta_out: np.ndarray, se_out: np.ndarray,
) -> dict:
    """MR-Egger regression, as TwoSampleMR's mr_egger_regression. k≥3."""
    sign = np.sign(beta_exp)
    sign[sign == 0] = 1
    bx = beta_exp * sign
    by = beta_out * sign

    w = 1.0 / se_out**2
    X = np.column_stack([np.ones(len(bx)), bx])
    W = np.diag(w)
    XtWX = X.T @ W @ X
    XtWy = X.T @ W @ by

    try:
        coef = np.linalg.solve(XtWX, XtWy)
    except np.linalg.LinAlgError:
        return {
            "intercept": np.nan, "intercept_se": np.nan, "intercept_pval": np.nan,
            "slope": np.nan, "slope_se": np.nan, "slope_pval": np.nan,
        }

    resid = by - X @ coef
    k = len(bx)
    # The residual variance is floored at 1, so an underdispersed fit cannot
    # make the standard errors smaller than their first-order values.
    sigma2 = max(float(np.sum(w * resid**2) / (k - 2)), 1.0)

    cov_matrix = sigma2 * np.linalg.inv(XtWX)
    se_coef = np.sqrt(np.diag(cov_matrix))

    intercept, slope = float(coef[0]), float(coef[1])
    se_intercept, se_slope = float(se_coef[0]), float(se_coef[1])

    t_intercept = intercept / se_intercept if se_intercept > 0 else 0.0
    t_slope = slope / se_slope if se_slope > 0 else 0.0

    df = k - 2
    intercept_pval = float(2 * scipy.stats.t.sf(abs(t_intercept), df=df))
    slope_pval = float(2 * scipy.stats.t.sf(abs(t_slope), df=df))

    return {
        "intercept": intercept, "intercept_se": se_intercept,
        "intercept_pval": intercept_pval,
        "slope": slope, "slope_se": se_slope, "slope_pval": slope_pval,
    }


def _interpolated_weighted_median(beta_iv: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Weighted median of each row of ``beta_iv`` (Bowden et al. 2016).

    The estimates are sorted, each is placed at the middle of its share of
    the total weight, and the median is interpolated between the two that
    straddle one half. ``weights`` holds one weight per column (SNP).
    """
    b = np.atleast_2d(beta_iv)
    order = np.argsort(b, axis=1, kind="stable")
    b_sorted = np.take_along_axis(b, order, axis=1)
    w_sorted = np.asarray(weights, dtype=float)[order]
    cum = (np.cumsum(w_sorted, axis=1) - 0.5 * w_sorted) / w_sorted.sum(axis=1, keepdims=True)
    below = (cum < 0.5).sum(axis=1) - 1
    rows = np.arange(b.shape[0])
    lo, hi = b_sorted[rows, below], b_sorted[rows, below + 1]
    return lo + (hi - lo) * (0.5 - cum[rows, below]) / (cum[rows, below + 1] - cum[rows, below])


def weighted_median(
    beta_exp: np.ndarray, se_exp: np.ndarray,
    beta_out: np.ndarray, se_out: np.ndarray,
    n_boot: int = 1000, seed: int = 42,
) -> tuple[float, float, float]:
    """Weighted median estimator, as TwoSampleMR's mr_weighted_median. k≥3.

    Each SNP's ratio estimate is weighted by the inverse of its second-order
    variance. The SE is the standard deviation of the estimate over a
    parametric bootstrap that redraws both sets of SNP effects and keeps the
    weights; ``seed`` fixes the draws.
    """
    beta_iv = beta_out / beta_exp
    weights = 1.0 / (se_out**2 / beta_exp**2 + beta_out**2 * se_exp**2 / beta_exp**4)
    beta_wm = float(_interpolated_weighted_median(beta_iv, weights)[0])

    rng = np.random.default_rng(seed)
    shape = (n_boot, len(beta_exp))
    bx_boot = rng.normal(beta_exp, se_exp, size=shape)
    by_boot = rng.normal(beta_out, se_out, size=shape)
    se_wm = float(np.std(_interpolated_weighted_median(by_boot / bx_boot, weights), ddof=1))
    pval = float(2 * scipy.stats.norm.sf(abs(beta_wm / se_wm))) if se_wm > 0 else 1.0
    return beta_wm, se_wm, pval


def r2_outcome_liability(
    lor: float, f_cases: float, f_controls: float, prevalence: float,
) -> float:
    """Liability variance of a case-control outcome explained by one SNP.

    TwoSampleMR's get_r_from_lor with the logit model (Lee et al. 2012):
    v / (v + pi^2 / 3), v = lor^2 p (1 - p), where p is the allele's
    population frequency, (1 - K) f_controls + K f_cases at prevalence K.
    Either allele gives the same value.
    """
    p = (1.0 - prevalence) * f_controls + prevalence * f_cases
    v = lor**2 * p * (1.0 - p)
    return float(v / (v + np.pi**2 / 3.0))


def steiger_test(
    r2_exp: float, r2_out: float, n_exp: int, n_out: int,
) -> tuple[float, bool]:
    """Steiger directionality test. Returns (p_value, direction_valid).

    Compares the SNP's correlation with the exposure and with the outcome
    by Fisher's z, as TwoSampleMR's mr_steiger; the direction is valid when
    the SNP explains more of the exposure.
    """
    z_exp = 0.5 * np.log((1 + np.sqrt(r2_exp)) / (1 - np.sqrt(r2_exp)))
    z_out = 0.5 * np.log((1 + np.sqrt(r2_out)) / (1 - np.sqrt(r2_out)))

    diff = z_exp - z_out
    se_diff = np.sqrt(1 / (n_exp - 3) + 1 / (n_out - 3))

    if se_diff > 0:
        z_stat = diff / se_diff
        pval = float(2 * scipy.stats.norm.sf(abs(z_stat)))
    else:
        pval = 1.0

    direction_valid = r2_exp > r2_out

    return pval, direction_valid


def _finite(row: pd.Series, col: str) -> float:
    value = pd.to_numeric(row.get(col), errors="coerce") if col in row else np.nan
    return float(value) if pd.notna(value) else np.nan


def _steiger_for_lead(
    lead: pd.Series,
    trait_type: str,
    n_cases: int | None,
    n_controls: int | None,
    prevalence: float | None,
    sensitivity_prevalences: list[float],
    n_exp_fallback: int,
    n_out_fallback: int,
) -> dict:
    """Steiger direction of the lead instrument, the SNP the estimate rests on.

    Exposure R^2 is beta^2 x 2p(1 - p) (standardised eQTL effects). For a
    case-control outcome the outcome R^2 is on the liability scale at the
    population prevalence K (``r2_outcome_liability``), with N = cases plus
    controls; without K there is no valid scale and the test is not run.
    A quantitative outcome uses beta^2 x 2p(1 - p) and the GWAS N. The call
    is repeated at each sensitivity prevalence: ``steiger_invalid_all_k``
    when it is invalid at every K, ``steiger_k_sensitive`` when it changes.
    """
    out: dict = {
        "steiger_pval": np.nan, "steiger_valid": None,
        "r2_exposure": np.nan, "r2_outcome": np.nan,
        "steiger_invalid_all_k": None, "steiger_k_sensitive": None,
    }
    maf = _finite(lead, "maf")
    out["steiger_maf_fallback_count"] = int(np.isnan(maf))
    if np.isnan(maf):
        maf = 0.3
    geno_var = 2.0 * maf * (1.0 - maf)
    r2_exp = min(float(lead["beta_exposure"]) ** 2 * geno_var, 0.999)
    lor = float(lead["beta_outcome"])
    n_exp = _finite(lead, "n_exposure")
    n_exp = int(n_exp) if np.isfinite(n_exp) else n_exp_fallback

    if trait_type != "case_control":
        out["steiger_binary_calibration"] = "not_applicable"
        r2_out = min(lor**2 * geno_var, 0.999)
        n_out = _finite(lead, "n_outcome")
        n_out = int(n_out) if np.isfinite(n_out) else n_out_fallback
    elif not (n_cases and n_controls):
        out["steiger_binary_calibration"] = "missing_n"
        return out
    elif prevalence is None:
        out["steiger_binary_calibration"] = "skipped_no_prevalence"
        return out
    else:
        out["steiger_binary_calibration"] = "liability"
        # Without case and control frequencies the MAF stands in for the
        # population frequency.
        f_cases = _finite(lead, "fcas")
        f_controls = _finite(lead, "fcon")
        if np.isnan(f_cases) or np.isnan(f_controls):
            f_cases = f_controls = maf
        r2_out = r2_outcome_liability(lor, f_cases, f_controls, prevalence)
        n_out = int(n_cases) + int(n_controls)

    try:
        pval, valid = steiger_test(r2_exp, r2_out, n_exp, n_out)
    except (ValueError, ZeroDivisionError):
        return out
    out.update(steiger_pval=pval, steiger_valid=valid, r2_exposure=r2_exp, r2_outcome=r2_out)
    if trait_type == "case_control":
        calls = [valid] + [
            r2_exp > r2_outcome_liability(lor, f_cases, f_controls, k)
            for k in sensitivity_prevalences
        ]
        out["steiger_invalid_all_k"] = not any(calls)
        out["steiger_k_sensitive"] = len(set(calls)) > 1
    return out


# ---------------------------------------------------------------------------
# Colocalisation (native coloc.abf)
# ---------------------------------------------------------------------------


class ColocConfigurationError(RuntimeError):
    """Invalid coloc calibration configuration that should abort the run."""


def _has_valid_case_control_count(value: object) -> bool:
    """Return True for finite, positive case/control sample counts."""
    if value is None:
        return False
    try:
        numeric = float(value)
        return bool(np.isfinite(numeric) and numeric > 0 and numeric.is_integer())
    except (TypeError, ValueError):
        return False


def _validate_coloc_calibration_config(
    config: MRConfig,
    gwas_metadata: GWASMetadata,
) -> None:
    """Preflight the coloc calibration so invalid opt-in modes fail once.

    The default reported-SE path needs no case/control metadata. The opt-in
    case/control approximation is only valid for binary traits with valid
    case/control counts; otherwise it must not be downgraded to per-gene coloc
    missingness.
    """
    if getattr(config, "coloc_variance_mode", "reported_se") != "case_control_approx":
        return

    trait_type = getattr(gwas_metadata, "trait_type", "unknown")
    if trait_type != "case_control":
        logger.warning(
            "coloc_variance_mode='case_control_approx' requested for trait_type=%r; "
            "case/control variance is undefined, so coloc will use reported GWAS SE.",
            trait_type,
        )
        return

    n_cases = getattr(gwas_metadata, "n_cases", None)
    n_controls = getattr(gwas_metadata, "n_controls", None)
    if not (
        _has_valid_case_control_count(n_cases)
        and _has_valid_case_control_count(n_controls)
    ):
        raise ColocConfigurationError(
            "coloc_variance_mode='case_control_approx' requires finite positive "
            "n_cases and n_controls in the GWAS metadata. Set "
            "study.n_cases / study.n_controls, or use coloc_variance_mode='reported_se'."
        )


def _resolve_coloc_variance_inputs(
    config: MRConfig,
    trait_type: str,
    n_cases: int | None,
    n_controls: int | None,
    n_out: int,
) -> tuple[float | None, int]:
    """Decide coloc's outcome-variance inputs (s2, n2).

    - ``reported_se`` (default): return ``(None, n_out)`` so ``coloc_abf`` uses
      the GWAS BETA/SE (V2 = se2**2). Byte-stable with previous output.
    - ``case_control_approx``: only for a case/control trait with both
      ``n_cases`` and ``n_controls``; return ``(s2, n_cases+n_controls)`` where
      ``s2`` is the sample case fraction and ``n2`` is the TOTAL sample size -
      never Neff (which ``n_out`` may be via the NEFF->N alias). If the mode is
      requested but the counts are missing, fail loud rather than silently using
      the wrong variance.
    """
    if getattr(config, "coloc_variance_mode", "reported_se") != "case_control_approx":
        return None, n_out
    if trait_type != "case_control":
        # Quantitative trait: the case/control variance is undefined; use SE.
        return None, n_out
    if not (
        _has_valid_case_control_count(n_cases)
        and _has_valid_case_control_count(n_controls)
    ):
        raise ColocConfigurationError(
            "coloc_variance_mode='case_control_approx' requires finite positive "
            "n_cases and n_controls in the GWAS metadata. Set "
            "study.n_cases / study.n_controls, or use coloc_variance_mode='reported_se'."
        )
    cases = int(float(n_cases))
    controls = int(float(n_controls))
    total = cases + controls
    return cases / total, total


# coloc's prior standard deviation of a causal effect: 0.15 x sdY for a
# quantitative trait (the eQTL effects here are standardised, sdY = 1) and
# 0.2 on the log odds scale for a case-control trait.
_COLOC_PRIOR_SD = {"quant": 0.15, "cc": 0.2}


def _logdiff(x: float, y: float) -> float:
    """log(exp(x) - exp(y)), minus infinity when that is not positive."""
    m = max(x, y)
    d = np.exp(x - m) - np.exp(y - m)
    return float(m + np.log(d)) if d > 0 else -np.inf


def coloc_abf(
    beta1: np.ndarray, se1: np.ndarray,
    beta2: np.ndarray, se2: np.ndarray,
    maf: np.ndarray,
    n1: int, n2: int,
    type1: str = "quant", type2: str = "cc",
    s2: float | None = None,
    p1: float = 1e-4, p2: float = 1e-4, p12: float = 1e-5,
    prior_var1: float | None = None, prior_var2: float | None = None,
) -> dict:
    """coloc.abf (Giambartolomei et al. 2014) as coloc's R package computes it.

    Wakefield approximate Bayes factors with the prior SD of each trait's
    type; H0 enters with log weight 0 and H3 leaves out the configurations
    in which both causal variants are the same SNP (coloc's combine.abf);
    a prior probability that n SNPs would push to 1 or more is lowered to
    1 / (n + 1) (coloc's adjust_prior). All computation in log space.
    """
    n_snps = len(beta1)
    if n_snps == 0:
        return {
            "pp_h0": 1.0, "pp_h1": 0.0, "pp_h2": 0.0, "pp_h3": 0.0,
            "pp_h4": 0.0, "n_snps": 0, "snp_pp_h4": np.array([]),
        }

    z1 = beta1 / se1
    z2 = beta2 / se2

    V1 = se1**2
    if type2 == "cc" and s2 is not None:
        V2 = 1.0 / (2 * n2 * maf * (1 - maf) * s2 * (1 - s2))
    else:
        V2 = se2**2

    W1 = prior_var1 if prior_var1 is not None else _COLOC_PRIOR_SD[type1] ** 2
    W2 = prior_var2 if prior_var2 is not None else _COLOC_PRIOR_SD[type2] ** 2

    r1 = W1 / (W1 + V1)
    r2 = W2 / (W2 + V2)

    labf1 = 0.5 * np.log(1 - r1) + 0.5 * r1 * z1**2
    labf2 = 0.5 * np.log(1 - r2) + 0.5 * r2 * z2**2

    lsum1 = scipy.special.logsumexp(labf1)
    lsum2 = scipy.special.logsumexp(labf2)
    lsum12 = scipy.special.logsumexp(labf1 + labf2)

    p1, p2, p12 = (p if n_snps * p < 1 else 1.0 / (n_snps + 1) for p in (p1, p2, p12))
    lp1 = np.log(p1)
    lp2 = np.log(p2)
    lp12 = np.log(p12)

    lh0 = 0.0
    lh1 = lp1 + lsum1
    lh2 = lp2 + lsum2
    lh3 = lp1 + lp2 + _logdiff(lsum1 + lsum2, lsum12)
    lh4 = lp12 + lsum12

    all_lh = np.array([lh0, lh1, lh2, lh3, lh4])
    log_total = scipy.special.logsumexp(all_lh)
    pp = np.exp(all_lh - log_total)

    snp_log_h4 = labf1 + labf2
    snp_pp_h4 = np.exp(snp_log_h4 - scipy.special.logsumexp(snp_log_h4))

    return {
        "pp_h0": float(pp[0]),
        "pp_h1": float(pp[1]),
        "pp_h2": float(pp[2]),
        "pp_h3": float(pp[3]),
        "pp_h4": float(pp[4]),
        "n_snps": n_snps,
        "snp_pp_h4": snp_pp_h4,
    }


# ---------------------------------------------------------------------------
# Cross-source concordance
# ---------------------------------------------------------------------------


def annotate_cross_source(mr_results: pd.DataFrame) -> pd.DataFrame:
    """For each gene, compare MR results across sources.

    ``tissue_discordant`` marks both rows of a gene whose other source is
    nominally significant (P < 0.05) with the opposite sign.
    """
    if mr_results.empty:
        return mr_results

    sources = mr_results["eqtl_source"].unique()
    if len(sources) <= 1:
        mr_results["cross_source_status"] = "unavailable"
        mr_results["tissue_discordant"] = False
        return mr_results

    mr_results = mr_results.copy()
    mr_results["cross_source_status"] = "unavailable"

    for gene in mr_results["gene_ensembl_id"].unique():
        gene_mask = mr_results["gene_ensembl_id"] == gene
        gene_rows = mr_results.loc[gene_mask]

        if len(gene_rows) < 2:
            continue

        sig_rows = gene_rows.loc[gene_rows["mr_significant"]]
        if sig_rows.empty:
            mr_results.loc[gene_mask, "cross_source_status"] = "non_significant"
            continue

        primary = sig_rows.iloc[0]
        other_source = [s for s in sources if s != primary["eqtl_source"]]
        if not other_source:
            continue

        other_rows = gene_rows.loc[gene_rows["eqtl_source"] == other_source[0]]
        if other_rows.empty:
            mr_results.loc[gene_mask, "cross_source_status"] = "untestable"
            continue

        other = other_rows.iloc[0]

        if other["mr_pval"] < 0.05:
            if np.sign(primary["mr_beta"]) == np.sign(other["mr_beta"]):
                mr_results.loc[gene_mask, "cross_source_status"] = "concordant"
            else:
                mr_results.loc[gene_mask, "cross_source_status"] = "discordant"
        else:
            mr_results.loc[gene_mask, "cross_source_status"] = "non_significant"

    mr_results["tissue_discordant"] = mr_results["cross_source_status"] == "discordant"
    return mr_results


# ---------------------------------------------------------------------------
# Confidence tiering
# ---------------------------------------------------------------------------


def assign_confidence_tiers(
    mr_results: pd.DataFrame,
    require_coloc: bool = True,
    require_steiger: bool = False,
    disease_relevant_source: str | None = None,
) -> pd.DataFrame:
    """Assign confidence_tier to each gene based on MR results.

    Must be called AFTER cross_source_status is populated. A significant,
    colocalised row is ``high`` when the other source agrees and ``medium``
    otherwise. When the sources disagree in sign, the row of
    ``disease_relevant_source`` keeps ``medium`` and every other row is
    ``direction_conflict``, which drug matching skips; with no relevant
    source named, every row of such a gene is ``direction_conflict``.
    """
    if mr_results.empty:
        return mr_results

    mr_results = mr_results.copy()
    mr_results["confidence_tier"] = "low"

    for idx in mr_results.index:
        row = mr_results.loc[idx]

        if row.get("weak_instrument_excluded", False):
            continue

        if not row.get("mr_significant", False):
            continue

        if require_steiger and row.get("steiger_valid") == False and row.get("steiger_valid") is not None:  # noqa: E712
            mr_results.at[idx, "confidence_tier"] = "steiger_flagged"
            continue

        if not row.get("coloc_supported", False):
            mr_results.at[idx, "confidence_tier"] = "low"
            continue

        css = row.get("cross_source_status", "unavailable")
        if css == "concordant":
            mr_results.at[idx, "confidence_tier"] = "high"
        elif css == "discordant" and row.get("eqtl_source") != disease_relevant_source:
            mr_results.at[idx, "confidence_tier"] = "direction_conflict"
        else:
            mr_results.at[idx, "confidence_tier"] = "medium"

    return mr_results


def _lead_ld_pairs(
    leads: pd.DataFrame, bfile_full_path: Path, plink_binary: Path, r2_min: float = 0.1,
) -> set[frozenset]:
    """Pairs of lead SNPs in LD above ``r2_min`` in the clumping panel.

    ``leads`` has columns SNP and chr. PLINK computes r^2 within each
    chromosome's panel for leads up to 10 Mb apart; a chromosome whose leads
    the panel lacks contributes no pairs.
    """
    pairs: set[frozenset] = set()
    for chrom, grp in leads.groupby("chr"):
        snps = sorted(set(grp["SNP"]))
        if len(snps) < 2:
            continue
        bfile = _chromosome_bfile(bfile_full_path, int(chrom)) or bfile_full_path
        with tempfile.TemporaryDirectory(prefix="repogen_ld_") as tmp:
            extract = Path(tmp) / "leads.txt"
            extract.write_text("\n".join(snps) + "\n")
            out = Path(tmp) / "ld"
            cmd = [
                str(plink_binary), "--bfile", str(bfile), "--extract", str(extract),
                "--r2", "--ld-window", "99999", "--ld-window-kb", "10000",
                "--ld-window-r2", str(r2_min), "--out", str(out),
            ]
            if int(chrom) >= 1:
                cmd.extend(["--chr", str(int(chrom))])
            try:
                subprocess.run(cmd, check=True, capture_output=True, text=True)
            except subprocess.CalledProcessError as e:
                text = ((e.stdout or "") + (e.stderr or "")).lower()
                if "no variants remaining" in text or "0 variants remaining" in text:
                    continue
                raise RuntimeError(
                    f"PLINK LD between lead instruments failed (returncode={e.returncode}): "
                    f"{(e.stderr or '')[:500]}"
                ) from e
            ld_path = Path(f"{out}.ld")
            if not ld_path.exists():
                continue
            ld = pd.read_csv(ld_path, sep=r"\s+")
            for a, b, r2 in zip(ld["SNP_A"], ld["SNP_B"], ld["R2"]):
                if r2 > r2_min:
                    pairs.add(frozenset((a, b)))
    return pairs


def annotate_loci(
    mr_results: pd.DataFrame, bfile_full_path: Path, plink_binary: Path,
) -> pd.DataFrame:
    """List, for each colocalised gene, the other colocalised genes at its locus.

    Genes whose lead instruments are the same SNP or in LD (r^2 > 0.1 in the
    clumping panel) share a locus, where colocalisation cannot tell which of
    them carries the signal; which one is causal is not decided here. The
    names go in ``locus_colocalised_genes`` (semicolon-separated, empty when
    the gene is alone); rows that do not colocalise get none.
    """
    mr_results = mr_results.copy()
    mr_results["locus_colocalised_genes"] = None
    if "lead_instrument_snp" not in mr_results.columns:
        return mr_results
    col = mr_results.loc[
        (mr_results["coloc_status"] == "colocalised") & mr_results["lead_instrument_snp"].notna()
    ]
    if col.empty:
        return mr_results

    snp = col["lead_instrument_snp"].astype(str)
    leads = pd.DataFrame({"SNP": snp, "chr": pd.to_numeric(col["gene_chr"], errors="coerce")})
    leads = leads.dropna().drop_duplicates()
    parent = {x: x for x in snp}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for pair in _lead_ld_pairs(leads, bfile_full_path, plink_binary):
        a, b = tuple(pair)
        if a in parent and b in parent:
            parent[find(a)] = find(b)

    symbol = col["gene_symbol"].where(col["gene_symbol"].fillna("").astype(str) != "", col["gene_ensembl_id"])
    locus = snp.map(find)
    for idx in col.index:
        same = (locus == locus[idx]) & (col["gene_ensembl_id"] != col.at[idx, "gene_ensembl_id"])
        mr_results.at[idx, "locus_colocalised_genes"] = ";".join(sorted(set(symbol[same].astype(str))))
    return mr_results


# ---------------------------------------------------------------------------
# Directional drug matching
# ---------------------------------------------------------------------------


def _ensembl_no_version(value: object) -> str:
    """Strip an Ensembl version suffix (``ENSG...3`` -> ``ENSG...``)."""
    s = str(value) if value is not None else ""
    return s.split(".", 1)[0]


def _has_text(value: object) -> bool:
    """Null-safe non-empty-text check.

    Handles ``pd.NA`` (which raises on ``bool()``), ``np.nan``, ``None`` and ``""``.
    The drug loader emits ``pd.NA`` for ``mechanism_of_action`` / ``interaction_type``
    on affinity-only records, so scalar truthiness must never be taken directly.
    """
    try:
        if not bool(pd.notna(value)):
            return False
    except (TypeError, ValueError):
        return False
    return str(value).strip() != ""


def _resolve_drug_matches_by_id(
    gene_result: pd.Series,
    drug_targets: pd.DataFrame,
    config: MRDrugMatchConfig,
) -> tuple[pd.DataFrame, str]:
    """Resolve a gene's drug-target rows using the configured ID-join strategy.

    Returns ``(matches, match_via)``. ``match_via`` is one of
    ``ensembl`` / ``entrez`` / ``uniprot`` / ``symbol`` / ``""`` (no match).

    - ``legacy`` mode reproduces the previous behaviour: exact Ensembl, then a loose
      ``gene_symbol`` fallback (when ``allow_symbol_fallback``).
    - ``strict`` mode uses an exact-ID hierarchy - Ensembl (version-stripped) ->
      Entrez -> UniProt -> unambiguous symbol - and never merges distinct Ensembl
      IDs that merely share a symbol.
    """
    gene_ens = gene_result.get("gene_ensembl_id", "") or ""
    gene_sym = gene_result.get("gene_symbol", "") or ""

    if config.match_mode == "legacy":
        matches = drug_targets.loc[drug_targets["gene_ensembl_id"] == gene_ens]
        if not matches.empty:
            return matches, "ensembl"
        if config.allow_symbol_fallback and gene_sym:
            matches = drug_targets.loc[drug_targets["gene_symbol"] == gene_sym]
            if not matches.empty:
                return matches, "symbol"
        return matches, ""

    # --- strict mode: exact-ID hierarchy ---
    if "_ens_norm" in drug_targets.columns:
        ens_norm = drug_targets["_ens_norm"]
    else:
        ens_norm = drug_targets["gene_ensembl_id"].map(_ensembl_no_version)

    ens_key = _ensembl_no_version(gene_ens)
    if ens_key:
        matches = drug_targets.loc[ens_norm == ens_key]
        if not matches.empty:
            return matches, "ensembl"

    def _same_gene(rows: pd.DataFrame) -> pd.DataFrame:
        # An Entrez or UniProt ID can be shared with another gene (RPS17L has
        # RPS17's Entrez ID); rows annotated to a different Ensembl gene are
        # that gene, and rows with no Ensembl ID cannot say otherwise.
        row_ens = ens_norm.loc[rows.index]
        return rows.loc[~row_ens.str.startswith("ENS") | (row_ens == ens_key)]

    entrez = gene_result.get("gene_entrez_id")
    if entrez is not None and not (isinstance(entrez, float) and np.isnan(entrez)) and "gene_entrez_id" in drug_targets.columns:
        dt_entrez = pd.to_numeric(drug_targets["gene_entrez_id"], errors="coerce")
        matches = _same_gene(drug_targets.loc[dt_entrez == pd.to_numeric(entrez, errors="coerce")])
        if not matches.empty:
            return matches, "entrez"

    uniprot = gene_result.get("gene_uniprot_id")
    if uniprot and "gene_uniprot_id" in drug_targets.columns:
        uniprot_rows = drug_targets.loc[drug_targets["gene_uniprot_id"].astype(str) == str(uniprot)]
        matches = _same_gene(uniprot_rows)
        if not matches.empty:
            return matches, "uniprot"

    if config.allow_symbol_fallback and gene_sym:
        sym_matches = drug_targets.loc[drug_targets["gene_symbol"] == gene_sym]
        if not sym_matches.empty:
            # Accept a symbol match only when it maps to a single Ensembl gene,
            # so distinct paralogs (e.g. C4A/C4B) are never merged by shared symbol.
            sym_ens = ens_norm.loc[sym_matches.index] if "_ens_norm" in drug_targets.columns else sym_matches["gene_ensembl_id"].map(_ensembl_no_version)
            if sym_ens.nunique(dropna=True) <= 1:
                return sym_matches, "symbol"

    return drug_targets.iloc[0:0], ""


def _is_true(value: object) -> bool:
    return isinstance(value, (bool, np.bool_)) and bool(value)


def _match_status(gene_result: pd.Series, concordant: bool | None, confidence: object) -> str:
    """Where one gene-drug match stands, for a drug table without routes.

    The 2.0.0 rule, kept for tables written before the route columns
    (records 042, 045): ``candidate`` when the drug acts against the
    genetic risk on interaction evidence the loader rates medium or high.
    Otherwise, in this order: ``mhc_region``, ``low_evidence``, ``binder``,
    ``predicted_adverse``, ``steiger_invalid``.
    """
    if _is_true(gene_result.get("mhc_flag")):
        return "mhc_region"
    if confidence not in CANDIDATE_EVIDENCE:
        return "low_evidence"
    if concordant is None:
        return "binder"
    if not concordant:
        return "predicted_adverse"
    if _is_true(gene_result.get("steiger_invalid_all_k")):
        return "steiger_invalid"
    return "candidate"


def _route_match_status(gene_result: pd.Series, direction: str, sufficient: bool,
                        off_site: bool = False) -> tuple[str, bool | None]:
    """Status of one match from its evidence and direction (records 041 to 044).

    In this order: ``mhc_region`` (the gene lies in the MHC), ``off_site``
    (a complex member outside the drug's curated binding site),
    ``low_evidence`` (no evidence that may carry a candidate: a claim that
    asserts no drug-target interaction, a DGIdb target claim on a drug
    below the phase floor or without a ChEMBL ID, a binding claim without
    a potency), ``binder`` (no direction), ``predicted_adverse`` (the drug
    acts with the risk), ``steiger_invalid``, ``candidate``. Returns the
    status and whether the direction opposes the risk.
    """
    beta = gene_result.get("mr_beta")
    concordant = None
    if direction in ("negative", "positive") and beta is not None and beta != 0:
        concordant = bool((direction == "negative") == (beta > 0))
    if _is_true(gene_result.get("mhc_flag")):
        return "mhc_region", concordant
    if off_site:
        return "off_site", None
    if not sufficient:
        return "low_evidence", concordant
    if concordant is None:
        return "binder", None
    if not concordant:
        return "predicted_adverse", concordant
    if _is_true(gene_result.get("steiger_invalid_all_k")):
        return "steiger_invalid", concordant
    return "candidate", concordant


# A gene's verdict is set by the first of its matches' statuses in this order.
_VERDICT_BY_STATUS = (
    ("candidate", "candidate"),
    ("steiger_invalid", "steiger_invalid"),
    ("predicted_adverse", "predicted_adverse_only"),
    ("binder", "binder_only"),
    ("low_evidence", "low_evidence_only"),
    ("off_site", "off_site_only"),
    ("mhc_region", "mhc_region"),
)

# Lists in the match table (record 042): ``main`` holds calls on curated
# single-protein and nucleic-acid mechanisms and on typed claims of DGIdb
# drug-target sources; ``binder`` binding without a known direction above the
# family floor; ``second`` calls through members of complexes and families and
# directed binders (record 043); ``listed`` everything that cannot carry a call.
MATCH_LISTS: tuple[str, ...] = ("main", "binder", "second", "listed")
_LIST_RANK = {name: i for i, name in enumerate(MATCH_LISTS)}


def _drug_match_rank_keys(config: MRDrugMatchConfig) -> tuple[list[str], list[bool]]:
    """Sort keys for within-gene drug ranking, per direction_policy."""
    if config.direction_policy == "prefer_inferable":
        return (
            ["_list_rank", "direction_inferable", "has_mechanism_text", "max_phase", "pchembl_value"],
            [True, False, False, False, False],
        )
    # 'all' and 'inferable_only' rank by evidence quality (no direction preference).
    return (
        ["_list_rank", "has_mechanism_text", "max_phase", "pchembl_value"],
        [True, False, False, False],
    )


def _text_or(value: object, default: str) -> str:
    return str(value) if _has_text(value) else default


def _route_evidence(row, config: MRDrugMatchConfig, chembl_info: ChemblDrugInfo | None) -> dict | None:
    """Evidence class, direction and list of one drug-table row (records 042 to 044, 047).

    Returns None for a binder below its potency floor, which is not
    reported (record 042).
    """
    route = _text_or(getattr(row, "target_route", None), "none")
    claims = parse_dgidb_claims(getattr(row, "dgidb_sources", None))
    target_types = [t for s, t in claims if s in DGIDB_TARGET_SOURCES]
    has_target_claim = any(s in DGIDB_TARGET_SOURCES for s, _ in claims)
    has_binding_claim = any(s in DGIDB_BINDING_SOURCES for s, _ in claims)
    source = str(getattr(row, "source", "") or "")
    pch = pd.to_numeric(getattr(row, "pchembl_value", None), errors="coerce")
    drug_id = str(getattr(row, "drug_chembl_id", "") or "")
    action_classes = chembl_info.action_classes if chembl_info is not None else None

    if route == "off_site":
        return {"evidence_class": "curated_mechanism", "drug_direction": "none",
                "direction_source": "none", "match_list": "listed", "sufficient": True,
                "off_site": True}
    if route in MAIN_LIST_ROUTES or route in MEMBER_ROUTES:
        direction = _text_or(getattr(row, "mechanism_direction", None), "none")
        return {"evidence_class": "curated_mechanism", "drug_direction": direction,
                "direction_source": "mechanism" if direction != "none" else "none",
                "match_list": "main" if route in MAIN_LIST_ROUTES else "second",
                "sufficient": True, "off_site": False}
    if has_target_claim:
        direction = dgidb_direction(target_types, action_classes)
        phase = chembl_info.phase.get(drug_id) if chembl_info is not None else None
        sufficient = (
            drug_id.startswith("CHEMBL") and phase is not None and not np.isnan(phase)
            and (config.min_phase is None or phase >= config.min_phase)
        )
        known = phase is not None and not np.isnan(phase)
        return {"evidence_class": "dgidb_target", "drug_direction": direction,
                "direction_source": "dgidb" if direction != "none" else "none",
                "match_list": "main", "sufficient": bool(sufficient), "off_site": False,
                "phase": phase if known else None}
    if pd.notna(pch) and ("chembl" in source or "pdsp" in source):
        uniprot = getattr(row, "gene_uniprot_id", None)
        if config.binder_floor == "family":
            floor = chembl_info.floor_for(uniprot) if chembl_info is not None else FAMILY_FLOORS["other"]
        else:
            floor = config.binder_floor
        if floor is not None and pch < floor:
            return None
        direction, direction_source, match_list = "none", "none", "binder"
        if chembl_info is not None and config.binder_direction_classes:
            hit = chembl_info.binder_directions.get((drug_id, str(uniprot)), {})
            for cls in BINDER_DIRECTION_CLASSES:
                if cls in config.binder_direction_classes and hit.get(cls, "none") != "none":
                    direction_source, direction, match_list = cls, hit[cls], "second"
                    break
        return {"evidence_class": "binding", "drug_direction": direction,
                "direction_source": direction_source, "match_list": match_list,
                "sufficient": True, "off_site": False}
    if has_binding_claim:
        return {"evidence_class": "binding", "drug_direction": "none", "direction_source": "none",
                "match_list": "listed", "sufficient": False, "off_site": False}
    return {"evidence_class": "non_target", "drug_direction": "none", "direction_source": "none",
            "match_list": "listed", "sufficient": False, "off_site": False}


def _build_drug_match_records(
    gene_result: pd.Series,
    raw_matches: pd.DataFrame,
    match_via: str,
    config: MRDrugMatchConfig,
    chembl_info: ChemblDrugInfo | None = None,
) -> pd.DataFrame:
    """Apply drug-match filters and build the per-(gene, drug) record frame.

    With a drug table that carries routes (``target_route``), each row's
    evidence class, direction and list follow records 042 to 044 and 047
    (:func:`_route_evidence`); a table without them is judged by the 2.0.0
    rule (:func:`_match_status`). Both give the columns ``match_list``,
    ``target_route``, ``drug_direction``, ``evidence_class`` and
    ``direction_source`` besides the provenance and ranking columns.
    """
    if raw_matches.empty:
        return pd.DataFrame()

    # require_druggable: gate on the gene's druggable_tier annotation.
    # Null-safe: druggable_tier may be pd.NA / NaN / None / "" for non-druggable genes.
    if config.require_druggable and not _has_text(gene_result.get("druggable_tier")):
        return pd.DataFrame()

    m = raw_matches
    routed = "target_route" in m.columns

    # min_phase filter (with scope), mirroring Branch A semantics (max_phase >= x).
    if config.min_phase is not None and "max_phase" in m.columns:
        max_phase_num = pd.to_numeric(m["max_phase"], errors="coerce").fillna(0)
        if config.phase_filter_scope == "chembl_only" and "source" in m.columns:
            # Token/contains check (mirrors Branch A drug_enrichment): the loader
            # merges provenance into compound strings like "chembl,dgidb", so a
            # ChEMBL-sourced drug must still be subject to the phase filter.
            is_chembl = m["source"].astype(str).str.contains("chembl", case=False, na=False)
            keep = (~is_chembl) | (max_phase_num >= config.min_phase)
        else:
            keep = max_phase_num >= config.min_phase
        m = m.loc[keep]

    # min_pchembl filter (null-pchembl rows retained).
    if config.min_pchembl is not None and "pchembl_value" in m.columns:
        pch = pd.to_numeric(m["pchembl_value"], errors="coerce")
        m = m.loc[pch.isna() | (pch >= config.min_pchembl)]

    # direction_policy: drop direction-ambiguous rows when 'inferable_only'.
    if config.direction_policy == "inferable_only" and not m.empty and not routed:
        itypes = m["interaction_type"] if "interaction_type" in m.columns else pd.Series("other", index=m.index)
        m = m.loc[itypes.isin(INFERABLE_TYPES)]

    if m.empty:
        return pd.DataFrame()

    mr_beta = gene_result["mr_beta"]

    records = []
    for row in m.itertuples(index=False):
        itype = getattr(row, "interaction_type", "other")
        confidence = getattr(row, "confidence", None)
        max_phase = getattr(row, "max_phase", 0)
        if routed:
            ev = _route_evidence(row, config, chembl_info)
            if ev is None:
                continue
            # A DGIdb target claim is judged on ChEMBL's molecule record (record
            # 044), so the row shows that phase, not the table's.
            if ev.get("phase") is not None:
                max_phase = ev["phase"]
            status, concordant = _route_match_status(
                gene_result, ev["drug_direction"], ev["sufficient"], ev["off_site"],
            )
            direction = ev["drug_direction"]
            route = _text_or(getattr(row, "target_route", None), "none")
            extra = {k: ev[k] for k in ("match_list", "evidence_class", "direction_source")}
        else:
            # A risk-raising gene (positive estimate) wants a drug that lowers its
            # activity or expression; a protective one, a drug that raises it.
            if itype not in INFERABLE_TYPES or mr_beta == 0:
                concordant = None
            elif itype in DOWNREGULATING_TYPES:
                concordant = bool(mr_beta > 0)
            else:
                concordant = bool(mr_beta < 0)
            status = _match_status(gene_result, concordant, confidence)
            direction = ("negative" if itype in DOWNREGULATING_TYPES
                         else "positive" if itype in UPREGULATING_TYPES else "none")
            route = "none"
            extra = {"match_list": "main", "evidence_class": "unclassified",
                     "direction_source": "interaction_type" if direction != "none" else "none"}
        inferable = direction != "none"

        moa = getattr(row, "mechanism_of_action", None)
        # Null-safe: the drug loader emits pd.NA for affinity-only records, and
        # bool(pd.NA) raises TypeError - never take scalar truthiness directly.
        has_moa = _has_text(moa)
        claims = parse_dgidb_claims(getattr(row, "dgidb_sources", None))

        records.append({
            "gene_ensembl_id": gene_result.get("gene_ensembl_id", ""),
            "gene_symbol": gene_result.get("gene_symbol", ""),
            "gene_entrez_id": gene_result.get("gene_entrez_id"),
            "gene_uniprot_id": gene_result.get("gene_uniprot_id"),
            "eqtl_source": gene_result["eqtl_source"],
            "mr_beta": mr_beta,
            "mr_pval": gene_result["mr_pval"],
            "pp_h4": gene_result.get("pp_h4"),
            "confidence_tier": gene_result.get("confidence_tier", "low"),
            "drug_chembl_id": getattr(row, "drug_chembl_id", ""),
            "drug_name": getattr(row, "drug_name", ""),
            "drug_inchikey": getattr(row, "drug_inchikey", None),
            "interaction_type": itype,
            "direction_concordant": concordant,
            "interaction_direction_ambiguous": not inferable,
            "pchembl_value": getattr(row, "pchembl_value", None),
            "max_phase": max_phase,
            "atc_codes": getattr(row, "atc_codes", None),
            # --- additive provenance / ranking ---
            "action_type": getattr(row, "action_type", None),
            "mechanism_of_action": moa if has_moa else None,
            "has_mechanism_text": has_moa,
            "direction_inferable": inferable,
            "drug_target_source": getattr(row, "source", None),
            "drug_target_confidence": confidence,
            "match_via": match_via or None,
            "match_status": status,
            # --- routes, evidence and lists (records 042 to 044, 047) ---
            "match_list": extra["match_list"],
            "target_route": route,
            "drug_direction": direction,
            "evidence_class": extra["evidence_class"],
            "direction_source": extra["direction_source"],
            "mechanism_action": getattr(row, "mechanism_action", None) if routed else None,
            "dgidb_sources": "; ".join(f"{s}:{t}" for s, t in claims) if claims else None,
            "locus_colocalised_genes": gene_result.get("locus_colocalised_genes"),
            "drug_match_rank": None,
        })

    if not records:
        return pd.DataFrame()
    df = pd.DataFrame(records)

    # Within-gene rank (1 = best): the main list first, then by direction_policy;
    # does not reorder rows.
    df["_list_rank"] = df["match_list"].map(_LIST_RANK)
    sort_by, ascending = _drug_match_rank_keys(config)
    keep = [i for i, c in enumerate(sort_by) if c in df.columns]
    if keep:
        order = df.sort_values(
            by=[sort_by[i] for i in keep], ascending=[ascending[i] for i in keep],
            kind="mergesort", na_position="last",
        ).index
        rank_lookup = {idx: i + 1 for i, idx in enumerate(order)}
        df["drug_match_rank"] = df.index.map(rank_lookup)
    return df.drop(columns=["_list_rank"])


def match_drugs_to_mr_gene(
    gene_result: pd.Series,
    drug_targets: pd.DataFrame,
    config: MRDrugMatchConfig | None = None,
    chembl_info: ChemblDrugInfo | None = None,
) -> pd.DataFrame:
    """Match a single MR-significant gene to drugs from DrugTargetRecord.

    ``config`` controls the ID-join strategy and phase/potency/direction filters.
    When ``None`` (default), a default :class:`MRDrugMatchConfig` is used.
    """
    if config is None:
        config = MRDrugMatchConfig()
    raw, via = _resolve_drug_matches_by_id(gene_result, drug_targets, config)
    return _build_drug_match_records(gene_result, raw, via, config, chembl_info)


def _summarise_gene_verdict(
    gene_result: pd.Series,
    raw_count: int,
    matches: pd.DataFrame,
    config: MRDrugMatchConfig,
) -> dict:
    """Build one per-gene drug-actionability verdict row.

    Emitted for every drug-match-eligible gene, including those with no passing
    drug, so absence of an actionable drug is a recorded result. The verdict
    reads every list but the second; ``second_list_status`` gives the second
    list's (record 042).
    """
    second = pd.DataFrame()
    if matches is not None and not matches.empty and "match_list" in matches.columns:
        second = matches.loc[matches["match_list"] == "second"]
        matches = matches.loc[matches["match_list"] != "second"]
    n_filtered = 0 if matches is None or matches.empty else len(matches)
    if n_filtered and "direction_inferable" in matches.columns:
        n_inferable = int(matches["direction_inferable"].fillna(False).astype(bool).sum())
    else:
        n_inferable = 0
    if n_filtered and "direction_concordant" in matches.columns:
        n_concordant = int((matches["direction_concordant"] == True).sum())  # noqa: E712
    else:
        n_concordant = 0

    has_status = n_filtered and "match_status" in matches.columns
    statuses = set(matches["match_status"]) if has_status else set()
    if raw_count == 0:
        status = "no_drug_record"
    elif n_filtered == 0:
        status = "no_filtered_match"
    else:
        status = next((v for s, v in _VERDICT_BY_STATUS if s in statuses), "binder_only")
    second_statuses = set(second["match_status"]) if not second.empty else set()
    second_status = next((v for s, v in _VERDICT_BY_STATUS if s in second_statuses), None)

    best = None
    if n_filtered:
        if "drug_match_rank" in matches.columns and matches["drug_match_rank"].notna().any():
            best = matches.sort_values("drug_match_rank", kind="mergesort").iloc[0]
        else:
            best = matches.iloc[0]

    def _best(col: str):
        if best is None or col not in matches.columns:
            return None
        val = best[col]
        if isinstance(val, float) and np.isnan(val):
            return None
        return val

    return {
        "gene_ensembl_id": gene_result.get("gene_ensembl_id", ""),
        "gene_symbol": gene_result.get("gene_symbol", ""),
        "gene_entrez_id": gene_result.get("gene_entrez_id"),
        "gene_uniprot_id": gene_result.get("gene_uniprot_id"),
        "eqtl_source": gene_result["eqtl_source"],
        "mr_beta": gene_result.get("mr_beta"),
        "mr_pval": gene_result.get("mr_pval"),
        "pp_h4": gene_result.get("pp_h4"),
        "confidence_tier": gene_result.get("confidence_tier", "low"),
        "verdict_status": status,
        "second_list_status": second_status,
        "n_drug_records_raw": int(raw_count),
        "n_filtered_matches": int(n_filtered),
        "n_direction_inferable": n_inferable,
        "n_direction_concordant": n_concordant,
        "n_candidates": int((matches["match_status"] == "candidate").sum()) if has_status else 0,
        "n_second_list_candidates": (
            int((second["match_status"] == "candidate").sum()) if not second.empty else 0
        ),
        "best_max_phase": _best("max_phase"),
        "best_pchembl": _best("pchembl_value"),
        "best_match_via": _best("match_via"),
        "best_drug_chembl_id": _best("drug_chembl_id"),
        "best_drug_name": _best("drug_name"),
        "druggable_tier": gene_result.get("druggable_tier"),
        "locus_colocalised_genes": gene_result.get("locus_colocalised_genes"),
    }


def prepare_drug_table(
    drug_targets: pd.DataFrame,
    routes: pd.DataFrame | None,
    config: MRDrugMatchConfig,
) -> pd.DataFrame:
    """The rows Branch C matches: the drug table and, when given, the curated
    mechanism pairs it lacks (``drug_targets_routes.parquet``, record 042)."""
    table = drug_targets
    if routes is not None and not routes.empty and "target_route" in drug_targets.columns:
        table = pd.concat([drug_targets, routes[[c for c in routes.columns if c in drug_targets.columns]]],
                          ignore_index=True)
    elif routes is not None and not routes.empty:
        logger.warning("Drug table has no route columns; the curated pairs it lacks are not matched")
    if "target_route" not in table.columns:
        logger.warning("Drug table predates the route columns (records 042, 045); "
                       "matches are judged by the 2.0.0 rule")
    if config.match_mode == "strict" and "gene_ensembl_id" in table.columns:
        table = table.copy()
        table["_ens_norm"] = table["gene_ensembl_id"].map(_ensembl_no_version)
    return table


def match_drugs_for_eligible(
    eligible: pd.DataFrame,
    drug_targets: pd.DataFrame,
    config: MRDrugMatchConfig,
    routes: pd.DataFrame | None = None,
    chembl_info: ChemblDrugInfo | None = None,
    return_verdicts: bool = False,
):
    """Match every eligible MR row to drugs, as the pipeline does.

    Returns the ``mr_drug_matches`` table (and, with ``return_verdicts``,
    the per-gene verdicts too), sorted canonically. Re-running it on stored
    MR rows reproduces a run's matches.
    """
    table = prepare_drug_table(drug_targets, routes, config)
    records: list[pd.DataFrame] = []
    verdicts: list[dict] = []
    for idx in eligible.index:
        gene_row = eligible.loc[idx]
        raw, via = _resolve_drug_matches_by_id(gene_row, table, config)
        matches = _build_drug_match_records(gene_row, raw, via, config, chembl_info)
        if not matches.empty:
            records.append(matches)
        verdicts.append(_summarise_gene_verdict(gene_row, len(raw), matches, config))
    out = pd.concat(records, ignore_index=True) if records else pd.DataFrame()
    if not out.empty:
        out = out.sort_values(["eqtl_source", "gene_ensembl_id", "drug_chembl_id"],
                              kind="mergesort", ignore_index=True)
    if not return_verdicts:
        return out
    v = pd.DataFrame(verdicts) if verdicts else pd.DataFrame()
    if not v.empty:
        v = v.sort_values(["eqtl_source", "gene_ensembl_id"], kind="mergesort", ignore_index=True)
    return out, v


def summarise_drug_compounds(matches: pd.DataFrame) -> pd.DataFrame:
    """One row per drug and list across its eligible genes (record 046).

    ``compound_summary``: ``beneficial`` (candidate calls only),
    ``adverse`` (predicted-adverse calls only), ``mixed`` (both) or
    ``undirected`` (neither).
    """
    cols = ["drug_chembl_id", "drug_name", "match_list", "n_genes", "genes",
            "n_candidate", "n_predicted_adverse", "compound_summary"]
    if matches is None or matches.empty or "match_list" not in matches.columns:
        return pd.DataFrame(columns=cols)
    m = matches.loc[matches["match_list"].isin(["main", "second"])]
    rows = []
    for (drug, lst), g in m.groupby(["drug_chembl_id", "match_list"], sort=True):
        cand = int((g["match_status"] == "candidate").sum())
        adv = int((g["match_status"] == "predicted_adverse").sum())
        summary = ("mixed" if cand and adv else "beneficial" if cand else
                   "adverse" if adv else "undirected")
        genes = sorted(set(g["gene_symbol"].astype(str) + " (" + g["eqtl_source"].astype(str) + ")"))
        rows.append({"drug_chembl_id": drug, "drug_name": str(g["drug_name"].iloc[0]),
                     "match_list": lst, "n_genes": g["gene_ensembl_id"].nunique(),
                     "genes": "; ".join(genes), "n_candidate": cand,
                     "n_predicted_adverse": adv, "compound_summary": summary})
    return pd.DataFrame(rows, columns=cols)


CALIBRATION_SEED = 20261027
CALIBRATION_PERMUTATIONS = 10_000


def _instrument_bins(n: pd.Series) -> pd.Series:
    return pd.cut(pd.to_numeric(n, errors="coerce").fillna(1), [0, 1, 2, 5, np.inf],
                  labels=["1", "2", "3-5", "6+"], right=True)


def drug_layer_calibration(
    mr_results: pd.DataFrame,
    eligible: pd.DataFrame,
    table: pd.DataFrame,
    matches: pd.DataFrame,
    min_phase: int | None = 1,
    seed: int = CALIBRATION_SEED,
    n_perm: int = CALIBRATION_PERMUTATIONS,
) -> dict:
    """Record 048's reported statistics (a) and (b); (c) is computed in the audit.

    (a) Per eQTL source, the share of eligible genes a drug of max_phase >=
    ``min_phase`` reaches by a main-list route, against random sets of the
    source's tested genes with the same counts in instrument bins (1, 2, 3 to
    5, 6 or more); one-sided P = (1 + draws at least as extreme) / (n + 1).
    (b) Main-list directed calls by distinct drug-gene pair, candidate
    against predicted adverse, with a two-sided binomial P against one half.
    """
    out: dict = {"seed": seed, "n_permutations": n_perm, "drugged_share": [], "directed_calls": {}}
    if "target_route" in table.columns:
        t = table.loc[table["target_route"].isin(MAIN_LIST_ROUTES)]
        if min_phase is not None:
            t = t.loc[pd.to_numeric(t["max_phase"], errors="coerce").fillna(0) >= min_phase]
        drugged = set(t["gene_ensembl_id"].map(_ensembl_no_version))
        rng = np.random.default_rng(seed)
        finite = mr_results.loc[np.isfinite(pd.to_numeric(mr_results["mr_pval"], errors="coerce"))]
        for src, tested in finite.groupby("eqtl_source", sort=True):
            tested = tested.assign(_ens=tested["gene_ensembl_id"].map(_ensembl_no_version),
                                   _bin=_instrument_bins(tested.get("n_instruments", pd.Series(1, index=tested.index))))
            e_ids = set(eligible.loc[eligible["eqtl_source"] == src, "gene_ensembl_id"])
            e = tested.loc[tested["gene_ensembl_id"].isin(e_ids)]
            if e.empty:
                continue
            obs = float(e["_ens"].isin(drugged).mean())
            null = np.zeros(n_perm)
            for b, k in e["_bin"].value_counts().items():
                if k == 0:
                    continue
                pool = tested.loc[tested["_bin"] == b, "_ens"].isin(drugged).to_numpy()
                null += np.array([rng.choice(pool, size=k, replace=False).sum() for _ in range(n_perm)])
            null /= len(e)
            out["drugged_share"].append({
                "eqtl_source": str(src), "n_eligible": int(len(e)), "share": obs,
                "null_mean": float(null.mean()),
                "p_one_sided": (1 + int((null >= obs).sum())) / (n_perm + 1),
            })
    if matches is not None and not matches.empty and "match_list" in matches.columns:
        main = matches.loc[matches["match_list"] == "main"].drop_duplicates(
            ["drug_chembl_id", "gene_ensembl_id", "match_status"])
        c = int((main["match_status"] == "candidate").sum())
        a = int((main["match_status"] == "predicted_adverse").sum())
        out["directed_calls"] = {
            "candidate_pairs": c, "predicted_adverse_pairs": a,
            "binomial_p_two_sided": (float(scipy.stats.binomtest(c, c + a, 0.5).pvalue)
                                     if c + a else None),
        }
    return out


def _bh_fdr_finite(pvals: pd.Series) -> pd.Series:
    """Benjamini-Hochberg q-values over finite p-values only.

    ``multipletests`` propagates NaN into every q-value, so a single
    non-finite p-value would spoil the whole group. We mask non-finite
    values, apply BH to the valid subset, and leave the rest NaN. Mirrors
    ``negative_correlation._bh_fdr_per_group``.
    """
    arr = pd.to_numeric(pvals, errors="coerce").to_numpy(dtype=float)
    out = pd.Series(np.nan, index=pvals.index, dtype=float)
    valid = np.isfinite(arr)
    if not valid.any():
        return out
    _, q_valid, _, _ = multipletests(arr[valid], method="fdr_bh")
    out.iloc[np.flatnonzero(valid)] = q_valid
    return out


def _apply_tested_bonferroni(rows: list[dict], alpha: float = 0.05) -> tuple[int, float]:
    """Bonferroni over the genes of one source that produced a P value.

    PGC3's SMR corrected for "the number of genes with significant eQTLs
    tested"; a gene without an instrument or a result is not a test. Sets
    each row's threshold and call and returns (tests, threshold).
    """
    n_tested = sum(1 for r in rows if np.isfinite(r.get("mr_pval", np.nan)))
    threshold = alpha / n_tested if n_tested else alpha
    for r in rows:
        r["bonferroni_threshold"] = threshold
        r["mr_significant"] = bool(r.get("mr_pval", np.nan) < threshold)
    return n_tested, threshold


def _annotate_fdr_track(
    mr_results: pd.DataFrame,
    *,
    fdr_alpha: float = 0.05,
) -> pd.DataFrame:
    """Per-source BH-FDR over finite MR P values, reported beside the
    Bonferroni call (``mr_fdr_bh_q``, ``mr_significant_fdr_bh``).

    The primary call ``mr_significant`` is never touched. Rows with a
    non-finite ``mr_pval`` get NaN q and False.
    """
    if mr_results.empty or "mr_pval" not in mr_results.columns:
        mr_results["mr_fdr_bh_q"] = np.nan
        mr_results["mr_significant_fdr_bh"] = False
        return mr_results

    q = pd.Series(np.nan, index=mr_results.index, dtype=float)
    for _source, grp in mr_results.groupby("eqtl_source", sort=False):
        q.loc[grp.index] = _bh_fdr_finite(grp["mr_pval"])

    mr_results["mr_fdr_bh_q"] = q
    mr_results["mr_significant_fdr_bh"] = (q < fdr_alpha).fillna(False)
    return mr_results


# Genome build each eQTL source reports positions on (eQTLGen GRCh37,
# MetaBrain GRCh38). Used to allow a chr:pos join with the GWAS only on the
# same build, and by the approximate, opt-in MHC coordinate fallback; the
# Ensembl-membership MHC flag needs no build.
_EQTL_SOURCE_BUILD = {"eqtlgen": "GRCh37", "metabrain": "GRCh38", "gtex": "GRCh38"}


def _annotate_mhc_flag(
    mr_results: pd.DataFrame,
    config: MRConfig,
    reference_config: ReferenceConfig,
    gene_id_converter,
) -> tuple[pd.DataFrame, dict]:
    """Additive MHC-region flag on ``mr_results``.

    Primary path: build-invariant Ensembl-ID membership using the shared Branch B
    annotation machinery (``repogen.data.mhc_annotation``). No gene coordinates
    required, so it is immune to the eQTL-loader's unreliable min-SNP-position
    gene anchor. When the annotation cannot be loaded:

      - ``allow_mhc_coordinate_fallback=False`` (default) -> fail loud;
      - ``allow_mhc_coordinate_fallback=True`` -> approximate per-source
        coordinate flag from ``gene_chr``/``gene_start`` (clearly labelled).

    Primary ``mr_results``/``mr_significant``/coloc/drug matching are untouched;
    this only adds ``mhc_flag`` + ``mhc_flag_method``. Returns (df, metadata).
    """
    mhc_cfg = config.mhc_sensitivity
    meta: dict = {"enabled": bool(mhc_cfg.enabled)}
    if not mhc_cfg.enabled:
        return mr_results, meta

    allow_coord = mhc_cfg.allow_mhc_coordinate_fallback
    annotation, ann_meta = load_mhc_gene_annotation(
        reference_config, gene_id_converter,
        require_mhc_annotation=not allow_coord,
    )
    meta.update(ann_meta)

    if annotation is not None and not annotation.empty:
        mr_results = add_mhc_flag(mr_results, annotation, build="GRCh38")
        mr_results["mhc_flag_method"] = "ensembl_membership"
        meta["mhc_flag_method"] = "ensembl_membership"
        meta["n_mhc_flagged"] = int(mr_results["mhc_flag"].sum())
        return mr_results, meta

    # No canonical annotation. With fail-loud default we would already have
    # raised inside load_mhc_gene_annotation; reaching here means the operator
    # opted into the approximate coordinate fallback.
    if not allow_coord:
        raise RuntimeError(
            "mr.mhc_sensitivity.enabled=True but no MHC gene annotation could be "
            "loaded and allow_mhc_coordinate_fallback=False. Provide "
            "reference.gene_loc_file_grch38 (recommended) or opt into the "
            "approximate coordinate fallback."
        )

    logger.warning(
        "MHC Ensembl annotation unavailable; using APPROXIMATE per-source "
        "coordinate fallback. Flags derive from the eQTL-loader gene "
        "anchor (possibly min-SNP-position) and may mis-flag boundary genes.",
    )
    has_coords = {"gene_chr", "gene_start"}.issubset(mr_results.columns)
    flag = pd.Series(False, index=mr_results.index)
    if has_coords:
        chr_num = pd.to_numeric(mr_results["gene_chr"], errors="coerce")
        pos = pd.to_numeric(mr_results["gene_start"], errors="coerce")
        for src, grp in mr_results.groupby("eqtl_source", sort=False):
            build = _EQTL_SOURCE_BUILD.get(str(src).lower(), "GRCh37")
            mhc_chr, mhc_start, mhc_end = mhc_interval(build)
            in_mhc = (
                (chr_num.loc[grp.index] == mhc_chr)
                & (pos.loc[grp.index] >= mhc_start)
                & (pos.loc[grp.index] <= mhc_end)
            )
            flag.loc[grp.index] = in_mhc.fillna(False)
    else:
        logger.warning(
            "Coordinate fallback requested but gene_chr/gene_start missing; "
            "mhc_flag left False for all rows.",
        )
    mr_results = mr_results.copy()
    mr_results["mhc_flag"] = flag.to_numpy()
    mr_results["mhc_flag_method"] = "coordinate_fallback_approximate"
    meta["mhc_flag_method"] = "coordinate_fallback_approximate"
    meta["n_mhc_flagged"] = int(flag.sum())
    return mr_results, meta


def _write_mhc_excluded_sensitivity(
    output_dir: Path,
    mr_results: pd.DataFrame,
    mr_drug_matches: pd.DataFrame,
    mr_target_verdicts: pd.DataFrame,
) -> dict:
    """Emit an MHC-excluded sensitivity view.

    Writes ``mr/sensitivity/mhc_excluded/`` copies of the three MR tables with
    MHC-flagged genes removed, using the primary thresholds (no denominator
    recomputation). Returns a counts summary that is also persisted as JSON.
    """
    sens_dir = output_dir / "sensitivity" / "mhc_excluded"
    sens_dir.mkdir(parents=True, exist_ok=True)

    non_mhc = mr_results.loc[~mr_results["mhc_flag"].fillna(False)].copy()
    mhc_genes = set(
        mr_results.loc[mr_results["mhc_flag"].fillna(False), "gene_ensembl_id"]
    )

    def _drop_mhc(df: pd.DataFrame) -> pd.DataFrame:
        if df is None or df.empty or "gene_ensembl_id" not in df.columns:
            return df if df is not None else pd.DataFrame()
        return df.loc[~df["gene_ensembl_id"].isin(mhc_genes)].copy()

    drugs_ex = _drop_mhc(mr_drug_matches)
    verdicts_ex = _drop_mhc(mr_target_verdicts)

    non_mhc.to_parquet(sens_dir / "mr_results.parquet", engine="pyarrow", index=False)
    (drugs_ex if drugs_ex is not None else pd.DataFrame()).to_parquet(
        sens_dir / "mr_drug_matches.parquet", engine="pyarrow", index=False,
    )
    (verdicts_ex if verdicts_ex is not None else pd.DataFrame()).to_parquet(
        sens_dir / "mr_target_verdicts.parquet", engine="pyarrow", index=False,
    )

    def _count_sig(df: pd.DataFrame) -> int:
        return int(df["mr_significant"].sum()) if "mr_significant" in df.columns else 0

    def _count_coloc(df: pd.DataFrame) -> int:
        return int(df.get("coloc_supported", pd.Series(dtype=bool)).fillna(False).sum())

    def _count_high(df: pd.DataFrame) -> int:
        if "confidence_tier" not in df.columns:
            return 0
        return int((df["confidence_tier"] == "high").sum())

    summary = {
        "n_mhc_flagged_genes": int(len(mhc_genes)),
        "n_genes_total": int(mr_results["gene_ensembl_id"].nunique()),
        "n_genes_non_mhc": int(non_mhc["gene_ensembl_id"].nunique()),
        "primary": {
            "n_significant": _count_sig(mr_results),
            "n_colocalised": _count_coloc(mr_results),
            "n_high_confidence": _count_high(mr_results),
            "n_drug_matched": (
                int(mr_drug_matches["gene_ensembl_id"].nunique())
                if mr_drug_matches is not None and not mr_drug_matches.empty
                and "gene_ensembl_id" in mr_drug_matches.columns else 0
            ),
        },
        "mhc_excluded": {
            "n_significant": _count_sig(non_mhc),
            "n_colocalised": _count_coloc(non_mhc),
            "n_high_confidence": _count_high(non_mhc),
            "n_drug_matched": (
                int(drugs_ex["gene_ensembl_id"].nunique())
                if drugs_ex is not None and not drugs_ex.empty
                and "gene_ensembl_id" in drugs_ex.columns else 0
            ),
        },
        "threshold_policy": "primary_thresholds_reused (no non-MHC denominator recompute)",
    }
    with open(sens_dir / "mhc_excluded_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def _annotate_druggable_track(
    mr_results: pd.DataFrame,
    config: MRDrugMatchConfig,
) -> pd.DataFrame:
    """Optional druggable-genome annotation + secondary significance track.

    When ``druggable_genome_path`` is configured, adds (additively):
      - ``druggable_tier`` from the static resource (NA for non-druggable genes),
      - ``bonferroni_threshold_druggable`` / ``mr_significant_druggable`` - Bonferroni
        recomputed over the druggable genes *actually tested* per source.

    The primary ``mr_significant`` flag and the genome-wide denominator are never
    overwritten. When no resource is configured, mr_results is returned unchanged so
    the default output schema is preserved (druggable_tier stays absent).
    """
    path = config.druggable_genome_path
    if path is None:
        return mr_results
    path = Path(path)
    # Fail loud when the resource is configured but unusable. Silently
    # skipping would, under require_druggable=True, gate away every drug match and
    # masquerade as a valid "no actionable drug" result.
    if not path.exists():
        raise FileNotFoundError(
            f"Druggable-genome resource configured at {path} but not found. "
            f"Set mr.drug_match.druggable_genome_path to a valid TSV or unset it."
        )

    dg = pd.read_csv(path, sep="\t")
    if "gene_ensembl_id" not in dg.columns or "druggable_tier" not in dg.columns:
        raise ValueError(
            f"Druggable-genome resource {path} missing required columns "
            f"(gene_ensembl_id, druggable_tier); got {list(dg.columns)}."
        )

    tier_map = dict(
        zip(dg["gene_ensembl_id"].map(_ensembl_no_version), dg["druggable_tier"].astype(str))
    )
    mr_results = mr_results.copy()
    mr_results["druggable_tier"] = (
        mr_results["gene_ensembl_id"].map(_ensembl_no_version).map(tier_map)
    )
    n_annot = int(mr_results["druggable_tier"].notna().sum())
    logger.info(
        "Annotated %d / %d MR rows with druggable_tier from %s",
        n_annot, len(mr_results), path,
    )

    # Secondary track: Bonferroni over druggable genes actually tested per source.
    mr_results["bonferroni_threshold_druggable"] = np.nan
    mr_results["mr_significant_druggable"] = pd.Series(
        pd.NA, index=mr_results.index, dtype="boolean"
    )
    for _source, grp in mr_results.groupby("eqtl_source"):
        druggable_tested = grp["druggable_tier"].notna() & grp["mr_pval"].notna()
        n_dr = int(druggable_tested.sum())
        if n_dr == 0:
            continue
        thr = 0.05 / n_dr
        idx = grp.index[druggable_tested]
        mr_results.loc[idx, "bonferroni_threshold_druggable"] = thr
        mr_results.loc[idx, "mr_significant_druggable"] = (
            mr_results.loc[idx, "mr_pval"] < thr
        ).astype("boolean")
    return mr_results


# ---------------------------------------------------------------------------
# Per-gene MR runner
# ---------------------------------------------------------------------------


def _run_mr_for_gene(
    gene: str,
    gene_info: dict,
    eqtl_df: pd.DataFrame,
    gwas_df: pd.DataFrame,
    gwas_metadata: GWASMetadata,
    config: MRConfig,
    bfile_full_path: Path,
    plink_binary: Path,
    source_name: str,
    bonf_threshold: float,
    skip_coloc: bool = False,
    gwas_lookup: _GwasJoinIndex | None = None,
    instrument_set: tuple[pd.DataFrame, dict] | None = None,
) -> dict | None:
    """Run MR pipeline for a single gene. Returns result dict or None.

    Parameters
    ----------
    skip_coloc : bool
        If True, skip inline coloc (used by chunked orchestrator which
        handles coloc in a separate Phase 3 pass).
    gwas_lookup : _GwasJoinIndex | None
        Join index built once from ``gwas_df``; same result, faster joins.
    instrument_set : tuple[pd.DataFrame, dict] | None
        This gene's entry from ``_build_instrument_sets``, if it has one.
    """
    allow_positional = _positional_join_allowed(source_name, gwas_metadata)
    if instrument_set is not None:
        harmonised, instrument_info = instrument_set
    else:
        candidates = select_instruments(
            eqtl_df, gene,
            cis_window_kb=config.cis_window_kb,
            gene_start=gene_info["start"],
            gene_chr=gene_info["chr"],
            pval_threshold=config.instrument_pval,
            f_stat_threshold=config.f_stat_threshold,
        )

        if candidates.empty:
            return None

        harmonised, instrument_info = _build_instrument_set(
            candidates, gwas_df, config, bfile_full_path, plink_binary,
            gene_chr=gene_info.get("chr"), lookup=gwas_lookup,
            allow_positional=allow_positional,
        )
    if harmonised.empty:
        return None
    distance_kb = np.abs(harmonised["pos"].to_numpy(dtype=float) - float(gene_info["start"])) / 1000.0
    instrument_info["min_instrument_distance_kb"] = float(np.min(distance_kb))
    instrument_info["instruments_beyond_100kb"] = bool(np.all(distance_kb > 100.0))

    k = len(harmonised)
    bx = harmonised["beta_exposure"].values
    sx = harmonised["se_exposure"].values
    by = harmonised["beta_outcome"].values
    sy = harmonised["se_outcome"].values

    # select_instruments already dropped every SNP below f_stat_threshold, and
    # harmonisation keeps the exposure beta and SE, so no instrument here is
    # weak; weak_instrument_excluded stays in the output as False.
    f_stats = f_statistic(bx, sx)
    mean_f = float(np.mean(f_stats))

    result: dict = {
        "gene_ensembl_id": gene,
        "gene_symbol": gene_info.get("symbol", ""),
        "gene_entrez_id": gene_info.get("entrez_id"),
        "gene_uniprot_id": gene_info.get("uniprot_id"),
        "gene_chr": gene_info.get("chr"),
        "gene_start": gene_info.get("start"),
        "eqtl_source": source_name,
        "n_instruments": k,
        "mean_f_stat": mean_f,
        "weak_instrument_excluded": False,
        "bonferroni_threshold": bonf_threshold,
        **instrument_info,
    }

    # The primary estimate is the lead instrument's Wald ratio (the lead is
    # the first row, chosen on eQTL strength alone), as SMR tests its top
    # cis-eQTL SNP; colocalisation then asks whether that signal is the
    # GWAS signal. Instruments of one gene that disagree usually do so
    # because only one of them is, so an average over them answers a
    # different question. The multi-instrument estimates are reported
    # alongside and never decide significance.
    beta_mr, se_mr, pval = wald_ratio(bx[0], sx[0], by[0], sy[0])
    result["mr_method"] = "wald"
    result["mr_beta"] = beta_mr
    result["mr_se"] = se_mr
    result["mr_pval"] = pval
    result["heterogeneity_warning"] = False

    if k >= 2:
        fe_beta, fe_se, fe_pval = ivw_fixed_effects(bx, sx, by, sy)
        result["ivw_fe_beta"] = fe_beta
        result["ivw_fe_se"] = fe_se
        result["ivw_fe_pval"] = fe_pval
        _, mre_se, mre_pval = ivw_multiplicative_random_effects(bx, sx, by, sy)
        result["ivw_mre_se"] = mre_se
        result["ivw_mre_pval"] = mre_pval

        q_stat, q_pval = cochrans_q(bx, sx, by, sy, fe_beta)
        result["q_stat"] = q_stat
        result["q_pval"] = q_pval
        result["heterogeneity_warning"] = q_pval < 0.05

        if k >= 3:
            egger = mr_egger(bx, sx, by, sy)
            result["egger_intercept_pval"] = egger["intercept_pval"]
            result["egger_slope"] = egger["slope"]
            result["egger_se"] = egger["slope_se"]

            wm_b, wm_s, wm_p = weighted_median(bx, sx, by, sy)
            result["wm_beta"] = wm_b
            result["wm_se"] = wm_s
            result["wm_pval"] = wm_p

    result["mr_significant"] = result["mr_pval"] < bonf_threshold

    # Exposure/outcome sample sizes (used by Steiger and coloc Phase 3)
    n_exp = int(np.median(harmonised["n_exposure"].values)) if "n_exposure" in harmonised.columns else 31684
    n_out = int(np.median(harmonised["n_outcome"].values)) if "n_outcome" in harmonised.columns else 100000
    result["n_exposure_median"] = n_exp
    result["n_outcome_median"] = n_out

    trait_type = getattr(gwas_metadata, "trait_type", "quantitative")
    n_cases = None
    n_controls = None
    if trait_type == "case_control":
        n_cases = getattr(gwas_metadata, "n_cases", None)
        n_controls = getattr(gwas_metadata, "n_controls", None)
    result.update(_steiger_for_lead(
        harmonised.iloc[0], trait_type, n_cases, n_controls,
        getattr(gwas_metadata, "population_prevalence", None),
        list(config.steiger_prevalence_sensitivity), n_exp, n_out,
    ))

    # Colocalisation (skipped when chunked orchestrator handles it in Phase 3)
    result["coloc_supported"] = False
    result["coloc_status"] = "not_run"

    if not skip_coloc and config.coloc_enabled and result.get("mr_significant", False):
        try:
            eqtl_gene = eqtl_df.loc[eqtl_df["gene"] == gene].copy()
            shared = _coloc_shared_snps(
                eqtl_gene, gwas_df, lookup=gwas_lookup, allow_positional=allow_positional,
            )

            if len(shared) < config.min_coloc_snps:
                result["coloc_status"] = "insufficient_data"
                result["n_snps_coloc"] = len(shared)
            else:
                maf_vals = shared["MAF"].values if "MAF" in shared.columns else np.full(len(shared), 0.3)
                coloc_maf_fallback_count = int((~np.isfinite(maf_vals)).sum())
                maf_vals = np.where(np.isfinite(maf_vals), maf_vals, 0.3)
                maf_vals = np.clip(maf_vals, 0.01, 0.49)

                # Only derive V2 from N/MAF/s2 when explicitly
                # opted in. Default 'reported_se' keeps s2=None -> coloc uses the
                # GWAS SE (byte-stable). In 'case_control_approx', n2 must be the
                # TOTAL sample size (cases+controls), never Neff.
                s2_val, coloc_n2 = _resolve_coloc_variance_inputs(
                    config, trait_type, n_cases, n_controls, n_out,
                )

                coloc_result = coloc_abf(
                    beta1=shared["beta"].values if "beta" in shared.columns else shared["beta_eqtl"].values,
                    se1=shared["se"].values if "se" in shared.columns else shared["se_eqtl"].values,
                    beta2=shared["BETA"].values if "BETA" in shared.columns else shared["beta_gwas"].values,
                    se2=shared["SE"].values if "SE" in shared.columns else shared["se_gwas"].values,
                    maf=maf_vals,
                    n1=n_exp, n2=coloc_n2,
                    type1="quant", type2="cc" if trait_type == "case_control" else "quant",
                    s2=s2_val,
                    p1=config.coloc_prior_p1,
                    p2=config.coloc_prior_p2,
                    p12=config.coloc_prior_p12,
                )

                result["pp_h4"] = coloc_result["pp_h4"]
                result["pp_h3"] = coloc_result["pp_h3"]
                result["n_snps_coloc"] = coloc_result["n_snps"]
                result["coloc_supported"] = coloc_result["pp_h4"] >= config.coloc_pp_h4_threshold
                result["coloc_maf_fallback_count"] = coloc_maf_fallback_count

                if coloc_result["pp_h4"] >= config.coloc_pp_h4_threshold:
                    result["coloc_status"] = "colocalised"
                elif coloc_result["pp_h3"] > 0.5:
                    result["coloc_status"] = "distinct_signals"
                else:
                    result["coloc_status"] = "unsupported"

        except ColocConfigurationError:
            raise
        except (KeyError, ValueError) as e:
            logger.warning("Coloc failed for gene %s: %s", gene, e)
            result["coloc_status"] = "not_run"

    return result


# ---------------------------------------------------------------------------
# Top-level orchestrator
# ---------------------------------------------------------------------------


def _run_coloc_for_gene(
    gene: str,
    eqtl_gene_df: pd.DataFrame,
    gwas_df: pd.DataFrame,
    gwas_metadata: GWASMetadata,
    config: MRConfig,
    n_exp: int,
    n_out: int,
    gwas_lookup: _GwasJoinIndex | None = None,
    allow_positional: bool = True,
) -> dict:
    """Run colocalisation for a single MR-significant gene.

    Requires full-locus eQTL data (not just instruments).
    Returns dict of coloc fields to merge into gene result.
    """
    trait_type = getattr(gwas_metadata, "trait_type", "quantitative")
    n_cases = getattr(gwas_metadata, "n_cases", None)
    n_controls = getattr(gwas_metadata, "n_controls", None)

    shared = _coloc_shared_snps(
        eqtl_gene_df, gwas_df, lookup=gwas_lookup, allow_positional=allow_positional,
    )

    if len(shared) < config.min_coloc_snps:
        return {
            "coloc_status": "insufficient_data",
            "coloc_supported": False,
            "n_snps_coloc": len(shared),
        }

    maf_vals = shared["MAF"].values if "MAF" in shared.columns else np.full(len(shared), 0.3)
    coloc_maf_fallback_count = int((~np.isfinite(maf_vals)).sum())
    maf_vals = np.where(np.isfinite(maf_vals), maf_vals, 0.3)
    maf_vals = np.clip(maf_vals, 0.01, 0.49)

    # Gate the case/control N-derived variance on the explicit
    # mode; default 'reported_se' passes s2=None (uses GWAS SE, byte-stable).
    s2_val, coloc_n2 = _resolve_coloc_variance_inputs(
        config, trait_type, n_cases, n_controls, n_out,
    )

    coloc_result = coloc_abf(
        beta1=shared["beta"].values if "beta" in shared.columns else shared["beta_eqtl"].values,
        se1=shared["se"].values if "se" in shared.columns else shared["se_eqtl"].values,
        beta2=shared["BETA"].values if "BETA" in shared.columns else shared["beta_gwas"].values,
        se2=shared["SE"].values if "SE" in shared.columns else shared["se_gwas"].values,
        maf=maf_vals,
        n1=n_exp, n2=coloc_n2,
        type1="quant", type2="cc" if trait_type == "case_control" else "quant",
        s2=s2_val,
        p1=config.coloc_prior_p1,
        p2=config.coloc_prior_p2,
        p12=config.coloc_prior_p12,
    )

    out = {
        "pp_h4": coloc_result["pp_h4"],
        "pp_h3": coloc_result["pp_h3"],
        "n_snps_coloc": coloc_result["n_snps"],
        "coloc_supported": coloc_result["pp_h4"] >= config.coloc_pp_h4_threshold,
        "coloc_maf_fallback_count": coloc_maf_fallback_count,
    }

    if coloc_result["pp_h4"] >= config.coloc_pp_h4_threshold:
        out["coloc_status"] = "colocalised"
    elif coloc_result["pp_h3"] > 0.5:
        out["coloc_status"] = "distinct_signals"
    else:
        out["coloc_status"] = "unsupported"

    return out


def _run_mr_for_gene_timed(**kwargs) -> tuple[dict | None, dict]:
    """Wrapper that times _run_mr_for_gene and returns (result, metrics)."""
    t0 = time.time()
    result = _run_mr_for_gene(**kwargs)
    elapsed = time.time() - t0
    return result, {"task_time_seconds": elapsed}


# Default Phase-2 yield floor applied to sources marked required=True when no
# explicit min_result_fraction is configured.
_DEFAULT_REQUIRED_MIN_RESULT_FRACTION = 0.10
# Below this yield we emit a WARNING for observability even when not failing.
_SOFT_WARN_RESULT_FRACTION = 0.20


def _enforce_source_yield(
    source_config: EQTLSourceConfig,
    result_fraction: float | None,
    genes_processed: int,
) -> None:
    """Guard against silent eQTL-source degradation.

    ``result_fraction`` is the Phase-2 yield: emitted MR rows / genes processed.
    Raises ``RuntimeError`` only when the source is marked ``required`` (using its
    ``min_result_fraction`` or the default floor) or when an explicit
    ``min_result_fraction`` is unmet. Otherwise emits a WARNING for low yield so
    exploratory sources and the eQTLGen-only default remain non-fatal.
    """
    source = source_config.source
    required = bool(getattr(source_config, "required", False))
    min_frac = getattr(source_config, "min_result_fraction", None)

    if genes_processed == 0 or result_fraction is None:
        if required:
            raise RuntimeError(
                f"Required eQTL source '{source}' processed 0 genes in Phase 2 "
                f"(no instruments survived loading/harmonisation). This is a hard "
                f"failure - check the source path, genome build, and SNP formatting."
            )
        logger.warning(
            "eQTL source '%s' processed 0 genes in Phase 2 (result_fraction=None).",
            source,
        )
        return

    threshold = min_frac if min_frac is not None else (
        _DEFAULT_REQUIRED_MIN_RESULT_FRACTION if required else None
    )
    if threshold is not None and result_fraction < threshold:
        reason = (
            "min_result_fraction"
            if min_frac is not None
            else "default floor for required source"
        )
        raise RuntimeError(
            f"eQTL source '{source}' Phase-2 yield {result_fraction:.2%} is below "
            f"the required minimum {threshold:.2%} ({reason}). Failing loud to "
            f"prevent silent source degradation."
        )

    if result_fraction < _SOFT_WARN_RESULT_FRACTION:
        logger.warning(
            "eQTL source '%s' Phase-2 yield is low (%.2f%%); not failing "
            "(source not marked required and no min_result_fraction set).",
            source, result_fraction * 100.0,
        )


def _instrument_summary(results: list[dict], source_name: str) -> dict:
    """Per-source totals of the instrument-set counts, for the run metadata.

    The palindromic counts are candidate SNP rows summed over the genes that
    produced a result.
    """
    rows = [r for r in results if r.get("eqtl_source") == source_name]
    summary = {
        f"palindromic_{key}": sum(int(r.get(f"palindromic_{key}") or 0) for r in rows)
        for key in ("kept", "dropped_no_frequency", "dropped_near_half", "dropped_disagree")
    }
    summary["n_genes_palindromic_lead"] = sum(r.get("lead_instrument_palindromic") is True for r in rows)
    summary["n_genes_lead_outside_panel"] = sum(r.get("lead_instrument_in_panel") is False for r in rows)
    summary["n_genes_instruments_beyond_100kb"] = sum(r.get("instruments_beyond_100kb") is True for r in rows)
    return summary


def _write_csv_with_json_lists(df: pd.DataFrame, path: Path) -> None:
    """Write ``df`` as CSV, serialising list-valued object columns as JSON."""
    out = df.copy()
    for col in out.columns:
        if out[col].dtype == object:
            sample = out[col].dropna().head(1)
            if len(sample) > 0 and isinstance(sample.iloc[0], list):
                out[col] = out[col].apply(lambda x: json.dumps(x) if isinstance(x, list) else x)
    out.to_csv(path, index=False)


def _write_drug_matches(output_dir: Path, mr_drug_matches: pd.DataFrame) -> None:
    """Write the drug matches as parquet and CSV.

    Both files are written even when there are no matches, so a rerun into
    the same directory never leaves the previous run's CSV beside an empty
    parquet.
    """
    if mr_drug_matches.empty:
        pd.DataFrame().to_parquet(output_dir / "mr_drug_matches.parquet", engine="pyarrow", index=False)
        pd.DataFrame().to_csv(output_dir / "mr_drug_matches.csv", index=False)
        return
    mr_drug_matches.to_parquet(output_dir / "mr_drug_matches.parquet", engine="pyarrow", index=False)
    _write_csv_with_json_lists(mr_drug_matches, output_dir / "mr_drug_matches.csv")


def run_mendelian_randomisation(
    gwas_path: Path,
    gwas_metadata: GWASMetadata,
    drug_targets_path: Path,
    gene_id_converter,
    config: MRConfig,
    reference_config: ReferenceConfig,
    output_dir: Path,
    n_workers_cap: int | None = None,
    drug_target_routes_path: Path | None = None,
    chembl_sqlite_path: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run cis-MR pipeline across all configured eQTL sources.

    Uses memory-safe 3-phase architecture:
      Phase 1: Chunked instrument extraction + gene metadata collection
      Phase 2: MR estimation (parallel when n_workers > 1)
      Phase 3: Targeted coloc reload for significant genes
      Phase 4: Assembly, drug matching, output

    Parameters
    ----------
    n_workers_cap : int | None
        Optional ceiling on effective workers (e.g., from Snakemake --threads).
        Effective workers = min(config.n_workers, n_workers_cap, cpu_count, n_tasks).
    drug_target_routes_path : Path | None
        Curated ChEMBL mechanism pairs the drug table lacks
        (``drug_targets_routes.parquet``, record 042), matched beside it.
    chembl_sqlite_path : Path | None
        ChEMBL database for the drug layer's phases, target families and
        binder directions (records 042 to 044). Without it, DGIdb target
        claims cannot carry a candidate and every binder takes the
        "other" potency floor.

    Returns (mr_results_df, mr_drug_matches_df).
    """
    start_time = time.time()
    output_dir.mkdir(parents=True, exist_ok=True)
    rss_start = _get_peak_rss_mb()

    plink_binary = _detect_plink_binary()

    bfile_full_path = reference_config.genome_dir / reference_config.bfile_prefix
    ref_freq_path = ensure_ref_freq(bfile_full_path, plink_binary)
    ensure_ref_split(bfile_full_path, plink_binary)

    logger.info("Loading GWAS summary statistics from %s", gwas_path)
    gwas_df = _contiguous_string_columns(pd.read_parquet(gwas_path))
    if config.coloc_enabled:
        _validate_coloc_calibration_config(config, gwas_metadata)

    maf_series, maf_counters = _resolve_maf(gwas_df, ref_freq_path=ref_freq_path)
    gwas_df["MAF"] = maf_series
    n_resolved = len(gwas_df) - maf_counters.get("unresolved", 0)
    logger.info(
        "MAF resolution: %d / %d variants resolved (%.1f%%) - sources: %s",
        n_resolved, len(gwas_df),
        100.0 * n_resolved / max(len(gwas_df), 1),
        ", ".join(f"{k}={v}" for k, v in maf_counters.items()),
    )
    gwas_df["IN_PANEL"] = _in_ld_panel(gwas_df, bfile_full_path)
    logger.info(
        "LD panel: %d / %d GWAS SNPs present", int(gwas_df["IN_PANEL"].sum()), len(gwas_df),
    )
    # Built after the MAF and IN_PANEL columns are added; gwas_df is not
    # modified again.
    gwas_lookup = _GwasJoinIndex(gwas_df)

    all_results: list[dict] = []
    source_metadata: list[dict] = []

    for source_config in config.eqtl_sources:
        source_name = source_config.source
        logger.info("--- Phase 1: Chunked instrument loading for %s ---", source_name)

        # --- Phase 1: chunked instrument extraction ---
        load_stats: dict[str, int] = {}
        needs_freq = source_name.lower() == "eqtlgen"
        allele_frequencies = None
        if needs_freq and source_config.allele_frequency_path is not None:
            allele_frequencies = load_eqtlgen_allele_frequencies(
                source_config.allele_frequency_path,
            )
        elif needs_freq:
            logger.warning(
                "No eQTLGen allele-frequency file configured "
                "(mr.eqtl_sources[].allele_frequency_path): using the 1000 Genomes "
                "MAF, which drops SNPs absent from the panel and all palindromic SNPs.",
            )
        if needs_freq:
            instruments_df, gene_metadata, n_genes_valid = _load_eqtlgen_chunked(
                source_config.path, ref_freq_path, config.instrument_pval,
                allele_frequencies=allele_frequencies,
            )
        else:
            instruments_df, gene_metadata, n_genes_valid = _load_metabrain_chunked(
                source_config.path, config.instrument_pval, stats_out=load_stats,
            )

        # Annotate gene_info_map with gene_id_converter
        gene_info_map: dict[str, dict] = {}
        for g, meta in gene_metadata.items():
            info = {"chr": meta["chr"], "start": meta["start"],
                    "symbol": "", "entrez_id": None, "uniprot_id": None}
            if gene_id_converter is not None:
                try:
                    record = gene_id_converter.get_full_record(str(g), "ensembl")
                    # get_full_record returns keys 'entrez'/'uniprot'
                    # (not 'entrez_id'/'uniprot_id'); it can also return None when the
                    # gene is unknown. Reading the wrong keys left gene_entrez_id /
                    # gene_uniprot_id null across all Branch C outputs.
                    if record is not None:
                        info["symbol"] = record.get("symbol") or ""
                        info["entrez_id"] = record.get("entrez")
                        info["uniprot_id"] = record.get("uniprot")
                except (KeyError, ValueError):
                    pass
            gene_info_map[g] = info

        # --- Phase 2: MR estimation ---
        n_gene_tasks = len(instruments_df["gene"].unique()) if not instruments_df.empty else 0
        # Provisional: significance is set once every gene has run, over the
        # genes that produced a P value (_apply_tested_bonferroni). Genes
        # with candidates bound that number, so this threshold is never
        # looser than the final one.
        bonf_threshold = 0.05 / max(n_gene_tasks, 1)
        effective_workers = min(
            n_workers_cap if n_workers_cap is not None else config.n_workers,
            config.n_workers,
            os.cpu_count() or 4,
            max(n_gene_tasks, 1),
        )

        logger.info(
            "--- Phase 2: MR estimation for %s (%d genes in the file, %d with candidates, workers=%d) ---",
            source_name, n_genes_valid, n_gene_tasks, effective_workers,
        )
        logger.info(
            "Phase 2 worker selection: config_n_workers=%d, threads_cap=%s, "
            "cpu_count=%d, n_gene_tasks=%d -> effective_workers=%d",
            config.n_workers, n_workers_cap, os.cpu_count() or 4,
            n_gene_tasks, effective_workers,
        )

        n_significant = 0
        n_gene_tasks = 0
        task_times: list[tuple[str, float]] = []  # (gene_id, seconds)
        tasks_returned_none = 0
        phase2_t0 = time.time()

        if not instruments_df.empty:
            grouped = instruments_df.groupby("gene")
            gene_tasks = sorted(
                [(gene, gene_df) for gene, gene_df in grouped
                 if "chr" in gene_info_map.get(gene, {})
                 and "start" in gene_info_map.get(gene, {})],
                key=lambda x: (-len(x[1]), x[0]),
            )
            n_gene_tasks = len(gene_tasks)
            instrument_sets = _build_instrument_sets(
                instruments_df, gene_info_map, gwas_df, config, bfile_full_path,
                gwas_lookup, _positional_join_allowed(source_name, gwas_metadata),
                threads=effective_workers,
            )
            if instrument_sets:
                logger.info(
                    "Instruments for %d of %d genes built in one batch (%.1fs)",
                    len(instrument_sets), n_gene_tasks, time.time() - phase2_t0,
                )

            if effective_workers <= 1 or n_gene_tasks <= 1:
                # Sequential execution - exact baseline parity
                last_log_time = time.time()
                for task_idx, (gene, gene_instruments) in enumerate(gene_tasks):
                    gene_info = gene_info_map[gene]
                    result, metrics = _run_mr_for_gene_timed(
                        gene=gene,
                        gene_info=gene_info,
                        eqtl_df=gene_instruments,
                        gwas_df=gwas_df,
                        gwas_metadata=gwas_metadata,
                        config=config,
                        bfile_full_path=bfile_full_path,
                        plink_binary=plink_binary,
                        source_name=source_name,
                        bonf_threshold=bonf_threshold,
                        skip_coloc=True,
                        gwas_lookup=gwas_lookup,
                        instrument_set=instrument_sets.get(gene),
                    )
                    task_times.append((gene, metrics["task_time_seconds"]))
                    if result is not None:
                        all_results.append(result)
                        if result.get("mr_significant", False):
                            n_significant += 1
                    else:
                        tasks_returned_none += 1

                    now = time.time()
                    if (task_idx + 1) % 100 == 0 or (now - last_log_time) >= 60:
                        elapsed = now - phase2_t0
                        completed = task_idx + 1
                        throughput = completed / max(elapsed, 0.1) * 60
                        eta_s = (n_gene_tasks - completed) / max(throughput / 60, 0.001)
                        logger.info(
                            "  Phase 2 progress: %d/%d genes (%.1f%%), "
                            "%.0fs elapsed, %.1f genes/min, ETA %.0fs, "
                            "%d significant",
                            completed, n_gene_tasks,
                            100.0 * completed / n_gene_tasks,
                            elapsed, throughput, eta_s, n_significant,
                        )
                        last_log_time = now
            else:
                # Parallel execution via ThreadPoolExecutor (manual lifecycle
                # so fail-fast doesn't block on __exit__ shutdown(wait=True))
                last_log_time = time.time()
                results_by_idx: dict[int, dict | None] = {}
                completed_count = 0
                parallel_significant = 0

                executor = concurrent.futures.ThreadPoolExecutor(
                    max_workers=effective_workers
                )
                try:
                    future_to_idx: dict[concurrent.futures.Future, int] = {}
                    for task_idx, (gene, gene_instruments) in enumerate(gene_tasks):
                        gene_info = gene_info_map[gene]
                        future = executor.submit(
                            _run_mr_for_gene_timed,
                            gene=gene,
                            gene_info=gene_info,
                            eqtl_df=gene_instruments,
                            gwas_df=gwas_df,
                            gwas_metadata=gwas_metadata,
                            config=config,
                            bfile_full_path=bfile_full_path,
                            plink_binary=plink_binary,
                            source_name=source_name,
                            bonf_threshold=bonf_threshold,
                            skip_coloc=True,
                            gwas_lookup=gwas_lookup,
                            instrument_set=instrument_sets.get(gene),
                        )
                        future_to_idx[future] = task_idx

                    for future in concurrent.futures.as_completed(future_to_idx):
                        task_idx = future_to_idx[future]
                        gene_name = gene_tasks[task_idx][0]
                        try:
                            result, metrics = future.result()
                        except Exception as e:
                            logger.error(
                                "Phase 2 FATAL: gene %s (source=%s) failed: %s",
                                gene_name, source_name, e,
                            )
                            raise RuntimeError(
                                f"MR failed for gene {gene_name} "
                                f"(source={source_name}): {e}"
                            ) from e

                        results_by_idx[task_idx] = result
                        task_times.append((gene_name, metrics["task_time_seconds"]))
                        completed_count += 1
                        if result is not None and result.get("mr_significant", False):
                            parallel_significant += 1
                        elif result is None:
                            tasks_returned_none += 1

                        now = time.time()
                        if completed_count % 100 == 0 or (now - last_log_time) >= 60:
                            elapsed = now - phase2_t0
                            throughput = completed_count / max(elapsed, 0.1) * 60
                            eta_s = (n_gene_tasks - completed_count) / max(
                                throughput / 60, 0.001
                            )
                            logger.info(
                                "  Phase 2 progress: %d/%d genes (%.1f%%), "
                                "%.0fs elapsed, %.1f genes/min, ETA %.0fs, "
                                "%d significant",
                                completed_count, n_gene_tasks,
                                100.0 * completed_count / n_gene_tasks,
                                elapsed, throughput, eta_s, parallel_significant,
                            )
                            last_log_time = now
                except BaseException:
                    executor.shutdown(wait=False, cancel_futures=True)
                    raise
                else:
                    executor.shutdown(wait=True)

                # Reassemble in deterministic order
                for idx in sorted(results_by_idx.keys()):
                    result = results_by_idx[idx]
                    if result is not None:
                        all_results.append(result)
                        if result.get("mr_significant", False):
                            n_significant += 1

        phase2_duration = time.time() - phase2_t0 if n_gene_tasks > 0 else 0.0
        phase2_genes_per_min = (n_gene_tasks / max(phase2_duration, 0.1)) * 60

        n_tested, bonf_threshold = _apply_tested_bonferroni(
            [r for r in all_results if r.get("eqtl_source") == source_name]
        )
        n_significant = sum(
            bool(r["mr_significant"]) for r in all_results if r.get("eqtl_source") == source_name
        )
        logger.info(
            "Phase 2 complete for %s: %d genes with a P value, Bonferroni %.2e, "
            "%d MR-significant (%.1fs, %.1f genes/min)",
            source_name, n_tested, bonf_threshold, n_significant,
            phase2_duration, phase2_genes_per_min,
        )

        # --- Phase 3: Targeted coloc reload ---
        significant_genes = set()
        for r in all_results:
            if (
                r.get("eqtl_source") == source_name
                and r.get("mr_significant", False)
            ):
                significant_genes.add(r["gene_ensembl_id"])

        coloc_reload_triggered = (
            config.coloc_enabled and len(significant_genes) > 0
        )

        if coloc_reload_triggered:
            logger.info(
                "--- Phase 3: Coloc reload for %s (%d significant genes) ---",
                source_name, len(significant_genes),
            )

            coloc_df = _load_eqtl_coloc_genes(
                source_config.path, ref_freq_path if needs_freq else None,
                significant_genes, source_name,
                allele_frequencies=allele_frequencies,
            )
            allow_positional = _positional_join_allowed(source_name, gwas_metadata)

            if not coloc_df.empty:
                coloc_grouped = coloc_df.groupby("gene")
                for r in all_results:
                    if (
                        r.get("eqtl_source") != source_name
                        or not r.get("mr_significant", False)
                    ):
                        continue
                    gene = r["gene_ensembl_id"]
                    if gene not in coloc_grouped.groups:
                        r["coloc_status"] = "insufficient_data"
                        continue

                    eqtl_gene_df = coloc_grouped.get_group(gene)
                    n_exp = r.get("n_exposure_median", 31684)
                    n_out = r.get("n_outcome_median", 100000)

                    try:
                        coloc_out = _run_coloc_for_gene(
                            gene, eqtl_gene_df, gwas_df, gwas_metadata,
                            config, n_exp, n_out, gwas_lookup=gwas_lookup,
                            allow_positional=allow_positional,
                        )
                        r.update(coloc_out)
                    except ColocConfigurationError:
                        raise
                    except (KeyError, ValueError) as e:
                        logger.warning("Coloc failed for gene %s: %s", gene, e)
                        r["coloc_status"] = "not_run"
            else:
                logger.warning("Coloc reload returned empty DataFrame for %s", source_name)
                for r in all_results:
                    if (
                        r.get("eqtl_source") == source_name
                        and r.get("mr_significant", False)
                    ):
                        r["coloc_status"] = "insufficient_data"

        task_time_values = [t for _, t in task_times]
        task_time_total = sum(task_time_values)
        if task_time_values:
            p50 = round(float(np.percentile(task_time_values, 50)), 3)
            p90 = round(float(np.percentile(task_time_values, 90)), 3)
            p99 = round(float(np.percentile(task_time_values, 99)), 3)
            sorted_tasks = sorted(task_times, key=lambda x: x[1], reverse=True)
            top_slowest = [
                {"gene": g, "time_seconds": round(t, 3)}
                for g, t in sorted_tasks[:5]
            ]
        else:
            p50 = p90 = p99 = None
            top_slowest = []

        # Phase-2 yield = emitted MR rows / genes processed. Denominator
        # edge case (0 genes) -> None; used by the source-yield guardrail below.
        result_rows_emitted = max(n_gene_tasks - tasks_returned_none, 0)
        phase2_result_fraction = (
            result_rows_emitted / n_gene_tasks if n_gene_tasks > 0 else None
        )

        source_metadata.append({
            "source": source_name,
            "n_genes_in_source": n_genes_valid,
            "n_genes_bonferroni_denominator": n_tested,
            "bonferroni_threshold": bonf_threshold,
            "n_instruments_retained": len(instruments_df),
            "n_significant": n_significant,
            "coloc_reload_triggered": coloc_reload_triggered,
            "coloc_reload_genes_count": len(significant_genes) if coloc_reload_triggered else 0,
            "phase2_duration_seconds": round(phase2_duration, 2),
            "phase2_genes_processed": n_gene_tasks,
            "phase2_genes_per_minute": round(phase2_genes_per_min, 1),
            "phase2_task_time_total_seconds": round(task_time_total, 2),
            "phase2_task_time_p50_seconds": p50,
            "phase2_task_time_p90_seconds": p90,
            "phase2_task_time_p99_seconds": p99,
            "phase2_top_slowest_genes": top_slowest,
            "phase2_tasks_returned_none": tasks_returned_none,
            "phase2_result_rows_emitted": result_rows_emitted,
            "phase2_result_fraction": (
                round(phase2_result_fraction, 4)
                if phase2_result_fraction is not None else None
            ),
            "allele_frequencies": "eqtlgen" if allele_frequencies is not None else (
                "1000g_maf" if needs_freq else "source_file"
            ),
            "positional_join": _positional_join_allowed(source_name, gwas_metadata),
            **_instrument_summary(all_results, source_name),
            **load_stats,
        })

        logger.info(
            "Source %s Phase-2 yield: %s (emitted=%d / processed=%d)",
            source_name,
            f"{phase2_result_fraction:.2%}" if phase2_result_fraction is not None else "n/a",
            result_rows_emitted, n_gene_tasks,
        )
        # Fail loud on silent source degradation when configured.
        _enforce_source_yield(source_config, phase2_result_fraction, n_gene_tasks)

    if not all_results:
        raise RuntimeError("MR analysis produced no results across all eQTL sources")

    mr_results = pd.DataFrame(all_results)

    # Ensure coloc columns exist with defaults for non-significant genes
    for col, default in [("coloc_supported", False), ("coloc_status", "not_run")]:
        if col not in mr_results.columns:
            mr_results[col] = default
        else:
            mr_results[col] = mr_results[col].fillna(default)

    # Per-source BH-FDR beside the Bonferroni call, which it leaves alone.
    mr_results = _annotate_fdr_track(mr_results)

    mr_results = annotate_cross_source(mr_results)
    mr_results = assign_confidence_tiers(
        mr_results,
        require_coloc=config.require_coloc,
        require_steiger=config.require_steiger,
        disease_relevant_source=config.disease_relevant_source,
    )

    dm_config = config.drug_match

    # Optional druggable-genome annotation + secondary significance track.
    mr_results = _annotate_druggable_track(mr_results, dm_config)

    # Additive MHC flag (Ensembl membership; fail-loud unless
    # coordinate fallback is opted in). Off by default.
    mr_results, mhc_metadata = _annotate_mhc_flag(
        mr_results, config, reference_config, gene_id_converter,
    )

    # Colocalised genes that share a lead SNP or its LD, listed with each.
    mr_results = annotate_loci(mr_results, bfile_full_path, plink_binary)

    # --- Phase 4: Drug matching (deferred load) ---
    logger.info("Loading drug targets from %s", drug_targets_path)
    drug_targets = pd.read_parquet(drug_targets_path)
    routes = None
    if drug_target_routes_path is not None:
        routes = pd.read_parquet(drug_target_routes_path)
        logger.info("Curated mechanism pairs the table lacks: %d", len(routes))
    chembl_info = None
    if chembl_sqlite_path is not None:
        chembl_info = load_chembl_drug_info(chembl_sqlite_path, dm_config.binder_direction_classes)
    else:
        logger.warning("No ChEMBL database for the drug layer: DGIdb target claims cannot "
                       "carry a candidate and binders take the 'other' potency floor")

    eligible = mr_results.loc[
        mr_results["mr_significant"]
        & ~mr_results["weak_instrument_excluded"]
        & (mr_results["confidence_tier"] != "direction_conflict")
    ]

    if config.require_coloc:
        eligible = eligible.loc[eligible["coloc_supported"]]

    if config.require_steiger:
        eligible = eligible.loc[eligible.get("steiger_valid", True) == True]  # noqa: E712

    mr_drug_matches, mr_target_verdicts = match_drugs_for_eligible(
        eligible, drug_targets, dm_config, routes=routes, chembl_info=chembl_info,
        return_verdicts=True,
    )
    drug_table = prepare_drug_table(drug_targets, routes, dm_config)
    mr_drug_compounds = summarise_drug_compounds(mr_drug_matches)
    drug_calibration = drug_layer_calibration(
        mr_results, eligible, drug_table, mr_drug_matches, min_phase=dm_config.min_phase,
    )
    del drug_table

    # Canonical sort for deterministic output regardless of scheduling order
    mr_results.sort_values(
        ["eqtl_source", "gene_ensembl_id"], kind="mergesort", ignore_index=True, inplace=True,
    )
    if not mr_drug_matches.empty:
        _drug_sort_keys = ["eqtl_source", "gene_ensembl_id", "drug_chembl_id"]
        missing_keys = [k for k in _drug_sort_keys if k not in mr_drug_matches.columns]
        if missing_keys:
            raise ValueError(
                f"mr_drug_matches missing expected sort keys {missing_keys}. "
                f"Columns present: {list(mr_drug_matches.columns)}"
            )
        mr_drug_matches.sort_values(
            _drug_sort_keys, kind="mergesort", ignore_index=True, inplace=True,
        )
    if not mr_target_verdicts.empty:
        mr_target_verdicts.sort_values(
            ["eqtl_source", "gene_ensembl_id"], kind="mergesort",
            ignore_index=True, inplace=True,
        )

    # Save outputs
    mr_results.to_parquet(output_dir / "mr_results.parquet", engine="pyarrow", index=False)
    _write_csv_with_json_lists(mr_results, output_dir / "mr_results.csv")
    _write_drug_matches(output_dir, mr_drug_matches)
    mr_drug_compounds.to_parquet(output_dir / "mr_drug_compounds.parquet", engine="pyarrow", index=False)
    mr_drug_compounds.to_csv(output_dir / "mr_drug_compounds.csv", index=False)
    with open(output_dir / "mr_drug_calibration.json", "w") as f:
        json.dump(drug_calibration, f, indent=2)

    # Per-gene target verdicts - always written (empty frame if none eligible).
    if not mr_target_verdicts.empty:
        mr_target_verdicts.to_parquet(
            output_dir / "mr_target_verdicts.parquet", engine="pyarrow", index=False,
        )
        mr_target_verdicts.to_csv(output_dir / "mr_target_verdicts.csv", index=False)
    else:
        pd.DataFrame().to_parquet(
            output_dir / "mr_target_verdicts.parquet", engine="pyarrow", index=False,
        )
        pd.DataFrame().to_csv(output_dir / "mr_target_verdicts.csv", index=False)

    # MHC-excluded sensitivity view (only when flagging ran).
    if config.mhc_sensitivity.enabled and "mhc_flag" in mr_results.columns:
        mhc_sensitivity_summary = _write_mhc_excluded_sensitivity(
            output_dir, mr_results, mr_drug_matches, mr_target_verdicts,
        )
        mhc_metadata["sensitivity_summary"] = mhc_sensitivity_summary

    elapsed = time.time() - start_time
    n_sig = int(mr_results["mr_significant"].sum()) if "mr_significant" in mr_results.columns else 0
    rss_peak = _get_peak_rss_mb()

    # Make the multiple-testing regime explicit and auditable.
    n_sig_fdr = (
        int(mr_results["mr_significant_fdr_bh"].sum())
        if "mr_significant_fdr_bh" in mr_results.columns else 0
    )
    multiple_testing = {
        "primary_method": "per_source_bonferroni",
        "denominator_policy": "genes with a finite MR P value, per eQTL source",
        "fdr_method": "fdr_bh",
        "fdr_scope": "per_eqtl_source_over_finite_pvalues",
        "fdr_alpha": 0.05,
        "n_significant_bonferroni_primary": n_sig,
        "n_significant_fdr_bh": n_sig_fdr,
        "per_source": [
            {
                "source": str(src),
                "n_emitted_rows": int(len(grp)),
                "n_finite_pval": int(
                    np.isfinite(
                        pd.to_numeric(grp["mr_pval"], errors="coerce")
                    ).sum()
                ),
                "n_significant_bonferroni_primary": int(grp["mr_significant"].sum()),
                "n_significant_fdr_bh": (
                    int(grp["mr_significant_fdr_bh"].sum())
                    if "mr_significant_fdr_bh" in grp.columns else 0
                ),
            }
            for src, grp in mr_results.groupby("eqtl_source", sort=False)
        ],
    }

    metadata = {
        # PLINK does the LD clumping that selects instruments, so its build
        # is part of the provenance of every MR estimate here.
        **plink_provenance(plink_binary),
        "n_eqtl_sources": len(config.eqtl_sources),
        "eqtl_sources": [s.source for s in config.eqtl_sources],
        "n_genes_tested": len(mr_results["gene_ensembl_id"].unique()),
        "n_genes_significant": n_sig,
        "multiple_testing": multiple_testing,
        "n_drug_matches": len(mr_drug_matches),
        "n_target_verdicts": len(mr_target_verdicts),
        "verdict_status_counts": (
            {
                str(k): int(v)
                for k, v in mr_target_verdicts["verdict_status"].value_counts().items()
            }
            if not mr_target_verdicts.empty and "verdict_status" in mr_target_verdicts.columns
            else {}
        ),
        "drug_match_config": {
            "match_mode": dm_config.match_mode,
            "min_pchembl": dm_config.min_pchembl,
            "min_phase": dm_config.min_phase,
            "phase_filter_scope": dm_config.phase_filter_scope,
            "direction_policy": dm_config.direction_policy,
            "allow_symbol_fallback": dm_config.allow_symbol_fallback,
            "require_druggable": dm_config.require_druggable,
            "druggable_genome_path": (
                str(dm_config.druggable_genome_path)
                if dm_config.druggable_genome_path is not None else None
            ),
            "binder_floor": dm_config.binder_floor,
            "binder_direction_classes": list(dm_config.binder_direction_classes),
        },
        "drug_target_routes_path": (
            str(drug_target_routes_path) if drug_target_routes_path is not None else None
        ),
        "chembl_sqlite_path": str(chembl_sqlite_path) if chembl_sqlite_path is not None else None,
        "match_list_counts": (
            {str(k): int(v) for k, v in mr_drug_matches["match_list"].value_counts().items()}
            if "match_list" in mr_drug_matches.columns else {}
        ),
        "instrument_pval": config.instrument_pval,
        "clump_r2": config.clump_r2,
        "f_stat_threshold": config.f_stat_threshold,
        "coloc_enabled": config.coloc_enabled,
        "coloc_pp_h4_threshold": config.coloc_pp_h4_threshold,
        # Binary-outcome calibration provenance.
        "coloc_variance_mode": getattr(config, "coloc_variance_mode", "reported_se"),
        "gwas_trait_type": getattr(gwas_metadata, "trait_type", None),
        "gwas_n_cases": getattr(gwas_metadata, "n_cases", None),
        "gwas_n_controls": getattr(gwas_metadata, "n_controls", None),
        "gwas_population_prevalence": getattr(gwas_metadata, "population_prevalence", None),
        "case_control_n_source": getattr(gwas_metadata, "case_control_n_source", None),
        "steiger_binary_calibration_counts": (
            {
                str(k): int(v)
                for k, v in mr_results["steiger_binary_calibration"].value_counts().items()
            }
            if "steiger_binary_calibration" in mr_results.columns else {}
        ),
        "require_coloc": config.require_coloc,
        "require_steiger": config.require_steiger,
        "steiger_prevalence_sensitivity": list(config.steiger_prevalence_sensitivity),
        "n_steiger_invalid_all_k": (
            int((mr_results["steiger_invalid_all_k"] == True).sum())  # noqa: E712
            if "steiger_invalid_all_k" in mr_results.columns else 0
        ),
        "disease_relevant_source": config.disease_relevant_source,
        "match_status_counts": (
            {str(k): int(v) for k, v in mr_drug_matches["match_status"].value_counts().items()}
            if "match_status" in mr_drug_matches.columns else {}
        ),
        "n_tissue_discordant_genes": (
            int(mr_results.loc[mr_results["tissue_discordant"] == True, "gene_ensembl_id"].nunique())  # noqa: E712
            if "tissue_discordant" in mr_results.columns else 0
        ),
        # MHC annotation + sensitivity provenance.
        "mhc_sensitivity": mhc_metadata,
        "maf_resolution": maf_counters,
        "elapsed_seconds": round(elapsed, 2),
        "peak_rss_mb": round(rss_peak, 1),
        "per_source_metadata": source_metadata,
    }

    with open(output_dir / "mr_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    logger.info(
        "MR analysis complete: %d genes tested, %d significant, %d drug matches "
        "(%.1fs, peak RSS %.0f MB)",
        metadata["n_genes_tested"], n_sig, len(mr_drug_matches), elapsed, rss_peak,
    )

    return mr_results, mr_drug_matches


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run cis-MR drug repurposing analysis")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--gwas", type=Path, required=True)
    parser.add_argument(
        "--gwas-metadata", type=Path, default=None,
        help="Path to GWAS metadata JSON sidecar. Default: <gwas_stem>.meta.json",
    )
    parser.add_argument("--drug-targets", type=Path, required=True)
    parser.add_argument(
        "--drug-target-routes", type=Path, default=None,
        help="Curated ChEMBL mechanism pairs the drug table lacks (drug_targets_routes.parquet).",
    )
    parser.add_argument(
        "--chembl-sqlite", type=Path, default=None,
        help="ChEMBL SQLite database for the drug layer's phases, target families and binder directions.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--threads", type=int, default=None,
        help="Cap on parallel workers (e.g., from Snakemake {threads}). "
             "Effective workers = min(config.mr.n_workers, --threads, cpu_count, n_tasks).",
    )
    args = parser.parse_args()

    from repogen.config.loader import load_config
    from repogen.data.gene_id_converter import GeneIDConverter

    pipeline_config = load_config(args.config)

    meta_path = args.gwas_metadata or args.gwas.with_suffix(".meta.json")
    if not meta_path.exists():
        raise FileNotFoundError(
            f"GWAS metadata sidecar not found at {meta_path}. "
            f"Run gwas_prep.py first, or specify --gwas-metadata explicitly."
        )
    gwas_meta = GWASMetadata.model_validate_json(meta_path.read_text())

    converter = None
    ref = pipeline_config.reference
    if ref.ensembl_to_name and ref.name_to_ensembl and ref.uniprot_to_ensembl:
        converter = GeneIDConverter(
            biomart_dicts={
                "ensembl_to_name": ref.ensembl_to_name,
                "name_to_ensembl": ref.name_to_ensembl,
                "uniprot_to_ensembl": ref.uniprot_to_ensembl,
            },
            entrez_mapping_file=ref.ncbi_gene_info,
            gene_history_file=ref.ncbi_gene_history,
        )

    run_mendelian_randomisation(
        gwas_path=args.gwas,
        gwas_metadata=gwas_meta,
        drug_targets_path=args.drug_targets,
        gene_id_converter=converter,
        config=pipeline_config.mr,
        reference_config=pipeline_config.reference,
        output_dir=args.output_dir,
        n_workers_cap=args.threads,
        drug_target_routes_path=args.drug_target_routes,
        chembl_sqlite_path=args.chembl_sqlite,
    )
