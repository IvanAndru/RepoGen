"""Multi-source drug-target integration module.

Queries ChEMBL v35 SQLite directly for full drug-target records with
mechanism, affinity, indications, and ATC codes.  Optionally supplements
with PDSP Ki data and DGIdb interactions.  Outputs the
:class:`DrugTargetRecord` schema.

This is a complete redesign from the old ``drug_gene_enrichment.py``
which loaded pre-processed CSVs and lost most of ChEMBL's richness.

Sources
-------
* ChEMBL (primary) - relational tables via SQLite.
* PDSP (optional) - binding affinity specialist, CNS focus.
* DGIdb (optional) - meta-aggregator for confidence scoring.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import re
import sqlite3
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd

from repogen.data.drug_affinity import (
    annotate_with_affinity,
    load_affinity_measurements,
    measurements_frame,
)
from repogen.data.drug_barrier import (
    BARRIER_DTYPES,
    annotate_with_barrier,
    load_chembl_barrier,
    read_b3db,
)
from repogen.data.gene_id_converter import GeneIDConverter
from repogen.data.schemas import validate_dataframe
from repogen.utils.constants import (
    INTERACTION_TYPE_STANDARDISATION,
    PDSP_GENE_COLUMN_OVERRIDES,
    PDSP_GENE_COLUMN_REFUSED,
    PDSP_RETIRED_SYMBOLS,
    PDSP_TARGET_MAP,
    PDSP_TARGET_SYNONYMS,
)
from repogen.utils.io import check_file_exists
from repogen.utils.logging import setup_logging

logger = setup_logging(__name__)

_NON_SLUG = re.compile(r"[^A-Z0-9_-]+")
_MULTI_UNDER = re.compile(r"_{2,}")
_CHEMBL_TOKEN = re.compile(r"CHEMBL\d+", re.IGNORECASE)


def _extract_chembl_id(value: str) -> str | None:
    """Extract a canonical ``CHEMBL\\d+`` token from a concept-ID string.

    Handles bare IDs (``CHEMBL12345``), namespaced IDs
    (``chembl:CHEMBL12345``), and mixed case.  Returns ``None`` if no
    token is found or if the string contains multiple distinct tokens
    (ambiguous).
    """
    if not isinstance(value, str) or not value.strip():
        return None
    matches = _CHEMBL_TOKEN.findall(value)
    if not matches:
        return None
    unique = set(m.upper() for m in matches)
    if len(unique) > 1:
        return None
    return unique.pop()


def _sanitize_placeholder_id(prefix: str, name: pd.Series) -> pd.Series:
    """Create ASCII-safe placeholder IDs from drug names.

    Normalizes to NFKD, strips non-ASCII, replaces non-alphanumeric
    chars with ``_``, and collapses runs of underscores.  NA-safe:
    missing values produce ``prefix`` with an empty slug.

    When distinct original names produce the same slug (e.g. enantiomer
    suffixes stripped by ASCII folding), an 8-char MD5 hash of the
    original name is appended to disambiguate.
    """
    safe_name = name.astype(object).fillna("").astype(str)
    upper = safe_name.str.upper().str.strip()
    ascii_safe = upper.apply(
        lambda s: unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
        if s else ""
    )
    slugs = ascii_safe.str.replace(_NON_SLUG, "_", regex=True)
    slugs = slugs.str.replace(_MULTI_UNDER, "_", regex=True)
    slugs = slugs.str.strip("_")
    base_ids = prefix + slugs

    deduped = pd.DataFrame({"slug": base_ids, "orig": safe_name}).drop_duplicates()
    names_per_slug = deduped.groupby("slug")["orig"].nunique()
    colliding_slugs = set(names_per_slug[names_per_slug > 1].index)

    if colliding_slugs:
        logger.warning(
            "%d placeholder-ID slugs map to >1 distinct drug name; "
            "appending hash suffix to disambiguate",
            len(colliding_slugs),
        )
        needs_hash = base_ids.isin(colliding_slugs)
        hash_suffix = safe_name.apply(
            lambda s: "_" + hashlib.md5(s.encode("utf-8")).hexdigest()[:8]
            if s else ""
        )
        base_ids = base_ids.where(~needs_hash, base_ids + hash_suffix)

    return base_ids


_NON_ALNUM = re.compile(r"[^a-z0-9]")


def _normalize_drug_name(name: object) -> str:
    """Normalize a drug name to a stable lookup key.

    Pipeline:
      1. NFKD decomposition (e.g. ``"étodolac" -> "etodolac"``,
         ``"½" -> "1/2"``).
      2. ASCII-only encode (drop combining marks and non-ASCII).
      3. Casefold (Unicode-aware lower-case).
      4. Strip everything that is not ``[a-z0-9]``.

    The NFKD+ASCII step matches the existing :func:`_sanitize_placeholder_id`
    convention so name-normalization is consistent across the loader.

    Returns an empty string for ``None``, NaN, or non-stringifiable input,
    which acts as a "do-not-match" sentinel for the synonym index.
    """
    if name is None:
        return ""
    try:
        if isinstance(name, float) and pd.isna(name):
            return ""
    except (TypeError, ValueError):
        pass
    text = str(name)
    if not text:
        return ""
    decomposed = unicodedata.normalize("NFKD", text)
    ascii_only = decomposed.encode("ascii", "ignore").decode("ascii")
    return _NON_ALNUM.sub("", ascii_only.casefold())


# ---------------------------------------------------------------------------
# UniChem PubChem CID enrichment
# ---------------------------------------------------------------------------

_CHEMBL_ID_RE = re.compile(r"^CHEMBL\d+$")


def _parse_unichem_mapping(path: Path) -> dict[str, list[str]]:
    """Parse UniChem src1->src22 mapping into {ChEMBL_ID: [PubChem_CIDs]}.

    Skips non-data lines (header, blank). Accepts only rows where col1
    matches ``CHEMBL\\d+`` and col2 is a positive integer.
    """
    mapping: dict[str, list[str]] = defaultdict(list)
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as fh:  # type: ignore[call-overload]
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) != 2:
                continue
            chembl_id, cid = parts
            if not _CHEMBL_ID_RE.match(chembl_id):
                continue
            if not cid.isdigit():
                continue
            mapping[chembl_id].append(cid)
    logger.info(
        "UniChem mapping loaded: %d ChEMBL IDs, %d total CID pairs",
        len(mapping), sum(len(v) for v in mapping.values()),
    )
    return dict(mapping)


def _enrich_pubchem_cid(
    df: pd.DataFrame,
    mapping: dict[str, list[str]],
) -> pd.DataFrame:
    """Populate ``drug_pubchem_cid`` and ``_pubchem_cid_all`` from UniChem.

    For the scalar ``drug_pubchem_cid``, the smallest numeric CID is
    chosen as a deterministic canonical.  ``_pubchem_cid_all`` stores every
    mapped CID (sorted ascending) as a list, used for expanded matching.
    Only fills rows where ``drug_pubchem_cid`` is currently null or empty.
    """
    if "drug_chembl_id" not in df.columns:
        return df

    df = df.copy()
    if "drug_pubchem_cid" not in df.columns:
        df["drug_pubchem_cid"] = pd.NA

    needs_cid = df["drug_pubchem_cid"].isna() | (df["drug_pubchem_cid"].astype(str).str.strip() == "")

    canonical = df["drug_chembl_id"].map(
        lambda cid: min(mapping.get(cid, []), key=int, default=None)
    )
    canonical = canonical.where(canonical.notna(), pd.NA).astype(str)
    canonical = canonical.replace({"None": pd.NA, "nan": pd.NA, "<NA>": pd.NA})
    df.loc[needs_cid, "drug_pubchem_cid"] = canonical[needs_cid]

    all_cids = df["drug_chembl_id"].map(
        lambda cid: sorted(mapping.get(cid, []), key=int) or None
    )
    df["_pubchem_cid_all"] = all_cids

    n_enriched = df["drug_pubchem_cid"].notna().sum() - (~needs_cid).sum()
    n_drugs = df["drug_chembl_id"].nunique()
    n_with_cid = df.loc[df["drug_pubchem_cid"].notna(), "drug_chembl_id"].nunique()
    logger.info(
        "PubChem CID enrichment: %d/%d unique drugs now have CIDs "
        "(%d rows enriched in this step)",
        n_with_cid, n_drugs, n_enriched,
    )
    return df


def _annotate_barrier(
    df: pd.DataFrame,
    chembl_sqlite: Optional[Path],
    chembl_name_index: Optional[ChemblNameIndex],
    barrier_labels: Optional[Path],
) -> pd.DataFrame:
    """Write the barrier and efflux columns onto the finished table.

    Every column is created whatever is available to read, so the table has
    one shape: a run without ChEMBL, or without the curated file, carries the
    columns empty rather than not carrying them. Criterion A10 asks that an
    absence have a reason, and a column that is sometimes missing entirely
    gives a consumer no way to tell "no evidence" from "this run did not
    look".

    The ChEMBL read is scoped to the drugs the table actually holds. The
    parent map covers every molecule the index was built over, six figures of
    them, and almost all of those have enough calculated properties for a
    score, so reading them all would build a dictionary tens of times larger
    than the table can use.
    """
    if df is None or df.empty or "drug_chembl_id" not in df.columns:
        return df

    chembl_barrier: dict = {}
    if chembl_sqlite is not None and chembl_name_index is not None:
        in_table = set(df["drug_chembl_id"].dropna().astype(str).unique())
        parents = {
            cid: molregno
            for cid, molregno in chembl_name_index.parent_of_cid.items()
            if molregno is not None and cid in in_table
        }
        # The shortfall is two different things and saying so matters: a
        # placeholder identifier from PDSP or DGIdb that the index has never
        # heard of, and a real ChEMBL molecule with no hierarchy row. Only the
        # second is a gap in ChEMBL.
        known = sum(1 for cid in in_table if cid in chembl_name_index.parent_of_cid)
        logger.info(
            "Barrier evidence: reading ChEMBL for %d of the table's %d drugs; "
            "%d carry an identifier the ChEMBL index does not know and %d are "
            "known but have no molecule hierarchy row",
            len(parents), len(in_table), len(in_table) - known, known - len(parents),
        )
        try:
            chembl_barrier = load_chembl_barrier(chembl_sqlite, parents)
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning(
                "Failed to read barrier evidence from ChEMBL (%s); the "
                "measured and calculated barrier columns will be empty",
                exc,
            )
            chembl_barrier = {}

    b3db: dict = {}
    if barrier_labels is not None:
        label_path = Path(barrier_labels)
        if label_path.exists():
            try:
                b3db = read_b3db(label_path)
                logger.info(
                    "Barrier labels: %d molecules read from %s",
                    len(b3db), label_path.name,
                )
            except Exception as exc:  # pragma: no cover - defensive
                logger.warning(
                    "Failed to read the curated barrier labels (%s); the "
                    "label columns will be empty", exc,
                )
                b3db = {}
        else:
            logger.warning(
                "Curated barrier label file not found (%s); "
                "barrier_label will remain empty",
                label_path,
            )

    return annotate_with_barrier(df, chembl_barrier, b3db)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def load_drug_targets(
    chembl_sqlite: Optional[Path] = None,
    pdsp_csv: Optional[Path] = None,
    dgidb_tsv: Optional[Path] = None,
    gene_id_converter: Optional[GeneIDConverter] = None,
    sources: list[str] | None = None,
    min_pchembl: Optional[float] = None,
    max_phase_filter: Optional[int] = None,
    target_type_filter: list[str] | None = None,
    chembl_scope: str = "mechanism_only",
    unichem_mapping: Optional[Path] = None,
    barrier_labels: Optional[Path] = None,
    parent_salt_unification: bool = True,
    *,
    expression_sources: Optional[list[str]] = None,
    creeds_path: Optional[Path] = None,
    dsigdb_path: Optional[Path] = None,
    annotate_dgidb_sources: bool = False,
) -> pd.DataFrame:
    """Load and integrate drug-target interactions from multiple sources.

    Args:
        chembl_sqlite: Path to ChEMBL v35 SQLite database.
        pdsp_csv: Path to PDSP Ki database CSV export.
        dgidb_tsv: Path to DGIdb interactions TSV download.
        gene_id_converter: Initialised converter for gene ID mapping.
        sources: Which target-family sources to load (subset of
            ``{"chembl", "pdsp", "dgidb"}``).  Defaults to
            ``["chembl"]``.
        min_pchembl: Minimum pChEMBL value for ChEMBL filtering.
        max_phase_filter: Minimum clinical phase for ChEMBL filtering.
        target_type_filter: ChEMBL target_type whitelist.
        chembl_scope: ``"mechanism_only"`` (default) or
            ``"mechanism_or_affinity"``.
        unichem_mapping: Path to UniChem src1->src22 (ChEMBL->PubChem CID)
            mapping file.  If provided, populates ``drug_pubchem_cid``.
        barrier_labels: Path to the pinned B3DB classification file.  The
            barrier columns are written whatever this is: ChEMBL supplies the
            measured ratios and the calculated score, and this file supplies
            only the curated label, which is matched on ``drug_pubchem_cid``
            and so needs *unichem_mapping* as well to reach anything.
        parent_salt_unification: When ``True`` (default) and ChEMBL is
            in ``sources``, child / salt CIDs are collapsed onto their
            parent CID before drug-gene dedup. See.
        expression_sources: Optional list of expression-perturbation
            sources to additionally load.  Subset of
            ``{"creeds", "dsigdb"}``.  Strictly disjoint from
            *sources* - kwarg-only to make accidental cross-mixing
            obvious at call sites.
        creeds_path: Path to ``single_drug_perturbations-v1.0.json``
            (required iff ``"creeds" in expression_sources``).
        dsigdb_path: Path to the DSigDB D3 file (required iff
            ``"dsigdb" in expression_sources``).
        annotate_dgidb_sources: Add the ``dgidb_sources`` column (see
            :func:`merge_sources`); no other column changes.

    Returns:
        Unified :class:`DrugTargetRecord` DataFrame.

    Raises:
        FileNotFoundError: If a required database file is missing.
        RuntimeError: If no records survive filtering.
        ValueError: If *sources* and *expression_sources* overlap.
    """
    if sources is None:
        sources = ["chembl"]
    if target_type_filter is None:
        target_type_filter = ["SINGLE PROTEIN"]

    # Defence-in-depth disjoint-set check at the
    # function boundary.  The Pydantic schema already enforces this at
    # config-load time, but programmatic callers (tests, ad-hoc
    # scripts) may bypass the schema.
    if expression_sources is None:
        expression_sources = []
    overlap = set(sources) & set(expression_sources)
    if overlap:
        raise ValueError(
            f"sources and expression_sources must be disjoint; "
            f"got overlap: {sorted(overlap)}"
        )

    dataframes: dict[str, pd.DataFrame] = {}

    if "chembl" in sources:
        if chembl_sqlite is None:
            raise FileNotFoundError(
                "ChEMBL SQLite path required when 'chembl' is in sources"
            )
        chembl_sqlite = check_file_exists(chembl_sqlite, label="ChEMBL SQLite")
        dataframes["chembl"] = load_chembl(
            sqlite_path=chembl_sqlite,
            gene_id_converter=gene_id_converter,
            min_pchembl=min_pchembl,
            max_phase_filter=max_phase_filter,
            target_type_filter=target_type_filter,
            chembl_scope=chembl_scope,
        )

    if "pdsp" in sources:
        if pdsp_csv is None:
            raise FileNotFoundError(
                "PDSP CSV path required when 'pdsp' is in sources"
            )
        pdsp_csv = check_file_exists(pdsp_csv, label="PDSP Ki database")
        dataframes["pdsp"] = load_pdsp(
            pdsp_csv=pdsp_csv,
            gene_id_converter=gene_id_converter,
        )

    if "dgidb" in sources:
        if dgidb_tsv is None:
            raise FileNotFoundError(
                "DGIdb TSV path required when 'dgidb' is in sources"
            )
        dgidb_tsv = check_file_exists(dgidb_tsv, label="DGIdb interactions")
        dataframes["dgidb"] = load_dgidb(
            interactions_tsv=dgidb_tsv,
            gene_id_converter=gene_id_converter,
        )

    # Expression-perturbation sources. These are
    # opt-in (gated by DrugEnrichmentConfig.enable_expression_enrichment
    # at the workflow level) and produce TARGETS+EXPR data only when
    # the caller passes a non-empty *expression_sources* list.
    if "creeds" in expression_sources:
        if creeds_path is None:
            raise FileNotFoundError(
                "creeds_path required when 'creeds' is in expression_sources"
            )
        creeds_path = check_file_exists(creeds_path, label="CREEDS perturbations")
        dataframes["creeds"] = load_creeds(
            creeds_json=creeds_path,
            gene_id_converter=gene_id_converter,
        )

    if "dsigdb" in expression_sources:
        if dsigdb_path is None:
            raise FileNotFoundError(
                "dsigdb_path required when 'dsigdb' is in expression_sources"
            )
        dsigdb_path = check_file_exists(dsigdb_path, label="DSigDB D3")
        dataframes["dsigdb"] = load_dsigdb(
            dsigdb_path=dsigdb_path,
            gene_id_converter=gene_id_converter,
        )

    if not dataframes:
        raise RuntimeError("No drug-target sources loaded")

    for name, df in dataframes.items():
        logger.info("Source '%s': %d records loaded", name, len(df))

    # Build the ChEMBL synonym index once (only when ChEMBL is in the
    # source set).  This adds a small SQLite reopen + scan (~6 s on
    # ChEMBL 35) that we accept rather than mutating ``load_chembl``'s
    # public return type, which has broad blast radius across tests,
    # CLI mocks, and Snakemake invocations.  Passes the loaded chembl
    # CIDs as ``extra_cids`` so the parent map covers all drug
    # rows it will canonicalize, not just the candidate-name subset
    # (~75% of redundancy contributors live outside the candidate set
    # on real ChEMBL 35).
    chembl_name_index: Optional[ChemblNameIndex] = None
    if "chembl" in sources and chembl_sqlite is not None:
        try:
            loaded_chembl_cids: Optional[set[str]] = None
            if "chembl" in dataframes and not dataframes["chembl"].empty:
                loaded_chembl_cids = set(
                    dataframes["chembl"]["drug_chembl_id"]
                    .dropna().astype(str).unique()
                )
            chembl_name_index = load_chembl_synonym_index(
                chembl_sqlite,
                extra_cids=loaded_chembl_cids,
            )
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning(
                "Failed to build ChEMBL synonym index (%s); "
                "DGIdb name fallback, ATC propagation, and parent/salt "
                "unification will be no-ops",
                exc,
            )
            chembl_name_index = None

    # Every ChEMBL measurement the pair query could have used, for the
    # per-pair affinity reduction (records 050, 051).  It is read with the
    # same parent map the rows are rewritten with, so a measurement and its
    # pair agree on the drug identifier; without the index, or with
    # unification off, neither side is rewritten.
    affinity_measurements: Optional[pd.DataFrame] = None
    if "chembl" in sources and chembl_sqlite is not None:
        parent_map = None
        if chembl_name_index is not None and parent_salt_unification:
            parent_map = chembl_name_index.parent_chembl_id_of_cid
        affinity_measurements = load_affinity_measurements(
            chembl_sqlite,
            gene_id_converter,
            target_type_filter=target_type_filter,
            parent_map=parent_map,
            min_pchembl=min_pchembl,
        )

    result = merge_sources(
        dataframes,
        gene_id_converter=gene_id_converter,
        chembl_name_index=chembl_name_index,
        parent_salt_unification=parent_salt_unification,
        annotate_dgidb_sources=annotate_dgidb_sources,
        affinity_measurements=affinity_measurements,
    )

    if result.empty:
        raise RuntimeError(
            "No drug-target records survived integration. "
            "Check source files and filter parameters."
        )

    if unichem_mapping is not None:
        uc_path = Path(unichem_mapping)
        if uc_path.exists():
            uc_map = _parse_unichem_mapping(uc_path)
            result = _enrich_pubchem_cid(result, uc_map)
        else:
            logger.warning(
                "UniChem mapping file not found (%s); "
                "drug_pubchem_cid will remain empty",
                uc_path,
            )

    # What is known about each drug's brain delivery, by quantity and source
    # (records 055 to 058). After the UniChem enrichment, not inside
    # merge_sources beside the identity annotation, because the curated label
    # is matched on drug_pubchem_cid and that column is filled here: run any
    # earlier and every measured column would fill while the label matched
    # nothing, with no error anywhere to say so.
    #
    # Additive only. Nothing in the pipeline reads these columns, and no
    # existing column is touched, so no result moves (criterion A11).
    result = _annotate_barrier(
        result,
        chembl_sqlite=chembl_sqlite if "chembl" in sources else None,
        chembl_name_index=chembl_name_index,
        barrier_labels=barrier_labels,
    )

    errors = validate_dataframe(result, "DrugTargetRecord")
    if errors:
        logger.warning(
            "DrugTargetRecord validation found %d issue(s); "
            "proceeding with available data",
            len(errors),
        )

    logger.info(
        "Drug-target integration complete: %d records, %d unique drugs, "
        "%d unique genes, sources=%s",
        len(result),
        result["drug_chembl_id"].nunique(),
        result["gene_symbol"].nunique(),
        list(result["source"].unique()),
    )
    return result


# ---------------------------------------------------------------------------
# ChEMBL source (primary)
# ---------------------------------------------------------------------------

_CHEMBL_QUERY_MECHANISMS = """\
SELECT
    md.molregno             AS _molregno,
    md.chembl_id            AS drug_chembl_id,
    md.pref_name            AS drug_name,
    md.max_phase,
    md.molecule_type,
    cs.standard_inchi_key   AS drug_inchikey,
    cs.canonical_smiles     AS drug_smiles,
    dm.mechanism_of_action,
    dm.action_type          AS interaction_type,
    td.pref_name            AS target_name,
    td.target_type,
    cseq.accession          AS uniprot_id,
    dw.warning_type         AS withdrawal_reason,
    atc_agg.atc_codes_raw,
    di_agg.indications_raw
FROM molecule_dictionary md
JOIN molecule_hierarchy mh ON md.molregno = mh.molregno
LEFT JOIN compound_structures cs ON mh.parent_molregno = cs.molregno
LEFT JOIN drug_mechanism dm ON md.molregno = dm.molregno
LEFT JOIN target_dictionary td ON dm.tid = td.tid
LEFT JOIN target_components tc ON td.tid = tc.tid
LEFT JOIN component_sequences cseq ON tc.component_id = cseq.component_id
LEFT JOIN (
    SELECT d.molregno, GROUP_CONCAT(d.level5, '|') AS atc_codes_raw
    FROM (
        SELECT DISTINCT molregno, level5
        FROM molecule_atc_classification
        WHERE level5 IS NOT NULL
    ) d
    GROUP BY d.molregno
) atc_agg ON md.molregno = atc_agg.molregno
LEFT JOIN (
    SELECT d.molregno, GROUP_CONCAT(d.mesh_heading, '|') AS indications_raw
    FROM (
        SELECT DISTINCT molregno, mesh_heading
        FROM drug_indication
        WHERE mesh_heading IS NOT NULL
    ) d
    GROUP BY d.molregno
) di_agg ON md.molregno = di_agg.molregno
LEFT JOIN drug_warning dw ON md.molregno = dw.molregno
WHERE td.target_type IN ({target_types})
  AND td.organism = 'Homo sapiens'
GROUP BY md.chembl_id, dm.mec_id, cseq.accession
"""

_CHEMBL_QUERY_PARENT_ATC = """\
SELECT d.molregno, GROUP_CONCAT(d.level5, '|') AS parent_atc_raw
FROM (
    SELECT DISTINCT mh.molregno, mac.level5
    FROM molecule_hierarchy mh
    JOIN molecule_atc_classification mac ON mh.parent_molregno = mac.molregno
    WHERE mac.level5 IS NOT NULL
      AND mh.molregno != mh.parent_molregno
) d
GROUP BY d.molregno
"""

_CHEMBL_QUERY_PARENT_INDICATIONS = """\
SELECT d.molregno, GROUP_CONCAT(d.mesh_heading, '|') AS parent_indications_raw
FROM (
    SELECT DISTINCT mh.molregno, di.mesh_heading
    FROM molecule_hierarchy mh
    JOIN drug_indication di ON mh.parent_molregno = di.molregno
    WHERE di.mesh_heading IS NOT NULL
      AND mh.molregno != mh.parent_molregno
) d
GROUP BY d.molregno
"""

_CHEMBL_QUERY_AFFINITIES = """\
SELECT
    md.chembl_id,
    md.pref_name             AS drug_name,
    md.max_phase,
    cseq.accession           AS uniprot_id,
    act.standard_type        AS affinity_type,
    act.standard_value       AS affinity_value,
    act.standard_units       AS affinity_unit,
    act.pchembl_value
FROM activities act
JOIN assays a ON act.assay_id = a.assay_id
JOIN target_dictionary td ON a.tid = td.tid
JOIN target_components tc ON td.tid = tc.tid
JOIN component_sequences cseq ON tc.component_id = cseq.component_id
JOIN molecule_dictionary md ON act.molregno = md.molregno
WHERE act.standard_type IN ('Ki', 'IC50', 'EC50', 'Kd')
  AND act.standard_units = 'nM'
  AND act.pchembl_value IS NOT NULL
  AND act.data_validity_comment IS NULL
  AND td.target_type IN ({target_types})
  AND td.organism = 'Homo sapiens'
ORDER BY md.chembl_id, cseq.accession, act.pchembl_value DESC
"""


def _build_chembl_annotation_dicts(
    conn: sqlite3.Connection,
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Build drug-level (chembl_id-keyed) ATC and indication dictionaries.

    Self+parent semantics: for each ``chembl_id`` the value is the union of
    annotations attached to (a) the drug's own ``molregno`` and (b) its
    ``parent_molregno`` via ``molecule_hierarchy`` (when present).  This
    matches the existing row-level direct + parent-aware logic but is
    applied at the drug level so it reaches affinity-only rows that lose
    ``_molregno`` during the outer merge in :func:`_join_mechanism_affinity`.

    Drugs with no annotation in either anchor are simply omitted from the
    returned dict so ``dict.get(chembl_id)`` returns ``None``, preserving
    the ``Optional[list[str]]`` schema contract on ``DrugTargetRecord``.

    Sibling propagation (and reverse child->parent propagation) is
    intentionally out of scope here; the inverted cases in ChEMBL 35
    are rare and exclusively non-psychiatric.
    """
    atc_df = pd.read_sql_query(
        "SELECT molregno, level5 FROM molecule_atc_classification "
        "WHERE level5 IS NOT NULL",
        conn,
    )
    if atc_df.empty:
        direct_atc: dict[int, set[str]] = {}
    else:
        direct_atc = (
            atc_df.groupby("molregno")["level5"].agg(set).to_dict()
        )

    ind_df = pd.read_sql_query(
        "SELECT molregno, mesh_heading FROM drug_indication "
        "WHERE mesh_heading IS NOT NULL",
        conn,
    )
    if ind_df.empty:
        direct_ind: dict[int, set[str]] = {}
    else:
        direct_ind = (
            ind_df.groupby("molregno")["mesh_heading"].agg(set).to_dict()
        )

    if not direct_atc and not direct_ind:
        return {}, {}

    map_df = pd.read_sql_query(
        """
        SELECT md.molregno, md.chembl_id, mh.parent_molregno
        FROM molecule_dictionary md
        LEFT JOIN molecule_hierarchy mh ON md.molregno = mh.molregno
        """,
        conn,
    )

    relevant_mols = set(direct_atc) | set(direct_ind)
    if relevant_mols:
        mask = (
            map_df["molregno"].isin(relevant_mols)
            | map_df["parent_molregno"].isin(relevant_mols)
        )
        map_df = map_df[mask]

    chembl_to_atc: dict[str, list[str]] = {}
    chembl_to_ind: dict[str, list[str]] = {}

    for cid, m, p in zip(
        map_df["chembl_id"].to_numpy(),
        map_df["molregno"].to_numpy(),
        map_df["parent_molregno"].to_numpy(),
    ):
        if cid is None or pd.isna(cid):
            continue
        if pd.isna(m):
            continue
        anchors: set[int] = {int(m)}
        if pd.notna(p):
            anchors.add(int(p))

        atc_codes: set[str] = set()
        ind_terms: set[str] = set()
        for k in anchors:
            atc_codes |= direct_atc.get(k, set())
            ind_terms |= direct_ind.get(k, set())

        if atc_codes:
            chembl_to_atc[str(cid)] = sorted(atc_codes)
        if ind_terms:
            chembl_to_ind[str(cid)] = sorted(ind_terms)

    logger.info(
        "ChEMBL annotation dicts built: %d drugs with ATC, %d with indications",
        len(chembl_to_atc), len(chembl_to_ind),
    )

    return chembl_to_atc, chembl_to_ind


# ---------------------------------------------------------------------------
# Synonym index for cross-source drug-ID resolution
# ---------------------------------------------------------------------------


_TIER_PREF = "pref"
_TIER_SYN = "syn"
_TIER_WHO = "who"
_TIERS = (_TIER_PREF, _TIER_SYN, _TIER_WHO)


@dataclass(frozen=True)
class DrugIdentity:
    """What ChEMBL says a drug *is*, read from its parent molecule.

    One of these per ``chembl_id``, so every row of a drug carries the same
    description whatever source the row came from. The structure and the
    molecule type are the parent's, because a salt and its parent are the
    same drug; the two warning flags are the parent family's, so a warning
    recorded against a salt marks the parent too.

    ``is_withdrawn`` is true only for a withdrawal. ChEMBL records two kinds
    of safety warning and a boxed warning is the commoner of them (1,136 rows
    against 540 in ChEMBL 35); a drug carrying one stays on the market, so
    reporting it as withdrawn misstates it.
    """

    inchikey: Optional[str] = None
    smiles: Optional[str] = None
    molecule_type: Optional[str] = None
    #: The parent's own ``molecule_dictionary.max_phase``, before the
    #: loader's cast. ``None`` when ChEMBL records none.
    max_phase: Optional[float] = None
    is_withdrawn: bool = False
    has_boxed_warning: bool = False


@dataclass(frozen=True)
class ChemblNameIndex:
    """Tiered ChEMBL name index for cross-source drug-ID resolution.

    Built once per loader run and consumed by
    :func:`_match_dgidb_to_chembl` and
    :func:`_propagate_chembl_atc_to_remapped`.  The three tiers
    correspond to ChEMBL tables in descending precedence:
    ``molecule_dictionary.pref_name``,
    ``molecule_synonyms.synonyms``, and
    ``atc_classification.who_name``.

    Each tier carries:

    * ``tier_resolved[tier]``: normalized key -> unique ``chembl_id``.
      For ambiguous keys, intra-tier parent-collapse may resolve them;
      otherwise the key is omitted from this map.
    * ``tier_candidates[tier]``: normalized key -> set of candidate
      ``chembl_id`` values (preserves the raw ambiguity so the
      resolver can apply parent-consistent rescue across tiers).

    Plus shared fields:

    * ``parent_of_cid``: ``chembl_id`` -> ``parent_molregno`` (or
      ``None`` if the molecule has no hierarchy entry).
    * ``parent_chembl_id_of_cid``: ``chembl_id`` -> parent ``chembl_id``
      (with self-parent as fallback when no hierarchy edge exists).
      Used by parent/salt unification to canonicalize child
      and salt CIDs to their parent compound's CID before drug-gene
      dedup.  Built over the union of (a) name-index candidate CIDs
      and (b) any ``extra_cids`` passed to
      :func:`load_chembl_synonym_index` (typically the loaded
      pharmacology rows from :func:`load_chembl`), so coverage scales
      with what is actually being canonicalized rather than what is
      name-annotated. See.
    * ``chembl_to_atc`` / ``chembl_to_ind``: drug-level dicts from
      :func:`_build_chembl_annotation_dicts`, used to propagate ATC
      and indications to remapped DGIdb (and any future) rows whose
      ``drug_chembl_id`` resolves to a real ChEMBL drug but whose
      pharmacology was not loaded under the current scope.
    """

    tier_resolved: dict[str, dict[str, str]]
    tier_candidates: dict[str, dict[str, set[str]]]
    parent_of_cid: dict[str, Optional[int]]
    parent_chembl_id_of_cid: dict[str, str]
    chembl_to_atc: dict[str, list[str]]
    chembl_to_ind: dict[str, list[str]]
    #: ``chembl_id`` -> ``molecule_dictionary.max_phase``, for molecules that
    #: record one. Used by :func:`_match_pdsp_to_chembl` to decide which
    #: molecule a drug name shared by several of them means. Read from the
    #: molecule's own record rather than from a loaded row, because a salt's
    #: row can carry a phase of its own. Empty when the index is built
    #: without it, in which case no name can have a strictly highest phase
    #: and every shared name is refused.
    max_phase_of_cid: dict[str, float] = field(default_factory=dict)
    #: ``chembl_id`` -> :class:`DrugIdentity`, read from the parent molecule
    #: so a drug describes itself the same way on every row whatever source
    #: the row came from (record 054). Empty when the index is built without
    #: it, in which case :func:`annotate_drug_identity` is a no-op and the
    #: table keeps whatever the queries put on each row.
    identity_of_cid: dict[str, DrugIdentity] = field(default_factory=dict)


def _collapse_to_parent(
    cids: set[str],
    parent_of_cid: dict[str, Optional[int]],
    molregno_to_cid: dict[int, str],
) -> Optional[str]:
    """Pure dict-lookup parent-collapse logic.

    If ``cids`` has a single element, return it.  Otherwise, try to
    fold them onto a single ``parent_molregno`` whose ``chembl_id`` is
    known, and return that parent's ``chembl_id``.  Returns ``None`` if
    any candidate has no parent or the candidates span multiple
    parents.
    """
    if not cids:
        return None
    if len(cids) == 1:
        return next(iter(cids))
    parents: set[int] = set()
    for c in cids:
        p = parent_of_cid.get(c)
        if p is None:
            return None
        parents.add(int(p))
    if len(parents) != 1:
        return None
    parent = next(iter(parents))
    return molregno_to_cid.get(parent)


def _query_in_chunks(
    conn: sqlite3.Connection,
    query_template: str,
    params_list: list,
    chunk_size: int = 500,
) -> pd.DataFrame:
    """Run a ``SELECT ... WHERE col IN ({placeholders})`` query in safe chunks.

    SQLite has a per-statement variable limit
    (``SQLITE_MAX_VARIABLE_NUMBER``: default 999 on ≤3.31, 32766 on
    ≥3.32).  ChEMBL 35's candidate molregno set is ~100k entries
    (48,688 pref + 89,341 syn + 3,498 who, with overlap), which
    exceeds the default limit on every modern SQLite build and
    raises ``sqlite3.OperationalError: too many SQL variables``.

    This helper splits ``params_list`` into batches no larger than
    ``chunk_size``, executes the query for each batch, and concatenates
    the results.  ``chunk_size=500`` is well below all default limits
    in the wild and adds <100 ms of total overhead on a ~100k-entry
    list (sub-millisecond per chunk × ~200 chunks).

    The input is deduplicated once (order-preserving via
    ``dict.fromkeys``) before chunking.  This is semantically harmless
    because ``IN`` is set-semantic, and avoids wasted queries +
    duplicate rows if a caller passes a non-deduped list.

    ``query_template`` must contain a single ``{placeholders}`` token
    (formatted as ``"?,?,?"``); the helper substitutes the per-chunk
    placeholder string before execution.

    Returns an empty :class:`pandas.DataFrame` when ``params_list`` is
    empty (no SQLite call issued).
    """
    if not params_list:
        return pd.DataFrame()
    deduped = list(dict.fromkeys(params_list))
    chunks: list[pd.DataFrame] = []
    for i in range(0, len(deduped), chunk_size):
        batch = deduped[i:i + chunk_size]
        sql = query_template.format(placeholders=",".join("?" * len(batch)))
        chunks.append(pd.read_sql_query(sql, conn, params=batch))
    if not chunks:
        return pd.DataFrame()
    return pd.concat(chunks, ignore_index=True)


def _build_drug_identity(
    conn: sqlite3.Connection,
    parent_molregno_of_cid: dict[str, int],
) -> dict[str, DrugIdentity]:
    """Read each drug's structure, type, phase and warnings from its parent.

    ``parent_molregno_of_cid`` maps every ``chembl_id`` that can reach the
    table to the molregno whose record describes it, which is the parent
    molecule's where there is a hierarchy edge and the molecule's own where
    there is not.

    Three reads, all keyed on that molregno: ``molecule_dictionary`` for the
    molecule type and the phase, ``compound_structures`` for the InChIKey and
    the SMILES, and ``drug_warning`` through ``molecule_hierarchy`` so a
    warning recorded against any member of the family reaches the parent.
    Each is chunked, because the molregno set runs to six figures on ChEMBL
    35 and SQLite caps the variables in one statement.

    A drug ChEMBL has nothing to say about is left out of the returned
    mapping rather than given an empty :class:`DrugIdentity`, so a caller can
    tell "no record" from "a record that says nothing".
    """
    if not parent_molregno_of_cid:
        return {}

    molregnos = sorted(set(parent_molregno_of_cid.values()))
    have = {
        str(row[0])
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        )
    }

    def _read(tables: tuple[str, ...], query: str, what: str) -> pd.DataFrame:
        """Run a chunked read, or log and skip when a table is not there.

        A trimmed ChEMBL export, and every minimal fixture, can be missing
        the structure or warning tables. Each field this reads is
        independent, so a missing table costs that field and nothing else.
        """
        missing = [t for t in tables if t not in have]
        if missing:
            logger.info(
                "ChEMBL export has no %s table, so %s is not read; "
                "rows keep whatever their own query gave them",
                " or ".join(missing), what,
            )
            return pd.DataFrame()
        return _query_in_chunks(conn, query, molregnos)

    info = _read(
        ("molecule_dictionary",),
        "SELECT molregno, molecule_type, max_phase FROM molecule_dictionary "
        "WHERE molregno IN ({placeholders})",
        "the molecule type and the clinical phase",
    )
    struct = _read(
        ("compound_structures",),
        "SELECT molregno, standard_inchi_key, canonical_smiles "
        "FROM compound_structures WHERE molregno IN ({placeholders})",
        "the structure and the InChIKey",
    )
    # The warning's own molregno may be a salt's; the family it belongs to is
    # its parent's. Molecules with no hierarchy row are their own parent, and
    # the COALESCE keeps them.
    warn = _read(
        ("drug_warning", "molecule_hierarchy"),
        "SELECT COALESCE(mh.parent_molregno, dw.molregno) AS molregno, "
        "       dw.warning_type "
        "FROM drug_warning dw "
        "LEFT JOIN molecule_hierarchy mh ON mh.molregno = dw.molregno "
        "WHERE COALESCE(mh.parent_molregno, dw.molregno) IN ({placeholders})",
        "the withdrawal and boxed-warning flags",
    )

    types: dict[int, Optional[str]] = {}
    phases: dict[int, Optional[float]] = {}
    if not info.empty:
        for m, mt, ph in zip(info["molregno"], info["molecule_type"],
                             info["max_phase"]):
            if pd.isna(m):
                continue
            types[int(m)] = None if mt is None or pd.isna(mt) else str(mt)
            phases[int(m)] = None if pd.isna(ph) else float(ph)

    keys: dict[int, Optional[str]] = {}
    smiles: dict[int, Optional[str]] = {}
    if not struct.empty:
        for m, k, s in zip(struct["molregno"], struct["standard_inchi_key"],
                           struct["canonical_smiles"]):
            if pd.isna(m):
                continue
            keys[int(m)] = None if k is None or pd.isna(k) else str(k)
            smiles[int(m)] = None if s is None or pd.isna(s) else str(s)

    withdrawn: set[int] = set()
    boxed: set[int] = set()
    if not warn.empty:
        for m, wt in zip(warn["molregno"], warn["warning_type"]):
            if pd.isna(m) or wt is None or pd.isna(wt):
                continue
            if str(wt) == "Withdrawn":
                withdrawn.add(int(m))
            elif str(wt) == "Black Box Warning":
                boxed.add(int(m))

    known = set(types) | set(keys) | withdrawn | boxed
    identity: dict[str, DrugIdentity] = {}
    for cid, molregno in parent_molregno_of_cid.items():
        if molregno not in known:
            continue
        identity[cid] = DrugIdentity(
            inchikey=keys.get(molregno),
            smiles=smiles.get(molregno),
            molecule_type=types.get(molregno),
            max_phase=phases.get(molregno),
            is_withdrawn=molregno in withdrawn,
            has_boxed_warning=molregno in boxed,
        )

    logger.info(
        "ChEMBL drug identity: %d/%d drugs described, %d with an InChIKey, "
        "%d with a structure, %d withdrawn, %d with a boxed warning",
        len(identity), len(parent_molregno_of_cid),
        sum(1 for d in identity.values() if d.inchikey),
        sum(1 for d in identity.values() if d.smiles),
        sum(1 for d in identity.values() if d.is_withdrawn),
        sum(1 for d in identity.values() if d.has_boxed_warning),
    )
    return identity


def _build_chembl_synonym_index(
    conn: sqlite3.Connection,
    extra_cids: Optional[Iterable[str]] = None,
) -> ChemblNameIndex:
    """Build a tiered name -> ``chembl_id`` index from a ChEMBL connection.

    Pulls three tiers (``pref_name``, ``synonyms``, ``who_name``) and
    builds, for each tier independently:

    * a candidate map (key -> ``set[chembl_id]``) keeping every raw
      candidate per normalized key, and
    * a resolved map (key -> ``chembl_id``) where multi-candidate keys
      are reduced via :func:`_collapse_to_parent`.

    Also builds:

    * a ``parent_of_cid`` dict scoped to the union of all
      tier-candidate molregnos plus the parents they point to (so the
      ``molecule_hierarchy`` scan stays small even though the table
      itself is millions of rows in ChEMBL 35),
    * a derived ``parent_chembl_id_of_cid`` dict mapping each known
      ``chembl_id`` to its parent's ``chembl_id`` (self-parent
      fallback when no hierarchy edge exists), used by parent/salt
      unification to
      canonicalize salt/child CIDs before drug-gene dedup, and
    * the same drug-level ``chembl_to_atc`` / ``chembl_to_ind`` dicts
      used by the mechanism+affinity merge (rebuilt here from the same
      connection so the
      index is self-contained).

    Parameters
    ----------
    extra_cids :
        Optional iterable of additional ``chembl_id`` strings to
        extend the parent mapping over.  The candidate-scoped
        coverage above only includes molecules with ``pref_name``,
        ``synonyms``, or ``who_name`` (~100k of ~2.5M molecules in
        ChEMBL 35), which misses the bulk of unlabeled bioassay
        compounds loaded by :func:`load_chembl`.  Pass the loaded
        chembl ``drug_chembl_id`` set here to ensure the parent/salt
        parent/salt canonicalization covers all rows it will
        actually rewrite.  Missing CIDs degrade gracefully to
        self-parent (the canonicalization helper treats unknown
        CIDs as already-canonical). See.
    """
    pref = pd.read_sql_query(
        "SELECT molregno, chembl_id, pref_name, max_phase "
        "FROM molecule_dictionary "
        "WHERE pref_name IS NOT NULL AND chembl_id IS NOT NULL",
        conn,
    )
    syn = pd.read_sql_query(
        "SELECT md.molregno, md.chembl_id, ms.synonyms "
        "FROM molecule_synonyms ms "
        "JOIN molecule_dictionary md ON md.molregno = ms.molregno "
        "WHERE ms.synonyms IS NOT NULL AND md.chembl_id IS NOT NULL",
        conn,
    )
    # WHO names live on atc_classification rows, joined to molecules
    # via molecule_atc_classification.
    who = pd.read_sql_query(
        "SELECT md.molregno, md.chembl_id, ac.who_name "
        "FROM atc_classification ac "
        "JOIN molecule_atc_classification mac ON mac.level5 = ac.level5 "
        "JOIN molecule_dictionary md ON md.molregno = mac.molregno "
        "WHERE ac.who_name IS NOT NULL AND md.chembl_id IS NOT NULL",
        conn,
    )

    candidate_molregnos: set[int] = (
        set(pref["molregno"].astype(int).tolist())
        | set(syn["molregno"].astype(int).tolist())
        | set(who["molregno"].astype(int).tolist())
    )

    # Build candidate-scoped parent_molregno map.
    parent_of_molregno: dict[int, Optional[int]] = {}
    if candidate_molregnos:
        # Pull only hierarchy rows whose molregno is in our candidate
        # set.  This is much cheaper than scanning the full table
        # (millions of rows in ChEMBL 35).  Chunked via
        # ``_query_in_chunks`` to avoid SQLite's per-statement
        # ``SQLITE_MAX_VARIABLE_NUMBER`` limit (32766 on 3.32+, 999 on
        # older builds), which the candidate set blows past on real
        # ChEMBL 35 data.
        hier = _query_in_chunks(
            conn,
            "SELECT molregno, parent_molregno FROM molecule_hierarchy "
            "WHERE molregno IN ({placeholders})",
            list(candidate_molregnos),
        )
        if not hier.empty:
            for m, p in zip(
                hier["molregno"].to_numpy(),
                hier["parent_molregno"].to_numpy(),
            ):
                if pd.isna(m):
                    continue
                parent_of_molregno[int(m)] = None if pd.isna(p) else int(p)

    # We need molregno -> chembl_id for every parent_molregno that
    # appears as a parent of any candidate (plus the candidates
    # themselves).  Gather chembl_ids for parent molregnos that are
    # not already known.
    molregno_to_cid: dict[int, str] = {}
    for df in (pref, syn, who):
        for m, c in zip(df["molregno"].to_numpy(), df["chembl_id"].to_numpy()):
            if pd.isna(m) or c is None:
                continue
            molregno_to_cid.setdefault(int(m), str(c))

    parents_needed = {
        p for p in parent_of_molregno.values() if p is not None
    }
    missing_parents = parents_needed - set(molregno_to_cid)
    if missing_parents:
        # Chunked for the same SQL-variable-limit reason as the
        # hierarchy query above.
        extra = _query_in_chunks(
            conn,
            "SELECT molregno, chembl_id FROM molecule_dictionary "
            "WHERE molregno IN ({placeholders})",
            list(missing_parents),
        )
        if not extra.empty:
            for m, c in zip(
                extra["molregno"].to_numpy(),
                extra["chembl_id"].to_numpy(),
            ):
                if pd.isna(m) or c is None:
                    continue
                molregno_to_cid.setdefault(int(m), str(c))

    parent_of_cid: dict[str, Optional[int]] = {}
    for m, c in molregno_to_cid.items():
        # parent_of_cid maps cid -> parent_molregno (could be self,
        # could be different molregno, could be None).  Default to
        # self when no hierarchy row exists (matches ChEMBL's implicit
        # "parent is itself" assumption for terminal molecules).
        p = parent_of_molregno.get(m, m)
        parent_of_cid[c] = p

    # Extend parent_of_cid + molregno_to_cid for any CIDs the
    # caller passes in extra_cids that are not already covered by the
    # candidate set.  Without this extension, parent/salt
    # canonicalization in _canonicalize_to_parent_chembl_id would
    # silently miss ~70% of the redundancy contributors in real
    # chembl-source loads.
    n_extra_requested = 0
    n_extra_resolved = 0
    if extra_cids is not None:
        extras_to_resolve = {
            str(c) for c in extra_cids if c
        } - set(parent_of_cid)
        n_extra_requested = len(extras_to_resolve)
        if extras_to_resolve:
            extra_md = _query_in_chunks(
                conn,
                "SELECT molregno, chembl_id FROM molecule_dictionary "
                "WHERE chembl_id IN ({placeholders})",
                list(extras_to_resolve),
            )
            extra_cid_to_mol: dict[str, int] = {}
            if not extra_md.empty:
                for m, c in zip(
                    extra_md["molregno"].to_numpy(),
                    extra_md["chembl_id"].to_numpy(),
                ):
                    if pd.isna(m) or c is None:
                        continue
                    extra_cid_to_mol[str(c)] = int(m)
                    molregno_to_cid.setdefault(int(m), str(c))

            extra_mols = list(extra_cid_to_mol.values())
            if extra_mols:
                extra_hier = _query_in_chunks(
                    conn,
                    "SELECT molregno, parent_molregno FROM molecule_hierarchy "
                    "WHERE molregno IN ({placeholders})",
                    extra_mols,
                )
                if not extra_hier.empty:
                    for m, p in zip(
                        extra_hier["molregno"].to_numpy(),
                        extra_hier["parent_molregno"].to_numpy(),
                    ):
                        if pd.isna(m):
                            continue
                        parent_of_molregno[int(m)] = (
                            None if pd.isna(p) else int(p)
                        )

                # Resolve any new parent molregnos to chembl_ids.
                new_parents_needed = {
                    p for p in parent_of_molregno.values()
                    if p is not None
                } - set(molregno_to_cid)
                if new_parents_needed:
                    extra_parent_md = _query_in_chunks(
                        conn,
                        "SELECT molregno, chembl_id FROM molecule_dictionary "
                        "WHERE molregno IN ({placeholders})",
                        list(new_parents_needed),
                    )
                    if not extra_parent_md.empty:
                        for m, c in zip(
                            extra_parent_md["molregno"].to_numpy(),
                            extra_parent_md["chembl_id"].to_numpy(),
                        ):
                            if pd.isna(m) or c is None:
                                continue
                            molregno_to_cid.setdefault(int(m), str(c))

            # Add extras to parent_of_cid using the same self-parent
            # fallback as the candidate-set semantics above.
            for cid, mol in extra_cid_to_mol.items():
                p = parent_of_molregno.get(mol, mol)
                parent_of_cid[cid] = p
            n_extra_resolved = len(extra_cid_to_mol)

    # Derive a direct cid -> parent_cid map for fast vectorized
    # lookup in the canonicalization helper.  Self-parent fallback is
    # applied wherever the parent molregno is None or has no
    # chembl_id resolution; this matches the semantic that a
    # molecule with no hierarchy edge is its own parent.
    parent_chembl_id_of_cid: dict[str, str] = {}
    for cid, p_mol in parent_of_cid.items():
        if p_mol is None:
            parent_chembl_id_of_cid[cid] = cid
            continue
        p_cid = molregno_to_cid.get(int(p_mol))
        parent_chembl_id_of_cid[cid] = p_cid if p_cid else cid

    def _build_tier(
        df: pd.DataFrame, name_col: str
    ) -> tuple[dict[str, set[str]], dict[str, str]]:
        candidates: dict[str, set[str]] = defaultdict(set)
        for cid, n in zip(df["chembl_id"].to_numpy(), df[name_col].to_numpy()):
            if cid is None or n is None:
                continue
            try:
                if isinstance(n, float) and pd.isna(n):
                    continue
            except (TypeError, ValueError):
                pass
            k = _normalize_drug_name(n)
            if not k:
                continue
            candidates[k].add(str(cid))
        resolved: dict[str, str] = {}
        for k, cs in candidates.items():
            r = _collapse_to_parent(cs, parent_of_cid, molregno_to_cid)
            if r is not None:
                resolved[k] = r
        return dict(candidates), resolved

    cand_pref, res_pref = _build_tier(pref, "pref_name")
    cand_syn, res_syn = _build_tier(syn, "synonyms")
    cand_who, res_who = _build_tier(who, "who_name")

    # Populate the drug-level annotation dicts with the shared helper, so
    # the index ships with everything
    # ``_propagate_chembl_atc_to_remapped`` needs.
    chembl_to_atc, chembl_to_ind = _build_chembl_annotation_dicts(conn)

    logger.info(
        "ChEMBL synonym index built: pref=%d (resolved=%d), syn=%d (resolved=%d), "
        "who=%d (resolved=%d); parent_of_cid=%d entries "
        "(extra_cids requested=%d, resolved=%d); "
        "parent_chembl_id_of_cid=%d entries; chembl_to_atc=%d",
        len(cand_pref), len(res_pref),
        len(cand_syn), len(res_syn),
        len(cand_who), len(res_who),
        len(parent_of_cid),
        n_extra_requested,
        n_extra_resolved,
        len(parent_chembl_id_of_cid),
        len(chembl_to_atc),
    )

    # What each drug is, from the molecule that describes it (record 054).
    # parent_of_cid already covers the candidate names and every CID the
    # caller passed as extra_cids, which together are the drugs that can
    # carry a ChEMBL identifier in the finished table.
    identity_of_cid = _build_drug_identity(
        conn,
        {cid: m for cid, m in parent_of_cid.items() if m is not None},
    )

    return ChemblNameIndex(
        tier_resolved={
            _TIER_PREF: res_pref,
            _TIER_SYN: res_syn,
            _TIER_WHO: res_who,
        },
        tier_candidates={
            _TIER_PREF: cand_pref,
            _TIER_SYN: cand_syn,
            _TIER_WHO: cand_who,
        },
        parent_of_cid=parent_of_cid,
        parent_chembl_id_of_cid=parent_chembl_id_of_cid,
        chembl_to_atc=chembl_to_atc,
        chembl_to_ind=chembl_to_ind,
        max_phase_of_cid={
            str(cid): float(phase)
            for cid, phase in zip(pref["chembl_id"], pref["max_phase"])
            if pd.notna(phase)
        },
        identity_of_cid=identity_of_cid,
    )


def load_chembl_synonym_index(
    sqlite_path: Path,
    extra_cids: Optional[Iterable[str]] = None,
) -> ChemblNameIndex:
    """Public wrapper around :func:`_build_chembl_synonym_index`.

    Opens its own SQLite connection (the build is read-only) so it
    can be called independently of :func:`load_chembl` without
    affecting that function's contract.

    Parameters
    ----------
    sqlite_path :
        Path to the ChEMBL SQLite database.
    extra_cids :
        Optional iterable of additional ``chembl_id`` strings whose
        parent mapping should be populated (in addition to the
        candidate-scoped molecules).  Pass the loaded chembl
        ``drug_chembl_id`` set here for full parent/salt coverage; see
        :func:`_build_chembl_synonym_index` for details.
        ``None`` (default) preserves previous behavior exactly.
    """
    sqlite_path = check_file_exists(sqlite_path, label="ChEMBL SQLite")
    conn = sqlite3.connect(str(sqlite_path))
    try:
        return _build_chembl_synonym_index(conn, extra_cids=extra_cids)
    finally:
        conn.close()


def _resolve_synonym_index(
    name: object,
    index: ChemblNameIndex,
) -> tuple[Optional[str], str]:
    """Resolve a free-text drug name to a ``chembl_id`` via the index.

    Implements the following decision tree:

    1. Empty / non-stringifiable input -> ``(None, "empty")``.
    2. Tier-1 unique resolution -> ``(cid, "pref")``.
    3. If tier-1 has candidates but did not collapse, build
       ``T1_parents`` (the set of candidate parent_molregnos):

       * If ``T1_parents`` is empty (candidates exist but none have a
         usable parent) -> ``(None, "ambig-no-parents")``; the resolver
         does not fall through to lower tiers.
       * Tier-2 resolved + parent-consistent -> ``(cid, "syn-rescue")``.
       * Tier-2 resolved + parent-inconsistent -> fall through to tier-3
         (a tier-3 hit must still be parent-consistent).
       * Tier-2 ambiguous (candidates exist, no resolved hit) -> block
         tier-3 fallthrough; ``(None, "pref-ambig-blocked")``.
         Symmetric with the tier-1-miss branch's tier-2-ambig rule.
       * Tier-3 resolved + parent-consistent -> ``(cid, "who-rescue")``.
       * Otherwise -> ``(None, "pref-ambig-blocked")``.

    4. If ``k`` was a true tier-1 miss (key not in ``cand_pref``):
       tier 2 unique -> ``(cid, "syn")``; tier-2 ambiguous ->
       ``(None, "syn-ambig-blocked")``; tier 3 unique -> ``(cid, "who")``;
       otherwise ``(None, "miss")``.
    """
    k = _normalize_drug_name(name)
    if not k:
        return None, "empty"

    res_pref = index.tier_resolved[_TIER_PREF]
    res_syn = index.tier_resolved[_TIER_SYN]
    res_who = index.tier_resolved[_TIER_WHO]
    cand_pref = index.tier_candidates[_TIER_PREF]
    cand_syn = index.tier_candidates[_TIER_SYN]
    cand_who = index.tier_candidates[_TIER_WHO]

    if k in res_pref:
        return res_pref[k], "pref"

    # Tier-1 candidates exist but did not collapse: classify the
    # ambiguity.
    if k in cand_pref:
        t1_parents: set[int] = set()
        for c in cand_pref[k]:
            p = index.parent_of_cid.get(c)
            if p is not None:
                t1_parents.add(int(p))
        if not t1_parents:
            # Ambiguous with no usable parents - explicit reject.
            return None, "ambig-no-parents"
        # Tier-2 evaluation:
        #   * resolved hit -> try parent-consistent rescue; if
        #     parent-inconsistent, fall through to tier-3 (lenient,
        #     documented).
        #   * ambiguous candidates (in cand_syn but not res_syn) ->
        #     block tier-3 fallthrough.  Symmetric with the
        #     tier-1-miss branch's "syn-ambig-blocked" rule: if the
        #     synonym tier itself registered an ambiguity on this
        #     name, a tier-3 hit cannot resolve it.
        if k in res_syn:
            cid = res_syn[k]
            psyn = index.parent_of_cid.get(cid)
            if psyn is not None and int(psyn) in t1_parents:
                return cid, "syn-rescue"
            # Parent-inconsistent: fall through to tier-3 below.
        elif k in cand_syn:
            return None, "pref-ambig-blocked"
        # Try tier-3 rescue (parent-consistent).  Reached only when
        # tier-2 truly missed OR tier-2 resolved-but-parent-inconsistent.
        if k in res_who:
            cid = res_who[k]
            pwho = index.parent_of_cid.get(cid)
            if pwho is not None and int(pwho) in t1_parents:
                return cid, "who-rescue"
        return None, "pref-ambig-blocked"

    # True tier-1 miss -> lower tiers may resolve freely.
    if k in res_syn:
        return res_syn[k], "syn"
    if k in cand_syn:
        # Tier-2 ambiguous; do not fall through to tier 3.
        return None, "syn-ambig-blocked"
    if k in res_who:
        return res_who[k], "who"
    return None, "miss"


def load_chembl(
    sqlite_path: Path,
    gene_id_converter: Optional[GeneIDConverter] = None,
    min_pchembl: Optional[float] = None,
    max_phase_filter: Optional[int] = None,
    target_type_filter: list[str] | None = None,
    chembl_scope: str = "mechanism_only",
) -> pd.DataFrame:
    """Query ChEMBL SQLite for drug-target interactions.

    Executes two queries (mechanisms + affinities), joins them, maps
    UniProt accessions to all four gene IDs via *gene_id_converter*.

    Args:
        sqlite_path: Path to ChEMBL SQLite database file.
        gene_id_converter: For UniProt -> Ensembl/Symbol/Entrez mapping.
        min_pchembl: Potency cutoff (e.g. 5.0 = 10 µM).
        max_phase_filter: Minimum clinical phase (0-4).
        target_type_filter: Target type whitelist.
        chembl_scope: ``"mechanism_only"`` (default) or
            ``"mechanism_or_affinity"``.

    Returns:
        DataFrame with ChEMBL drug-target records.
    """
    if target_type_filter is None:
        target_type_filter = ["SINGLE PROTEIN"]

    placeholders = ", ".join(f"'{t}'" for t in target_type_filter)

    logger.info("Querying ChEMBL SQLite: %s", sqlite_path)
    conn = sqlite3.connect(str(sqlite_path))

    try:
        q1 = _CHEMBL_QUERY_MECHANISMS.format(target_types=placeholders)
        logger.info("Running ChEMBL mechanism query...")
        df_mech = pd.read_sql_query(q1, conn)
        logger.info("Mechanism query: %d rows", len(df_mech))

        q2 = _CHEMBL_QUERY_AFFINITIES.format(target_types=placeholders)
        logger.info("Running ChEMBL affinity query...")
        df_aff = pd.read_sql_query(q2, conn)
        logger.info("Affinity query: %d rows", len(df_aff))

        logger.info("Running parent ATC/indication queries...")
        df_parent_atc = pd.read_sql_query(_CHEMBL_QUERY_PARENT_ATC, conn)
        df_parent_ind = pd.read_sql_query(_CHEMBL_QUERY_PARENT_INDICATIONS, conn)
        logger.info(
            "Parent lookups: %d ATC, %d indication rows",
            len(df_parent_atc), len(df_parent_ind),
        )

        chembl_to_atc, chembl_to_ind = _build_chembl_annotation_dicts(conn)
    finally:
        conn.close()

    df_aff_best = _best_affinity_per_pair(df_aff)

    df = _join_mechanism_affinity(df_mech, df_aff_best)

    if "_molregno" in df.columns:
        if not df_parent_atc.empty:
            df = df.merge(df_parent_atc, left_on="_molregno", right_on="molregno", how="left")
            df.drop(columns=["molregno"], inplace=True, errors="ignore")
        if not df_parent_ind.empty:
            df = df.merge(df_parent_ind, left_on="_molregno", right_on="molregno", how="left")
            df.drop(columns=["molregno"], inplace=True, errors="ignore")

    df = _postprocess_chembl(
        df,
        gene_id_converter=gene_id_converter,
        min_pchembl=min_pchembl,
        max_phase_filter=max_phase_filter,
        chembl_scope=chembl_scope,
        chembl_to_atc=chembl_to_atc,
        chembl_to_ind=chembl_to_ind,
    )

    logger.info("ChEMBL loading complete: %d records", len(df))
    return df


def _best_affinity_per_pair(df_aff: pd.DataFrame) -> pd.DataFrame:
    """Keep the highest-potency affinity measurement per molecule and target.

    This decides which rows the mechanism join sees, and so which pairs
    exist at all under ``chembl_scope="mechanism_or_affinity"``; it no
    longer decides the affinity a pair reports, which
    :mod:`repogen.data.drug_affinity` reduces per pair after
    de-duplication over every measurement (records 050, 051).

    Rows tied on pChEMBL are ordered by their own measurement type, value
    and unit rather than by the order they arrived in, so the row that
    survives does not depend on the input order (record 050). Rows that tie on those too are identical in
    every column this keeps.
    """
    if df_aff.empty:
        return df_aff
    tie_cols = [
        c for c in ("affinity_type", "affinity_value", "affinity_unit",
                    "max_phase", "drug_name")
        if c in df_aff.columns
    ]
    sort_cols = ["pchembl_value"] + tie_cols
    return (
        df_aff
        .sort_values(
            sort_cols,
            ascending=[False] + [True] * len(tie_cols),
            kind="stable",
        )
        .drop_duplicates(subset=["chembl_id", "uniprot_id"], keep="first")
        .rename(columns={"chembl_id": "drug_chembl_id"})
    )


def _join_mechanism_affinity(
    df_mech: pd.DataFrame,
    df_aff: pd.DataFrame,
) -> pd.DataFrame:
    """Full outer join of mechanism and affinity data on (drug, target).

    Tags mechanism-provenance rows with ``_from_mechanism=True`` before the
    join so that downstream filtering can distinguish mechanism-only records
    from affinity-only records without relying on field-content heuristics.
    """
    if df_mech.empty and df_aff.empty:
        return pd.DataFrame()

    if df_mech.empty:
        return df_aff.assign(
            mechanism_of_action=pd.NA,
            interaction_type=pd.NA,
            _from_mechanism=False,
        )

    df_mech = df_mech.copy()
    df_mech["_from_mechanism"] = True

    if df_aff.empty:
        return df_mech.assign(
            affinity_type=pd.NA,
            affinity_value=pd.NA,
            affinity_unit=pd.NA,
            pchembl_value=pd.NA,
        )

    aff_cols = ["drug_chembl_id", "uniprot_id", "drug_name", "max_phase",
                "affinity_type", "affinity_value", "affinity_unit",
                "pchembl_value"]
    aff_subset = df_aff[
        [c for c in aff_cols if c in df_aff.columns]
    ].copy()

    merged = df_mech.merge(
        aff_subset,
        on=["drug_chembl_id", "uniprot_id"],
        how="outer",
        suffixes=("", "_aff"),
    )

    for col in ("drug_name", "max_phase"):
        aff_col = f"{col}_aff"
        if aff_col in merged.columns:
            merged[col] = merged[col].fillna(merged[aff_col])
            merged = merged.drop(columns=[aff_col])

    return merged


def _postprocess_chembl(
    df: pd.DataFrame,
    gene_id_converter: Optional[GeneIDConverter] = None,
    min_pchembl: Optional[float] = None,
    max_phase_filter: Optional[int] = None,
    chembl_scope: str = "mechanism_only",
    chembl_to_atc: Optional[dict[str, list[str]]] = None,
    chembl_to_ind: Optional[dict[str, list[str]]] = None,
) -> pd.DataFrame:
    """Clean, filter, and enrich ChEMBL records.

    Args:
        chembl_scope: ``"mechanism_only"`` keeps only mechanism-provenance
            rows (default, backward-compatible).  ``"mechanism_or_affinity"``
            also retains affinity-only compounds.
        chembl_to_atc: Optional drug-level (``chembl_id`` keyed) ATC dict
            built by :func:`_build_chembl_annotation_dicts`.  When provided,
            takes precedence over the legacy ``atc_codes_raw`` /
            ``parent_atc_raw`` columns; this is required to reach
            affinity-only rows that lose ``_molregno`` during the outer
            mechanism+affinity merge.
        chembl_to_ind: Optional drug-level indications dict, same semantics.
    """
    if df.empty:
        return df

    if "_from_mechanism" in df.columns:
        df["_from_mechanism"] = df["_from_mechanism"].fillna(False)
    else:
        df["_from_mechanism"] = True

    if chembl_scope == "mechanism_only":
        before = len(df)
        df = df[df["_from_mechanism"]].copy()
        logger.info(
            "chembl_scope=mechanism_only: kept %d/%d mechanism-provenance rows",
            len(df), before,
        )
    else:
        n_mech = int(df["_from_mechanism"].sum())
        n_aff_only = len(df) - n_mech
        logger.info(
            "chembl_scope=mechanism_or_affinity: %d mechanism + %d affinity-only rows",
            n_mech, n_aff_only,
        )

    if "max_phase" in df.columns:
        df["max_phase"] = pd.to_numeric(df["max_phase"], errors="coerce").fillna(0).astype(int)
    else:
        df["max_phase"] = 0

    if max_phase_filter is not None:
        before = len(df)
        df = df[df["max_phase"] >= max_phase_filter].copy()
        logger.info("Phase filter (>=%d): %d -> %d", max_phase_filter, before, len(df))

    if min_pchembl is not None and "pchembl_value" in df.columns:
        has_pchembl = df["pchembl_value"].notna()
        before = len(df)
        df = df[~has_pchembl | (df["pchembl_value"] >= min_pchembl)].copy()
        logger.info("pChEMBL filter (>=%.1f): %d -> %d", min_pchembl, before, len(df))

    df["interaction_type"] = df.get("interaction_type", pd.Series(dtype=str)).apply(
        _standardize_interaction_type
    )

    if chembl_to_atc is not None and "drug_chembl_id" in df.columns:
        df["atc_codes"] = df["drug_chembl_id"].map(
            lambda c: list(chembl_to_atc.get(c, [])) or None
        )
        atc_source = "drug-level dict"
    else:
        direct_atc = df["atc_codes_raw"].apply(_parse_pipe_list) if "atc_codes_raw" in df.columns else pd.Series([None] * len(df), index=df.index)
        parent_atc = df["parent_atc_raw"].apply(_parse_pipe_list) if "parent_atc_raw" in df.columns else pd.Series([None] * len(df), index=df.index)
        df["atc_codes"] = [
            sorted(set((d or []) + (p or []))) or None
            for d, p in zip(direct_atc, parent_atc)
        ]
        atc_source = "raw-column fallback"

    if chembl_to_ind is not None and "drug_chembl_id" in df.columns:
        df["indication_mesh"] = df["drug_chembl_id"].map(
            lambda c: list(chembl_to_ind.get(c, [])) or None
        )
    else:
        direct_ind = df["indications_raw"].apply(_parse_pipe_list) if "indications_raw" in df.columns else pd.Series([None] * len(df), index=df.index)
        parent_ind = df["parent_indications_raw"].apply(_parse_pipe_list) if "parent_indications_raw" in df.columns else pd.Series([None] * len(df), index=df.index)
        df["indication_mesh"] = [
            sorted(set((d or []) + (p or []))) or None
            for d, p in zip(direct_ind, parent_ind)
        ]

    n_drugs = df["drug_chembl_id"].nunique() if "drug_chembl_id" in df.columns else 0
    n_with_atc = df.loc[df["atc_codes"].apply(lambda x: isinstance(x, list) and len(x) > 0), "drug_chembl_id"].nunique() if n_drugs else 0
    n_with_ind = df.loc[df["indication_mesh"].apply(lambda x: isinstance(x, list) and len(x) > 0), "drug_chembl_id"].nunique() if n_drugs else 0
    logger.info(
        "ChEMBL annotation coverage (%s): %d/%d drugs with ATC, %d/%d with indications",
        atc_source, n_with_atc, n_drugs, n_with_ind, n_drugs,
    )

    # `withdrawal_reason` holds `drug_warning.warning_type`, which is either
    # "Withdrawn" or "Black Box Warning". Reading any of them as withdrawal
    # misstates the commoner one: a boxed warning marks a drug that stays on
    # the market (record 054). The two are separated here and on every row
    # again in `annotate_drug_identity`, which reads the parent's family.
    warning = df.get("withdrawal_reason", pd.Series(dtype=str))
    df["is_withdrawn"] = warning.eq("Withdrawn").fillna(False)
    df["has_boxed_warning"] = warning.eq("Black Box Warning").fillna(False)

    df["source"] = "chembl"

    if gene_id_converter is not None and "uniprot_id" in df.columns:
        df = _annotate_genes_from_uniprot(df, gene_id_converter)
    else:
        for col in ("gene_symbol", "gene_ensembl_id", "gene_uniprot_id", "gene_entrez_id"):
            if col not in df.columns:
                df[col] = pd.NA
        if "uniprot_id" in df.columns and "gene_uniprot_id" in df.columns:
            df["gene_uniprot_id"] = df["gene_uniprot_id"].fillna(df["uniprot_id"])

    has_mech = df["mechanism_of_action"].notna() if "mechanism_of_action" in df.columns else pd.Series(False, index=df.index)
    has_aff = df["pchembl_value"].notna() if "pchembl_value" in df.columns else pd.Series(False, index=df.index)
    df["confidence"] = np.select(
        [has_mech & has_aff, has_mech | has_aff],
        ["high", "medium"],
        default="low",
    )

    drop_cols = [
        "atc_codes_raw", "indications_raw", "withdrawal_reason",
        "parent_atc_raw", "parent_indications_raw",
        "target_name", "target_type", "uniprot_id", "_molregno",
    ]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")

    if "drug_name" in df.columns:
        df["drug_name"] = df["drug_name"].fillna("").str.strip()
        if chembl_scope == "mechanism_or_affinity" and "_from_mechanism" in df.columns:
            aff_only_blank = ~df["_from_mechanism"] & (df["drug_name"] == "")
            df.loc[aff_only_blank, "drug_name"] = df.loc[aff_only_blank, "drug_chembl_id"]
        df = df[df["drug_name"] != ""].copy()

    df = df.drop(columns=["_from_mechanism"], errors="ignore")

    if "drug_chembl_id" in df.columns:
        df = df[df["drug_chembl_id"].notna()].copy()

    return df.reset_index(drop=True)


def _annotate_genes_from_uniprot(
    df: pd.DataFrame,
    converter: GeneIDConverter,
) -> pd.DataFrame:
    """Map UniProt accessions to all four gene IDs."""
    df = df.copy()
    unique_uniprots = df["uniprot_id"].dropna().unique().tolist()
    cache: dict[str, Optional[dict]] = {}
    for uid in unique_uniprots:
        cache[uid] = converter.get_full_record(uid, "uniprot")

    symbols, ensembls, uniprots, entrezs = [], [], [], []
    for uid in df["uniprot_id"]:
        rec = cache.get(uid) if pd.notna(uid) else None
        if rec is None:
            symbols.append(None)
            ensembls.append(None)
            uniprots.append(uid if pd.notna(uid) else None)
            entrezs.append(None)
        else:
            symbols.append(rec.get("symbol"))
            ensembls.append(rec.get("ensembl"))
            uniprots.append(uid)
            entrezs.append(rec.get("entrez"))

    df["gene_symbol"] = symbols
    df["gene_ensembl_id"] = ensembls
    df["gene_uniprot_id"] = uniprots
    df["gene_entrez_id"] = pd.array(entrezs, dtype=pd.Int64Dtype())

    n_resolved = sum(1 for s in symbols if s is not None)
    n_total = df["uniprot_id"].notna().sum()
    logger.info(
        "ChEMBL gene ID mapping: resolved %d / %d UniProt IDs (%.1f%%)",
        n_resolved, n_total,
        100 * n_resolved / max(n_total, 1),
    )

    before = len(df)
    df = df[df["gene_symbol"].notna()].copy()
    if len(df) < before:
        logger.info(
            "Dropped %d records with unmappable UniProt IDs", before - len(df)
        )

    return df


# ---------------------------------------------------------------------------
# PDSP source (optional)
# ---------------------------------------------------------------------------


def load_pdsp(
    pdsp_csv: Path,
    gene_id_converter: Optional[GeneIDConverter] = None,
) -> pd.DataFrame:
    """Load PDSP Ki database CSV export.

    Maps pharmacological target names to HGNC gene symbols using
    :data:`PDSP_TARGET_MAP`.  Converts an exact Ki to its pChEMBL
    equivalent, ``pchembl = 9 - log10(Ki_nM)``.

    The file is a screening panel, so about half of its rows report a bound
    rather than a measurement.  Those are read from its qualifier column
    and treated by what they mean: an upper bound ("Ki > 10000", no binding
    found up to 10 uM) is not a target claim and makes no drug-gene pair,
    while a lower bound ("Ki < x") keeps its pair but carries no exact
    value.

    Args:
        pdsp_csv: Path to PDSP CSV file.
        gene_id_converter: For gene ID enrichment.

    Returns:
        DataFrame with PDSP drug-target records.
    """
    logger.info("Loading PDSP Ki database: %s", pdsp_csv)

    df = pd.read_csv(pdsp_csv, low_memory=False)
    logger.info("PDSP raw: %d rows, columns: %s", len(df), list(df.columns))

    col_map = _detect_pdsp_columns(df)
    if col_map is None:
        logger.warning("Could not detect PDSP column layout; returning empty")
        return pd.DataFrame()

    drug_col = col_map["drug_name"]
    target_col = col_map["target"]
    ki_col = col_map.get("ki")
    species_col = col_map.get("species")

    if species_col and species_col in df.columns:
        before = len(df)
        species = df[species_col].fillna("").astype(str)
        human = species.str.lower().str.contains("human", na=False)
        # "? HUMAN" is a species the file itself is unsure of, and record 052
        # excludes it rather than guess. The test is for the question mark and
        # not for equality with "HUMAN", so rows like "HUMAN M3", which carry
        # no doubt about the species, are kept.
        unsure = species.str.contains("?", regex=False)
        df = df[human & ~unsure].copy()
        logger.info(
            "PDSP species filter (human, less the file's own '? HUMAN'): "
            "%d -> %d rows, %d set aside as unsure",
            before, len(df), int((human & unsure).sum()),
        )

    df["gene_symbol"] = _pdsp_gene_symbols(
        df, target_col, col_map.get("gene"), gene_id_converter
    )
    before = len(df)
    df = df[df["gene_symbol"].notna()].copy()
    logger.info("PDSP rows carrying a gene: %d -> %d", before, len(df))

    if df.empty:
        return pd.DataFrame()

    df = df.dropna(subset=[drug_col]).copy()
    df["_drug_name_clean"] = df[drug_col].astype(str).str.strip()
    df = df[df["_drug_name_clean"] != ""].copy()

    # A qualified Ki is a bound, not a measurement. "Ki > 10000" reports that
    # no binding was found up to 10 uM, which is the opposite of a target
    # claim, so such a row makes no drug-gene pair at all. "Ki < x" says the
    # drug binds at least that strongly: the pair stands, but the number is
    # not an exact value and is left empty rather than stored as one. The
    # relation itself is recorded by the affinity provenance columns (record
    # 051). Where the export carries no qualifier column, every row is taken
    # as exact, which is the previous behaviour.
    qualifier = _pdsp_qualifiers(df, col_map.get("qualifier"))
    n_before_qualifier = len(df)
    df = df.loc[qualifier != ">"].copy()
    qualifier = qualifier.loc[df.index]
    n_dropped_upper_bound = n_before_qualifier - len(df)
    n_lower_bound = int((qualifier == "<").sum())
    if col_map.get("qualifier"):
        logger.info(
            "PDSP qualifier column %r: dropped %d rows reporting no binding "
            "up to a bound (Ki >), kept %d lower-bound rows (Ki <) without an "
            "exact value, %d exact rows remain",
            col_map["qualifier"], n_dropped_upper_bound, n_lower_bound,
            len(df) - n_lower_bound,
        )
    else:
        logger.warning(
            "PDSP export has no qualifier column; every Ki is taken as an "
            "exact measurement, so any bound in the file is read as a value"
        )

    if df.empty:
        return pd.DataFrame()

    ki_values = pd.to_numeric(df[ki_col], errors="coerce") if ki_col else pd.Series(np.nan, index=df.index)

    # A PDSP value faced no plausibility check, where a ChEMBL one does: the
    # loader admits a ChEMBL activity only if it carries no validity comment,
    # and ChEMBL itself flags a Ki outside PDSP_KI_BOUNDS_NM. The file holds
    # values that cannot be real - the worst is 2e-70 nM, a pChEMBL of 78.7 -
    # and they would not be averaged away, because most of their pairs hold
    # nothing else. The row is dropped, so both sources meet one standard,
    # which is what the loader already does with an out-of-range ChEMBL value
    # and what a bound ("Ki >") already does here. A blank Ki is an absence
    # rather than an implausible value and is left alone.
    low, high = PDSP_KI_BOUNDS_NM
    implausible = (
        (qualifier == "=") & ki_values.notna()
        & ((ki_values < low) | (ki_values > high))
    )
    n_implausible = int(implausible.sum())
    if n_implausible:
        logger.info(
            "PDSP values outside the bounds ChEMBL enforces (%g to %g nM): "
            "%d rows dropped, over %d drug-gene pairs",
            low, high, n_implausible,
            int(df.loc[implausible]
                .drop_duplicates(["_drug_name_clean", "gene_symbol"]).shape[0]),
        )
        df = df.loc[~implausible].copy()
        qualifier = qualifier.loc[df.index]
        ki_values = ki_values.loc[df.index]

    if df.empty:
        return pd.DataFrame()

    exact = (ki_values > 0) & (qualifier == "=")
    df["pchembl_value"] = np.where(exact, 9.0 - np.log10(ki_values), np.nan)
    df["affinity_value"] = np.where(exact, ki_values, np.nan)

    result = pd.DataFrame({
        "drug_name": df["_drug_name_clean"].values,
        "drug_chembl_id": _sanitize_placeholder_id("PDSP_", df["_drug_name_clean"]),
        "gene_symbol": df["gene_symbol"].values,
        "interaction_type": "other",
        "pchembl_value": df["pchembl_value"].values,
        "affinity_value": df["affinity_value"].values,
        "affinity_type": _pdsp_affinity_types(
            df, col_map.get("ligand"), df["gene_symbol"]
        ).values,
        "affinity_unit": "nM",
        "max_phase": 0,
        "source": "pdsp",
        "confidence": np.where(df["pchembl_value"].notna(), "high", "medium"),
        # Transient, for the per-pair affinity reduction (records 050, 051):
        # which row of the file this is and whether its Ki is exact. Both
        # leave the rows in :func:`merge_sources` before de-duplication
        # ranks them, as the DGIdb claim columns do, so neither can change
        # which row survives.
        "_pdsp_number": _pdsp_row_ids(df, col_map.get("number")).values,
        "_pdsp_relation": qualifier.values,
    })

    if gene_id_converter is not None and not result.empty:
        result = gene_id_converter.batch_annotate(
            result, id_column="gene_symbol", id_type="symbol"
        )
        # Record 052: a symbol the shared converter cannot resolve is dropped
        # and counted, so no PDSP row reaches the table without an Ensembl id.
        # The test is the annotation's own result rather than a check run
        # beforehand: asking the converter whether it knows a symbol passes
        # symbols that `batch_annotate` then leaves without an id, which let
        # fifteen rows through when this was first written.
        if "gene_ensembl_id" in result.columns:
            missing = result["gene_ensembl_id"].isna()
            n_missing = int(missing.sum())
            if n_missing:
                logger.info(
                    "PDSP rows whose gene symbol the converter cannot resolve "
                    "to an Ensembl id: %d rows over %d symbols, dropped",
                    n_missing, int(result.loc[missing, "gene_symbol"].nunique()),
                )
                result = result.loc[~missing].copy()

    logger.info("PDSP loading complete: %d records", len(result))
    return result


#: The range a Ki must fall in to be read as a measurement, in nanomolar.
#: ChEMBL rejects an activity outside it, and the loader admits a ChEMBL
#: value only if it carries no validity comment; PDSP values were held to no
#: such standard, so the file's impossible numbers - 2e-70 nM at the extreme,
#: a pChEMBL of 78.7 - entered as measurements.
PDSP_KI_BOUNDS_NM: tuple[float, float] = (0.01, 100_000.0)

#: A radioligand column entry naming a functional read-out rather than a
#: labelled ligand: a GTP-gamma-S binding assay, a cyclic AMP assay, or an
#: uptake assay. Such a row reports a potency, not a binding constant.
_PDSP_READOUT_LABEL = re.compile(r"GTP\s*GAMMAS?|CAMP|UPTAKE", re.IGNORECASE)

#: A label that names the amine a transporter moves rather than a labelled
#: ligand, which on a transporter means an uptake assay.
_PDSP_SUBSTRATE_LABEL = re.compile(
    r"^\[?3H\]?[\s\-]*"
    r"(?:NOREPINEPHRINE|NORADRENALINE|NE|DOPAMINE|DA|5-?HT|SEROTONIN|MPP\+?)$",
    re.IGNORECASE,
)

#: Labels that declare nothing. Such rows are binding measurements: of 4,557
#: checked against ChEMBL's record of the same paper and value, 4,430 are a Ki
#: or a Kd, so they keep the type they have always had.
_PDSP_UNDECLARED_LABELS = frozenset({"", "UNDEFINED", "UNKNOWN", "NONE", "N/A"})

#: The monoamine transporters, where a substrate label means uptake.
_PDSP_TRANSPORTER_GENES = frozenset({"SLC6A2", "SLC6A3", "SLC6A4"})


def _pdsp_affinity_types(
    df: pd.DataFrame,
    ligand_col: Optional[str],
    genes: pd.Series,
) -> pd.Series:
    """``Ki`` or ``functional`` for each row, from the file's own columns.

    The loader wrote ``Ki`` on every PDSP row as a constant, on the grounds
    that the file has no type column. It has no column of that name, but its
    radioligand column says when a row is not a binding assay, and of 203 such
    rows checked against ChEMBL's record of the same paper and value, 181 are
    an IC50. Under the per-pair affinity rule a ``Ki`` sits in the top tier, so
    those values entered as the most reliable measurement of their pair.

    The row keeps its pair and its value either way; only the type changes.
    The per-pair rule ranks a type it does not know below EC50, so a binding
    measurement still wins any pair that has one, and ``affinity_assay_type``
    is left empty for PDSP as before: ChEMBL files about half of these same
    measurements as binding assays, so borrowing its code would contradict it.
    """
    if not ligand_col or ligand_col not in df.columns:
        logger.info(
            "PDSP export has no radioligand column; every value is read as a "
            "binding constant, which is the previous behaviour"
        )
        return pd.Series("Ki", index=df.index)

    label = df[ligand_col].fillna("").astype(str).str.strip()
    upper = label.str.upper()
    functional = upper.str.contains("FUNCTIONAL", regex=False)
    readout = upper.str.contains(_PDSP_READOUT_LABEL)
    substrate = (
        upper.str.match(_PDSP_SUBSTRATE_LABEL)
        & genes.isin(_PDSP_TRANSPORTER_GENES)
    )
    declared = ~upper.isin(_PDSP_UNDECLARED_LABELS)
    not_binding = declared & (functional | readout | substrate)

    types = pd.Series("Ki", index=df.index)
    types[not_binding] = "functional"
    logger.info(
        "PDSP assay types from column %r: %d rows are a functional read-out "
        "(%d say so, %d name a read-out, %d name a transported amine) and keep "
        "their value with the type 'functional'; %d stay a Ki",
        ligand_col, int(not_binding.sum()), int((declared & functional).sum()),
        int((declared & readout & ~functional).sum()),
        int((declared & substrate & ~functional & ~readout).sum()),
        int((~not_binding).sum()),
    )
    return types


def _pdsp_fold(name: object) -> str:
    """One spelling for a PDSP target name, for the curated lookup.

    The file writes ``alpha1A`` where the dictionary holds ``Alpha1A``, and
    ``Beta 1``, ``beta1``, ``Sigma-1`` and ``GABA A`` for names it spells
    otherwise elsewhere, so an exact lookup missed rows whose mapping the
    dictionary already asserted: 515 of them over 17 names, on the population
    branch 4 loads. Folding case, whitespace, hyphens and underscores adds no
    curation decision, because no two keys of the dictionary fold together
    onto different genes, and the folded mapping agrees with the file's own
    gene column on every one of the 7,536 rows carrying both (record 052's
    amendment of 2026-12-11).

    A spelling of a removed assembly name maps to nothing for the same reason
    any spelling does: the dictionary no longer holds such a key, so there is
    nothing for ``GABA A`` to fold onto.
    """
    return re.sub(r"[\s\-_]+", "", str(name).strip().upper())


def _pdsp_target_lookup() -> dict[str, str]:
    """The folded target-name table: the curated dictionary and its synonyms."""
    table: dict[str, str] = {}
    for source in (PDSP_TARGET_MAP, PDSP_TARGET_SYNONYMS):
        for name, gene in source.items():
            table[_pdsp_fold(name)] = gene
    return table


def _pdsp_gene_symbols(
    df: pd.DataFrame,
    target_col: str,
    gene_col: Optional[str],
    gene_id_converter: Optional[GeneIDConverter],
) -> pd.Series:
    """A gene symbol for each PDSP row, or NA where the target is not one gene.

    Three sources, in this order (record 052, alternative 2, and its
    amendment of 2026-12-11):

    1. the curated dictionary and its listed synonyms, through
       :func:`_pdsp_fold`;
    2. the file's own gene column, which agrees with the dictionary on every
       row carrying both and with ChEMBL's record of the same paper and value
       on 99.1 per cent of the rest, once two wrong names are corrected;
    3. that column's value carried across a target name's own blank rows,
       since no folded target name in the file carries two different symbols.

    A name that denotes an assembly or a family maps to nothing, whether it
    would reach us through the dictionary (which no longer holds such a key)
    or through the gene column (:data:`PDSP_GENE_COLUMN_REFUSED`). A symbol
    the shared converter cannot resolve is dropped and counted, so no PDSP row
    enters the table without an Ensembl id.
    """
    names = df[target_col].fillna("").astype(str)
    stripped = names.str.strip()
    folded = names.map(_pdsp_fold)
    gene = folded.map(_pdsp_target_lookup())
    n_dict = int(gene.notna().sum())
    n_column = n_same_name = 0

    if gene_col and gene_col in df.columns:
        raw = df[gene_col].fillna("").astype(str).str.strip()
        own = raw.where(raw != "")
        own = own.map(
            lambda v: PDSP_RETIRED_SYMBOLS.get(v, v) if isinstance(v, str) else v
        )
        own = own.where(~stripped.isin(PDSP_GENE_COLUMN_REFUSED))
        own = stripped.map(PDSP_GENE_COLUMN_OVERRIDES).fillna(own)

        gene = gene.fillna(own)
        n_column = int(gene.notna().sum()) - n_dict

        # A target name's own rows settle its blank ones. The symbol is taken
        # in sorted order rather than from whichever row comes first, so the
        # result cannot depend on the order in which the file is read.
        by_name = (
            pd.DataFrame({"_folded": folded, "_gene": own})
            .dropna(subset=["_gene"])
            .groupby("_folded")["_gene"]
            .agg(lambda s: sorted(set(s))[0])
        )
        gene = gene.fillna(folded.map(by_name))
        n_same_name = int(gene.notna().sum()) - n_dict - n_column
    else:
        logger.warning(
            "PDSP export has no gene-symbol column; the curated dictionary is "
            "the only mapping, which leaves most of the file unmapped"
        )

    logger.info(
        "PDSP target mapping: %d of %d rows carry a gene (%.1f%%) - %d from "
        "the dictionary, %d from the file's gene column, %d from another row "
        "of the same target name",
        int(gene.notna().sum()), len(df),
        100 * float(gene.notna().mean()) if len(df) else 0.0,
        n_dict, n_column, n_same_name,
    )
    return gene


def _pdsp_row_ids(df: pd.DataFrame, number_col: Optional[str]) -> pd.Series:
    """Each kept row's identifier in the file, for record 051's provenance.

    The export's own ``Number`` where it has one and the values identify
    rows uniquely; otherwise the row's position in the file, written as
    ``row:<n>``, so a value can always be found again even in an export
    that numbers nothing.
    """
    fallback = pd.Series("row:" + df.index.astype(str), index=df.index)
    if not number_col or number_col not in df.columns:
        logger.info(
            "PDSP export has no row-identifier column; affinity provenance "
            "will name rows by position in the file"
        )
        return fallback
    raw = df[number_col]
    ids = raw.astype(str).str.strip()
    ids = ids.where(raw.notna() & (ids != ""), other=pd.NA)
    n_dup = int(ids.duplicated(keep=False).sum())
    if ids.isna().any() or n_dup:
        logger.warning(
            "PDSP column %r does not identify rows uniquely (%d blank, %d "
            "duplicated of %d kept rows); naming rows by position instead",
            number_col, int(ids.isna().sum()), n_dup, len(ids),
        )
        return fallback
    return ids


def _pdsp_qualifiers(df: pd.DataFrame, qualifier_col: Optional[str]) -> pd.Series:
    """Each row's Ki qualifier as ``=``, ``>`` or ``<``.

    A blank, a missing column or anything unrecognised is read as ``=``, an
    exact value, so an export without the column behaves as before and an
    unexpected marker never silently removes a row.
    """
    if not qualifier_col or qualifier_col not in df.columns:
        return pd.Series("=", index=df.index)
    raw = df[qualifier_col].fillna("").astype(str).str.strip()
    out = pd.Series("=", index=df.index)
    out[raw.str.startswith(">")] = ">"
    out[raw.str.startswith("<")] = "<"
    return out


def _detect_pdsp_columns(df: pd.DataFrame) -> Optional[dict[str, str]]:
    """Heuristically detect PDSP column names."""
    cols_lower = {c.lower().strip(): c for c in df.columns}

    drug_candidates = ["drug name", "drug_name", "ligand name",
                       "ligand_name", "compound", "drug"]
    target_candidates = ["target", "receptor", "target name",
                         "target_name", "receptor name"]
    ki_candidates = ["ki (nm)", "ki_nm", "ki (nanomolar)", "ki",
                     "ki_nM", "ki_value"]
    species_candidates = ["species", "organism", "test species"]
    # The qualifier says whether a Ki is an exact value or a bound. The
    # shipped export calls it "ki Note" and fills it with ">" or "<".
    qualifier_candidates = ["ki note", "ki_note", "ki qualifier", "qualifier",
                            "relation", "note"]
    # The file's own row identifier, which record 051 keeps beside a PDSP
    # value so the measurement can be found again. The shipped export calls
    # it "Number"; an export without it falls back to the row's position.
    number_candidates = ["number", "no", "no.", "id", "row", "row_id",
                         "record", "record_id"]
    # The file's own gene-symbol column. The shipped export calls it
    # "Unigene" and fills it on two thirds of human rows; record 052 reads it
    # where the curated dictionary is silent.
    gene_candidates = ["unigene", "gene", "gene symbol", "gene_symbol",
                       "hgnc", "hgnc symbol", "symbol"]
    # The labelled ligand, which says whether the row is a binding assay at
    # all. The shipped export calls it "Hotligand".
    ligand_candidates = ["hotligand", "hot ligand", "hot_ligand",
                         "radioligand", "hot"]

    drug_col = _first_match(cols_lower, drug_candidates)
    target_col = _first_match(cols_lower, target_candidates)

    if drug_col is None or target_col is None:
        return None

    return {
        "drug_name": drug_col,
        "target": target_col,
        "ki": _first_match(cols_lower, ki_candidates),
        "species": _first_match(cols_lower, species_candidates),
        "qualifier": _first_match(cols_lower, qualifier_candidates),
        "number": _first_match(cols_lower, number_candidates),
        "gene": _first_match(cols_lower, gene_candidates),
        "ligand": _first_match(cols_lower, ligand_candidates),
    }


def _first_match(
    cols_lower: dict[str, str],
    candidates: list[str],
) -> Optional[str]:
    """Return the original column name for the first matching candidate."""
    for candidate in candidates:
        if candidate.lower() in cols_lower:
            return cols_lower[candidate.lower()]
    return None


# ---------------------------------------------------------------------------
# DGIdb source (optional)
# ---------------------------------------------------------------------------


def load_dgidb(
    interactions_tsv: Path,
    gene_id_converter: Optional[GeneIDConverter] = None,
) -> pd.DataFrame:
    """Load DGIdb bulk interaction download.

    DGIdb lacks chemical identifiers (no InChIKey/PubChem CID) and
    binding affinity data.  Used for interaction confirmation and source
    diversity.

    Args:
        interactions_tsv: Path to DGIdb interactions TSV file.
        gene_id_converter: For gene ID enrichment.

    Returns:
        DataFrame with DGIdb drug-target records.
    """
    logger.info("Loading DGIdb interactions: %s", interactions_tsv)

    df = pd.read_csv(interactions_tsv, sep="\t", low_memory=False, comment="#")
    logger.info("DGIdb raw: %d rows, columns: %s", len(df), list(df.columns))

    col_map = _detect_dgidb_columns(df)
    if col_map is None:
        logger.warning("Could not detect DGIdb column layout; returning empty")
        return pd.DataFrame()

    drug_col = col_map["drug_name"]
    drug_claim_col = col_map.get("drug_claim_name")
    gene_col = col_map["gene_name"]
    itype_col = col_map.get("interaction_type")
    pmid_col = col_map.get("pmids")
    drug_chembl_col = col_map.get("drug_chembl_id")
    source_col = col_map.get("source_db")

    df = df.dropna(subset=[drug_col, gene_col]).copy()
    df["_drug_clean"] = df[drug_col].astype(str).str.strip()
    df["_gene_clean"] = df[gene_col].astype(str).str.strip()
    df = df[(df["_drug_clean"] != "") & (df["_gene_clean"] != "")].copy()

    if df.empty:
        return pd.DataFrame()

    # Carry the drug_claim_name through as a leading-underscore
    # transient column so ``_match_dgidb_to_chembl`` can fall back on
    # it when the canonical drug_name does not resolve.  The
    # underscore prefix signals "internal" and is stripped both at the
    # matcher boundary and (defensively) at ``_finalize_schema``.
    if drug_claim_col and drug_claim_col in df.columns and drug_claim_col != drug_col:
        df["_drug_claim_name"] = df[drug_claim_col].astype(str).str.strip()
    else:
        df["_drug_claim_name"] = ""

    # Each claim's source database and raw interaction type, also as
    # transient columns: merge_sources takes them off before
    # de-duplication, so they never change which row a pair keeps, and
    # can attach them as ``dgidb_sources`` (record 044).
    if source_col and source_col in df.columns:
        df["_dgidb_source"] = df[source_col].fillna("").astype(str).str.strip()
    else:
        df["_dgidb_source"] = ""
    if itype_col and itype_col in df.columns:
        df["_dgidb_raw_type"] = df[itype_col].fillna("").astype(str).str.strip()
    else:
        df["_dgidb_raw_type"] = ""

    itype_series = df[itype_col].astype(str) if itype_col and itype_col in df.columns else pd.Series("", index=df.index)
    std_itypes = itype_series.apply(_standardize_interaction_type)

    chembl_ids = pd.Series(pd.NA, index=df.index, dtype=object)
    if drug_chembl_col and drug_chembl_col in df.columns:
        raw_cids = df[drug_chembl_col].fillna("")
        chembl_ids = raw_cids.apply(_extract_chembl_id)
        chembl_ids = chembl_ids.where(chembl_ids.notna(), other=pd.NA)
        n_concept = raw_cids.astype(bool).sum()
        n_extracted = chembl_ids.notna().sum()
        logger.info(
            "DGIdb concept-ID parsing: %d non-empty concept IDs, %d extracted ChEMBL IDs, %d fallback to placeholder",
            n_concept, n_extracted, n_concept - n_extracted,
        )

    placeholder_ids = _sanitize_placeholder_id("DGIDB_", df["_drug_clean"])
    chembl_ids = chembl_ids.fillna(placeholder_ids)

    has_pmids = pd.Series(False, index=df.index)
    pmid_lists = pd.Series([None] * len(df), index=df.index, dtype=object)
    if pmid_col and pmid_col in df.columns:
        notna_mask = df[pmid_col].notna()
        raw_pmids = df.loc[notna_mask, pmid_col].astype(str)
        parsed = raw_pmids.apply(lambda x: [p.strip() for p in x.split(",") if p.strip()] or None)
        pmid_lists.loc[notna_mask] = parsed
        has_pmids.loc[notna_mask] = parsed.apply(lambda x: x is not None and len(x) > 0)

    result = pd.DataFrame({
        "drug_name": df["_drug_clean"].values,
        "drug_chembl_id": chembl_ids.values,
        "gene_symbol": df["_gene_clean"].values,
        "interaction_type": std_itypes.values,
        "max_phase": 0,
        "source": "dgidb",
        "confidence": np.where(has_pmids, "medium", "low"),
        "source_pmids": pmid_lists.values,
        "_drug_claim_name": df["_drug_claim_name"].values,
        "_dgidb_source": df["_dgidb_source"].values,
        "_dgidb_raw_type": df["_dgidb_raw_type"].values,
    })

    if gene_id_converter is not None and not result.empty:
        result = gene_id_converter.batch_annotate(
            result, id_column="gene_symbol", id_type="symbol"
        )

    logger.info("DGIdb loading complete: %d records", len(result))
    return result


def _detect_dgidb_columns(df: pd.DataFrame) -> Optional[dict[str, str]]:
    """Heuristically detect DGIdb column names."""
    cols_lower = {c.lower().strip(): c for c in df.columns}

    drug_candidates = ["drug_name", "drug name", "compound_name"]
    drug_claim_candidates = ["drug_claim_name", "drug claim name",
                             "drug_claim_primary_name"]
    gene_candidates = ["gene_name", "gene name", "gene_claim_name",
                       "gene"]
    itype_candidates = ["interaction_types", "interaction_type",
                        "interaction_claim_source"]
    pmid_candidates = ["pmids", "pmid", "pubmed_ids"]
    chembl_candidates = ["drug_chembl_id", "drug_concept_id", "drug concept id", "concept_id"]
    source_candidates = ["interaction_source_db_name", "source_db_name", "source",
                         "interaction_group_score"]

    drug_col = _first_match(cols_lower, drug_candidates)
    # If the canonical drug-name column is missing, fall back to the
    # claim name as the primary drug column (preserves prior behavior).
    if drug_col is None:
        drug_col = _first_match(cols_lower, drug_claim_candidates)
    gene_col = _first_match(cols_lower, gene_candidates)

    if drug_col is None or gene_col is None:
        return None

    return {
        "drug_name": drug_col,
        "drug_claim_name": _first_match(cols_lower, drug_claim_candidates),
        "gene_name": gene_col,
        "interaction_type": _first_match(cols_lower, itype_candidates),
        "pmids": _first_match(cols_lower, pmid_candidates),
        "drug_chembl_id": _first_match(cols_lower, chembl_candidates),
        "source_db": _first_match(cols_lower, source_candidates),
    }


# ---------------------------------------------------------------------------
# Expression-perturbation sources
# ---------------------------------------------------------------------------
#
# CREEDS and DSigDB encode drug-induced gene expression *changes*, not
# direct target binding.  They are loaded into the same DrugTargetRecord
# schema so the existing dedup / matcher / Branch-A enrichment plumbing
# can consume them without bespoke code paths, but they are kept in a
# strictly disjoint ``expression_sources`` field at the config level
# (see DrugEnrichmentConfig in repogen/config/schema.py) so the
# pipeline never silently mixes target-binding and expression-based
# evidence into the same upstream contract.
#
# Outputs from these loaders satisfy the same contract as load_pdsp /
# load_dgidb: placeholder ``CREEDS_<name>`` / ``DSIGDB_<name>``
# ``drug_chembl_id`` values are emitted, and
# ``_match_creeds_to_chembl`` / ``_match_dsigdb_to_chembl`` upgrade
# them to real CHEMBL IDs via the synonym index (when available).


def load_creeds(
    creeds_json: Path,
    gene_id_converter: Optional[GeneIDConverter] = None,
) -> pd.DataFrame:
    """Load CREEDS single-drug perturbation up/down gene signatures.

    CREEDS (Wang et al. 2016, *Nature Communications*) ships a JSON
    list of curated GEO drug-treatment vs control comparisons.  Each
    entry has ``drug_name``, ``up_genes``, and ``down_genes`` keys;
    the gene lists are ``[symbol, score]`` pairs.

    The loader emits one ``DrugTargetRecord`` row per (drug, gene)
    pair, with ``interaction_type`` set to ``"creeds_up"`` or
    ``"creeds_down"`` so the standardiser at
    :func:`_standardize_interaction_type` maps it to
    ``"expression_up"`` / ``"expression_down"``.  ``confidence`` is
    set to ``"low"`` because individual GEO comparisons carry no
    independent statistical replication.

    Args:
        creeds_json: Path to ``single_drug_perturbations-v1.0.json``.
        gene_id_converter: Optional gene-ID converter for symbol->Entrez
            annotation (mirrors the load_dgidb contract).

    Returns:
        DataFrame with the standardised drug-target record columns.
        Empty DataFrame if the input is missing keys or yields no
        valid (drug, gene) pairs.
    """
    import json

    logger.info("Loading CREEDS drug perturbations: %s", creeds_json)
    with open(creeds_json, encoding="utf-8") as fh:
        records = json.load(fh)

    if not isinstance(records, list):
        logger.warning(
            "CREEDS JSON is not a list (got %s); returning empty",
            type(records).__name__,
        )
        return pd.DataFrame()

    rows: list[dict] = []
    for entry in records:
        if not isinstance(entry, dict):
            continue
        drug_name = (entry.get("drug_name") or "").strip()
        if not drug_name:
            continue

        for direction, key in (("creeds_up", "up_genes"),
                               ("creeds_down", "down_genes")):
            genes = entry.get(key) or []
            for item in genes:
                # Tolerate both [symbol, score] pairs and bare symbols.
                if isinstance(item, (list, tuple)) and item:
                    gene_symbol = str(item[0]).strip()
                else:
                    gene_symbol = str(item).strip()
                if not gene_symbol:
                    continue
                rows.append({
                    "drug_name": drug_name,
                    "gene_symbol": gene_symbol,
                    "interaction_type": direction,
                })

    if not rows:
        logger.warning("CREEDS: no (drug, gene) pairs extracted")
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    df["drug_chembl_id"] = _sanitize_placeholder_id("CREEDS_", df["drug_name"])
    df["max_phase"] = 0
    df["source"] = "creeds"
    df["confidence"] = "low"
    df["source_pmids"] = pd.Series([None] * len(df), dtype=object)
    df["interaction_type"] = df["interaction_type"].apply(
        _standardize_interaction_type
    )

    if gene_id_converter is not None and not df.empty:
        df = gene_id_converter.batch_annotate(
            df, id_column="gene_symbol", id_type="symbol"
        )

    logger.info(
        "CREEDS loading complete: %d records, %d unique drugs, %d unique genes",
        len(df),
        df["drug_name"].nunique(),
        df["gene_symbol"].nunique(),
    )
    return df


def load_dsigdb(
    dsigdb_path: Path,
    gene_id_converter: Optional[GeneIDConverter] = None,
) -> pd.DataFrame:
    """Load DSigDB D3 (drug-perturbation transcriptomic signatures).

    DSigDB (Yoo et al. 2015) D3 ships a GMT-like file: each line is a
    tab-separated record with the gene-set name in the first field, a
    description in the second field, and gene symbols from the third
    field onward.  The set name typically encodes the drug name plus
    perturbation metadata (cell line, concentration, GEO accession);
    we treat the leading segment (``"_"``-delimited) as the drug
    name.

    Output schema and confidence/max_phase semantics mirror
    :func:`load_creeds`.  ``interaction_type`` is set to ``"dsigdb"``
    which the standardiser maps to ``"expression_perturbation"``.

    Args:
        dsigdb_path: Path to the DSigDB D3 file (extracted by the
            ``"extract_dsigdb_d3"`` postprocessor in
            :mod:`repogen.data.resources`).
        gene_id_converter: Optional gene-ID converter for symbol->Entrez
            annotation.

    Returns:
        DataFrame with the standardised drug-target record columns.
    """
    logger.info("Loading DSigDB D3: %s", dsigdb_path)

    rows: list[dict] = []
    with open(dsigdb_path, encoding="utf-8", errors="replace") as fh:
        for raw_line in fh:
            line = raw_line.rstrip("\r\n")
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                continue
            set_name = parts[0].strip()
            if not set_name:
                continue
            # The leading segment of the set name is the drug.  Some
            # DSigDB releases use spaces instead of underscores; we
            # split on the first whitespace or underscore so the rule
            # holds in both cases.
            drug_token = set_name
            for sep in ("_", " "):
                if sep in drug_token:
                    drug_token = drug_token.split(sep, 1)[0].strip()
                    break
            if not drug_token:
                drug_token = set_name
            for sym in parts[2:]:
                gene_symbol = sym.strip()
                if not gene_symbol:
                    continue
                rows.append({
                    "drug_name": drug_token,
                    "gene_symbol": gene_symbol,
                })

    if not rows:
        logger.warning("DSigDB D3: no (drug, gene) pairs extracted")
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    df["drug_chembl_id"] = _sanitize_placeholder_id("DSIGDB_", df["drug_name"])
    df["interaction_type"] = _standardize_interaction_type("dsigdb")
    df["max_phase"] = 0
    df["source"] = "dsigdb"
    df["confidence"] = "low"
    df["source_pmids"] = pd.Series([None] * len(df), dtype=object)

    if gene_id_converter is not None and not df.empty:
        df = gene_id_converter.batch_annotate(
            df, id_column="gene_symbol", id_type="symbol"
        )

    logger.info(
        "DSigDB D3 loading complete: %d records, %d unique drugs, %d unique genes",
        len(df),
        df["drug_name"].nunique(),
        df["gene_symbol"].nunique(),
    )
    return df


# ---------------------------------------------------------------------------
# Multi-source integration
# ---------------------------------------------------------------------------


def _canonicalize_to_parent_chembl_id(
    df: pd.DataFrame,
    index: ChemblNameIndex,
) -> pd.DataFrame:
    """Rewrite child / salt ``drug_chembl_id`` values to their parent CID.

    Parent/salt unification: collapse different ChEMBL IDs
    that belong to the same pharmacological entity (parent compound +
    its salt forms) onto a single canonical ``drug_chembl_id`` so the
    downstream :func:`_deduplicate_records` step merges their target
    rows and ATC enrichment treats each entity as a single
    observation.

    The rewrite is a vectorized lookup against
    ``index.parent_chembl_id_of_cid``:

    * CIDs whose parent ≠ self get rewritten (typical salt -> parent).
    * CIDs whose parent == self are no-ops.
    * CIDs not in the index (e.g. external placeholders, typos) are
      left as-is via ``.fillna(...)``.

    Only ``drug_chembl_id`` is rewritten.  ``drug_name`` and other
    metadata are left untouched; the dedup step will pick whichever
    surviving row is richer. See for the rationale of keeping
    the MVP minimal.

    Emits coverage observability metrics at INFO so log consumers can
    detect regressions:

    * ``unique_cids_seen``: number of distinct ``drug_chembl_id``
      values in ``df``.
    * ``parent_map_hits``: rows whose CID was found in the parent
      map.
    * ``rewritten``: rows where the new CID differs from the input
      (i.e. an actual collapse).
    * ``unmapped_kept_self``: rows whose CID was absent from the
      map (kept as-is).
    """
    if df.empty or "drug_chembl_id" not in df.columns:
        return df

    pmap = index.parent_chembl_id_of_cid
    if not pmap:
        return df

    cids = df["drug_chembl_id"].astype(object).astype(str)
    n_seen = int(cids.nunique())

    new_cids = cids.map(pmap)
    n_parent_map_hits = int(new_cids.notna().sum())
    n_unmapped_kept_self = int(new_cids.isna().sum())

    new_cids = new_cids.fillna(cids)
    n_rewritten = int((new_cids != cids).sum())

    logger.info(
        "Parent/salt canonicalization: rows=%d, unique_cids_seen=%d, "
        "parent_map_hits=%d (%.1f%% of rows), rewritten=%d, "
        "unmapped_kept_self=%d",
        len(df),
        n_seen,
        n_parent_map_hits,
        100 * n_parent_map_hits / max(len(df), 1),
        n_rewritten,
        n_unmapped_kept_self,
    )

    out = df.copy()
    out["drug_chembl_id"] = new_cids.values
    return out


#: The columns :func:`annotate_drug_identity` writes.
_IDENTITY_COLUMNS = (
    "drug_inchikey",
    "drug_smiles",
    "molecule_type",
    "max_phase",
    "is_withdrawn",
    "has_boxed_warning",
)


def annotate_drug_identity(
    df: pd.DataFrame,
    chembl_name_index: Optional[ChemblNameIndex],
) -> pd.DataFrame:
    """Describe every row of a drug the way ChEMBL describes the drug.

    Before this step only the mechanism query read a structure, a molecule
    type or a warning, so affinity-only rows - almost all of the table -
    carried none of them, and a drug could describe itself one way on one row
    and another way on the next. This writes all six fields on every row whose
    ``drug_chembl_id`` ChEMBL has a record for, from the molecule that
    describes the drug.

    The values are overwritten rather than filled. Filling would work for the
    structure, where the old value already came from the same parent molecule,
    but not for ``is_withdrawn``: de-duplication keeps a survivor's ``False``
    because ``False`` is a value and not a gap, so the mislabelled column can
    only be corrected by writing over it.

    Two things this deliberately does not do. It does not touch a row whose
    drug has no ChEMBL record, including every row still carrying a
    ``PDSP_`` or ``DGIDB_`` placeholder identifier, because nothing is known
    about those drugs to write. And it runs after de-duplication, so it cannot
    change which row survives; that is the whole reason the fields are not
    simply added to the affinity query (record 054, alternative 2).

    ``max_phase`` is read from the parent's own record, which is what removes
    the disagreement between a drug's rows, and it keeps the loader's existing
    cast: a missing phase becomes 0, ChEMBL's 0.5 becomes 0, and ChEMBL's -1,
    meaning clinical with the phase unknown, passes through. What that cast
    *means* is not settled here (record 054).
    """
    if df.empty or "drug_chembl_id" not in df.columns:
        return df
    identity = (
        chembl_name_index.identity_of_cid if chembl_name_index is not None else {}
    )
    if not identity:
        logger.info(
            "Drug identity annotation skipped: no ChEMBL identity index, so "
            "each row keeps the description its own query gave it"
        )
        return df

    df = df.copy()
    for col in _IDENTITY_COLUMNS:
        if col not in df.columns:
            df[col] = pd.NA

    cids = df["drug_chembl_id"].astype(object).astype(str)
    known = cids.map(lambda c: c in identity)
    if not known.any():
        return df

    def _field(name: str):
        return cids.map(
            lambda c: getattr(identity[c], name) if c in identity else None
        )

    before_keys = int(df.loc[known, "drug_inchikey"].notna().sum())

    def _written(col: str, attr: str) -> pd.Series:
        """The column after the annotation: the new value where the drug is
        known, the old one everywhere else.

        Built whole rather than assigned in place, because a described drug
        can have nothing recorded for a field and writing ``None`` into an
        ``int64`` or ``bool`` column raises rather than widening it.
        """
        current = pd.Series(df[col].to_numpy(), index=df.index, dtype="object")
        return current.where(~known, _field(attr))

    df["drug_inchikey"] = _written("drug_inchikey", "inchikey")
    df["drug_smiles"] = _written("drug_smiles", "smiles")
    df["molecule_type"] = _written("molecule_type", "molecule_type")
    df["is_withdrawn"] = (
        _written("is_withdrawn", "is_withdrawn").fillna(False).astype(bool)
    )
    df["has_boxed_warning"] = (
        _written("has_boxed_warning", "has_boxed_warning")
        .fillna(False).astype(bool)
    )
    # The parent's phase, through the cast the loader has always used.
    df["max_phase"] = (
        pd.to_numeric(_written("max_phase", "max_phase"), errors="coerce")
        .fillna(0).astype(int)
    )

    n_rows = int(known.sum())
    n_drugs = df.loc[known, "drug_chembl_id"].nunique()
    logger.info(
        "Drug identity annotation: %d rows over %d drugs described from their "
        "parent molecule (%d of those rows had an InChIKey before, %d have one "
        "now); %d rows withdrawn, %d with a boxed warning",
        n_rows, n_drugs, before_keys,
        int(df.loc[known, "drug_inchikey"].notna().sum()),
        int(df["is_withdrawn"].sum()), int(df["has_boxed_warning"].sum()),
    )
    return df


def merge_sources(
    dataframes: dict[str, pd.DataFrame],
    gene_id_converter: Optional[GeneIDConverter] = None,
    chembl_name_index: Optional[ChemblNameIndex] = None,
    parent_salt_unification: bool = True,
    annotate_dgidb_sources: bool = False,
    affinity_measurements: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Merge drug-target records from multiple sources.

    ChEMBL is the primary source.  PDSP records are matched to ChEMBL
    drugs by name (PDSP lacks InChIKey).  DGIdb records are matched by
    gene symbol + drug name; when ``chembl_name_index`` is provided
    they are additionally remapped via the tiered synonym index
    and any remaining real-``CHEMBL`` rows have their
    ``atc_codes`` / ``indication_mesh`` populated from the
    drug-level ChEMBL annotation dicts.  For the same drug-gene pair
    from multiple sources, the record with the richest data is kept
    and source fields are merged.

    Args:
        dataframes: Mapping of source name to DataFrame.
        gene_id_converter: For filling missing gene IDs.
        chembl_name_index: Optional :class:`ChemblNameIndex`.  When
            provided, DGIdb placeholder IDs are resolved through it,
            ATC propagation is applied post-dedup, and (with
            ``parent_salt_unification=True``) parent/salt CIDs are
            canonicalized before dedup.  No-op when ``None`` or when
            DGIdb is not in ``dataframes``.
        parent_salt_unification: When ``True`` (default) and
            ``chembl_name_index`` is provided, child / salt CIDs are
            rewritten to their parent CID via
            :func:`_canonicalize_to_parent_chembl_id` so the dedup
            step collapses parent + salt rows of the same compound
            into a single entity.  Set ``False`` to disable as a
            rollback / debugging escape hatch. See.
        annotate_dgidb_sources: When ``True``, add a ``dgidb_sources``
            column after the schema is finalised: for each drug-gene
            pair, the sorted list of its DGIdb claims as
            ``"<source database>:<raw interaction type>"`` (record 044).
            The claims are taken off the DGIdb rows before
            de-duplication, so every other column is the same as with
            ``False``.
        affinity_measurements: Every admitted ChEMBL measurement, from
            :func:`repogen.data.drug_affinity.load_affinity_measurements`.
            The per-pair affinity reduction (records 050, 051) runs after
            de-duplication over these together with the PDSP rows' own
            measurements. Omitted, the reduction still runs on the PDSP
            measurements alone, so a pair whose only evidence is ChEMBL
            keeps no value: pass the table whenever ChEMBL is loaded.

    Returns:
        Unified DataFrame conforming to DrugTargetRecord schema.

    Notes:
        Single-source inputs are routed through the same unified
        path as multi-source inputs (no special-case early return).
        This is required so parent/salt canonicalization +
        post-canonicalization dedup also fires on default
        ``sources=["chembl"]`` runs.  Matchers and propagation are
        gated and become no-ops when their inputs are empty or
        ``chembl_name_index`` is ``None``, so the behavior of
        single-source non-chembl loads is unchanged byte-for-byte.
    """
    chembl_df = dataframes.get("chembl", pd.DataFrame())
    pdsp_df = dataframes.get("pdsp", pd.DataFrame())
    dgidb_df = dataframes.get("dgidb", pd.DataFrame())
    creeds_df = dataframes.get("creeds", pd.DataFrame())
    dsigdb_df = dataframes.get("dsigdb", pd.DataFrame())

    if not chembl_df.empty and not pdsp_df.empty:
        pdsp_df = _match_pdsp_to_chembl(pdsp_df, chembl_df, chembl_name_index)

    # Each PDSP row is a measurement; its row identifier and relation leave
    # the rows here, with the drug identifiers already matched to ChEMBL.
    pdsp_measurements = pd.DataFrame()
    if not pdsp_df.empty:
        pdsp_df, pdsp_measurements = _take_pdsp_measurements(pdsp_df)

    if chembl_name_index is not None and not dgidb_df.empty:
        dgidb_df = _match_dgidb_to_chembl(dgidb_df, chembl_name_index)
    elif not dgidb_df.empty and "_drug_claim_name" in dgidb_df.columns:
        # Even without an index, strip the transient column so it
        # never reaches the merged DataFrame.
        dgidb_df = dgidb_df.drop(columns=["_drug_claim_name"])

    # DGIdb claims (source database, raw type) leave the rows here, after
    # the IDs are resolved and before de-duplication ranks rows by how
    # many fields they fill.
    dgidb_claims = pd.DataFrame()
    if not dgidb_df.empty:
        dgidb_df, dgidb_claims = _take_dgidb_claims(dgidb_df)

    # Same name-based placeholder->CHEMBL upgrade as
    # DGIdb, but driven by the simpler matcher (no _drug_claim_name
    # fallback).  Skipped silently when ``chembl_name_index`` is None
    # (e.g. when the caller did not load ChEMBL).
    if chembl_name_index is not None:
        if not creeds_df.empty:
            creeds_df = _match_expression_source_to_chembl(
                creeds_df, chembl_name_index, source_label="creeds",
            )
        if not dsigdb_df.empty:
            dsigdb_df = _match_expression_source_to_chembl(
                dsigdb_df, chembl_name_index, source_label="dsigdb",
            )

    all_dfs = [
        df for df in [chembl_df, pdsp_df, dgidb_df, creeds_df, dsigdb_df]
        if not df.empty
    ]
    if not all_dfs:
        return pd.DataFrame()

    combined = pd.concat(all_dfs, ignore_index=True, sort=False)

    # Parent/salt canonicalization runs AFTER all matchers
    # (so PDSP / DGIdb placeholder IDs already resolved to real
    # CHEMBL IDs are also canonicalized to their parent) and BEFORE
    # _deduplicate_records (so parent + salt rows on the same
    # gene_symbol get collapsed into a single (drug, gene) record).
    if parent_salt_unification and chembl_name_index is not None:
        combined = _canonicalize_to_parent_chembl_id(
            combined, chembl_name_index,
        )
        pmap = chembl_name_index.parent_chembl_id_of_cid
        if not dgidb_claims.empty:
            cids = dgidb_claims["drug_chembl_id"].astype(object).astype(str)
            dgidb_claims["drug_chembl_id"] = cids.map(pmap).fillna(cids).values
        if not pdsp_measurements.empty:
            # The same rewrite the rows get, so a measurement and its pair
            # agree on the drug identifier by construction.
            cids = pdsp_measurements["drug_chembl_id"].astype(object).astype(str)
            pdsp_measurements["drug_chembl_id"] = cids.map(pmap).fillna(cids).values

    if (
        not chembl_df.empty
        and (affinity_measurements is None or affinity_measurements.empty)
    ):
        logger.warning(
            "ChEMBL rows are present but no measurement table was passed: "
            "the per-pair affinity reduction has nothing to choose from, so "
            "pairs whose only evidence is ChEMBL will carry no affinity "
            "value. Pass affinity_measurements from "
            "drug_affinity.load_affinity_measurements()"
        )

    combined = _deduplicate_records(combined)

    # What each drug is, written on every one of its rows from the molecule
    # ChEMBL describes it on, so an affinity-only row is not left blank and
    # a drug does not describe itself two ways (record 054). After
    # de-duplication, like the affinity reduction below and
    # _enrich_pubchem_cid above, so it cannot change which row survives.
    combined = annotate_drug_identity(combined, chembl_name_index)

    # The affinity of each pair, chosen from every measurement of that pair
    # rather than from the row that happened to survive, and the record it
    # came from (records 050, 051).
    combined = annotate_with_affinity(
        combined,
        measurements_frame(affinity_measurements, pdsp_measurements),
    )

    if chembl_name_index is not None:
        loaded_ids: Optional[set[str]] = None
        if not chembl_df.empty and "drug_chembl_id" in chembl_df.columns:
            loaded_ids = set(
                chembl_df["drug_chembl_id"].dropna().astype(str).unique()
            )
        combined = _propagate_chembl_atc_to_remapped(
            combined, chembl_name_index, loaded_chembl_ids=loaded_ids,
        )

    result = _finalize_schema(combined)
    if annotate_dgidb_sources:
        result = _attach_dgidb_sources(result, dgidb_claims)
    return result


_DGIDB_CLAIM_COLS = ("_dgidb_source", "_dgidb_raw_type")


def _take_dgidb_claims(dgidb_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split the transient claim columns off the DGIdb rows.

    Returns the rows without them and a claims table keyed like the
    rows (``drug_chembl_id``, ``gene_symbol``) with ``dgidb_source`` and
    ``dgidb_raw_type``.  Rows from a loader that did not add the columns
    give an empty claims table.
    """
    present = [c for c in _DGIDB_CLAIM_COLS if c in dgidb_df.columns]
    if len(present) < len(_DGIDB_CLAIM_COLS):
        return dgidb_df.drop(columns=present), pd.DataFrame()
    claims = pd.DataFrame({
        "drug_chembl_id": dgidb_df["drug_chembl_id"].values,
        "gene_symbol": dgidb_df["gene_symbol"].values,
        "dgidb_source": dgidb_df["_dgidb_source"].values,
        "dgidb_raw_type": dgidb_df["_dgidb_raw_type"].values,
    })
    return dgidb_df.drop(columns=list(_DGIDB_CLAIM_COLS)), claims


_PDSP_MEASUREMENT_COLS = ("_pdsp_number", "_pdsp_relation")


def _take_pdsp_measurements(pdsp_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split the PDSP rows' measurement identity off the rows themselves.

    Every PDSP row is one measurement, so the rows are the measurement
    table; what the table needs and the rows must not carry is the file's
    row identifier and the Ki's relation. Taken off here, after the drug
    identifiers are matched to ChEMBL and before de-duplication ranks rows
    by how many fields they fill, exactly as :func:`_take_dgidb_claims`
    does, so adding them cannot change which row survives.

    Returns the rows without the two columns and a measurement table in
    :data:`repogen.data.drug_affinity.MEASUREMENT_COLUMNS`.
    """
    present = [c for c in _PDSP_MEASUREMENT_COLS if c in pdsp_df.columns]
    if len(present) < len(_PDSP_MEASUREMENT_COLS):
        return pdsp_df.drop(columns=present), pd.DataFrame()
    measurements = pd.DataFrame({
        "drug_chembl_id": pdsp_df["drug_chembl_id"].astype(str).values,
        "gene_symbol": pdsp_df["gene_symbol"].astype(str).values,
        "affinity_source": "pdsp",
        "affinity_record_id": pdsp_df["_pdsp_number"].astype(str).values,
        "affinity_assay_id": None,
        "affinity_assay_type": None,
        "affinity_relation": pdsp_df["_pdsp_relation"].values,
        "affinity_type": pdsp_df.get("affinity_type", "Ki"),
        "affinity_value": pd.to_numeric(
            pdsp_df.get("affinity_value"), errors="coerce"
        ).values,
        "affinity_unit": pdsp_df.get("affinity_unit", "nM"),
        "pchembl_value": pd.to_numeric(
            pdsp_df.get("pchembl_value"), errors="coerce"
        ).values,
    })
    return pdsp_df.drop(columns=list(_PDSP_MEASUREMENT_COLS)), measurements


def _attach_dgidb_sources(result: pd.DataFrame, claims: pd.DataFrame) -> pd.DataFrame:
    """Add ``dgidb_sources``: each pair's DGIdb claims as ``"source:type"``."""
    out = result.copy()
    out["dgidb_sources"] = None
    if out.empty or claims.empty:
        return out
    c = claims.dropna(subset=["drug_chembl_id", "gene_symbol"])
    labels = c["dgidb_source"].astype(str) + ":" + c["dgidb_raw_type"].astype(str).str.lower()
    by_pair = (
        pd.DataFrame({"drug_chembl_id": c["drug_chembl_id"].astype(str),
                      "gene_symbol": c["gene_symbol"].astype(str),
                      "claim": labels.values})
        .groupby(["drug_chembl_id", "gene_symbol"])["claim"]
        .apply(lambda s: sorted(set(s)))
        .to_dict()
    )
    keys = zip(out["drug_chembl_id"].astype(str), out["gene_symbol"].astype(str))
    out["dgidb_sources"] = [by_pair.get(k) for k in keys]
    return out


def _match_pdsp_to_chembl(
    pdsp_df: pd.DataFrame,
    chembl_df: pd.DataFrame,
    index: Optional[ChemblNameIndex] = None,
) -> pd.DataFrame:
    """Upgrade PDSP placeholder IDs to real ChEMBL IDs where possible.

    A PDSP row names its drug and nothing else, so the only way to tell that
    it describes the same compound as a ChEMBL molecule is the name. Three
    things were wrong with how that was done, and all three made the answer
    depend on the order the ChEMBL frame happened to arrive in.

    The frame was first collapsed to one row per molecule by
    ``drop_duplicates``, which keeps whichever row comes first. The affinity
    query selects no InChIKey and the mechanism query selects it, so a
    molecule reachable by both has rows with a key and rows without, and
    whichever survived decided whether that molecule had a key to give at
    all: 2,137 of the rows that reach this function rest on such a molecule,
    and in practice the key was lost on 2,032 of them. The key is now taken
    over all of a molecule's rows instead.

    The identifier and the key were then looked up in two separate
    dictionaries keyed by name, so a row could take one molecule's identifier
    with another molecule's key. The key is now read through the identifier
    this function chooses, which removes that case with the first.

    Finally, a name that more than one molecule carries went to whichever
    molecule came first. 28 names in the frame are shared after salts are
    folded onto their parents, and 4 of them are names PDSP uses, on 76 rows.
    All four are approved drugs where one molecule sits at phase 4 and the
    other records no phase, and Branch A drops a ChEMBL-sourced molecule
    below phase 1 together with every row it carries, so guessing wrongly
    discards the drug's whole PDSP profile. The molecule whose own record
    holds the strictly highest clinical phase now wins; where none does, the
    row keeps its placeholder identifier and the refusal is counted. Run over
    every shared name in the frame this decides 15 and refuses 13, which are
    names like "COPPER COMPLEX" and "ISOMER A".

    Without a name index there are no phases to compare, so every shared name
    is refused rather than guessed.
    """
    if pdsp_df.empty or chembl_df.empty:
        return pdsp_df

    frame = chembl_df.loc[
        chembl_df["drug_chembl_id"].astype(str).str.startswith("CHEMBL")
    ].copy()
    frame["_name_upper"] = (
        frame["drug_name"].astype(str).str.upper().str.strip()
    )
    frame = frame[frame["_name_upper"] != ""]
    if frame.empty:
        return pdsp_df

    # One key per molecule, over all of that molecule's rows, taken in sorted
    # order so that two runs agree.
    key_of_cid: dict[str, str] = {}
    if "drug_inchikey" in frame.columns:
        keyed = frame.dropna(subset=["drug_inchikey"])
        if not keyed.empty:
            key_of_cid = (
                keyed.groupby(keyed["drug_chembl_id"].astype(str))["drug_inchikey"]
                .agg(lambda s: sorted({str(v) for v in s})[0])
                .to_dict()
            )

    parent_of = dict(index.parent_chembl_id_of_cid) if index else {}
    phase_of = dict(index.max_phase_of_cid) if index else {}

    name_to_cid: dict[str, str] = {}
    refused: set[str] = set()
    n_shared = 0
    for name, group in frame.groupby("_name_upper")["drug_chembl_id"]:
        cids = sorted({str(c) for c in group})
        parents = sorted({parent_of.get(c, c) for c in cids})
        if len(parents) == 1:
            # One compound, however many salts of it the frame holds.
            name_to_cid[name] = parents[0] if parents[0] in cids else cids[0]
            continue
        n_shared += 1
        phases = {p: phase_of.get(p) for p in parents}
        known = [p for p in parents if phases[p] is not None]
        if known:
            top = max(phases[p] for p in known)
            winners = [p for p in known if phases[p] == top]
            if len(winners) == 1:
                name_to_cid[name] = winners[0]
                continue
        refused.add(name)

    pdsp_df = pdsp_df.copy()
    pdsp_name_upper = pdsp_df["drug_name"].astype(str).str.upper().str.strip()
    mapped_ids = pdsp_name_upper.map(name_to_cid)
    pdsp_df["drug_chembl_id"] = mapped_ids.fillna(pdsp_df["drug_chembl_id"])

    # The key belongs to the identifier this function chose, not to a name.
    mapped_keys = mapped_ids.map(key_of_cid)
    if "drug_inchikey" not in pdsp_df.columns:
        pdsp_df["drug_inchikey"] = mapped_keys
    else:
        pdsp_df["drug_inchikey"] = pdsp_df["drug_inchikey"].fillna(mapped_keys)

    n_matched = int(
        pdsp_df["drug_chembl_id"].astype(str).str.startswith("CHEMBL").sum()
    )
    n_refused_rows = int(pdsp_name_upper.isin(refused).sum())
    logger.info(
        "PDSP->ChEMBL name matching: %d / %d rows matched (%.0f%%); of the %d "
        "names more than one compound carries, %d were decided by clinical "
        "phase and %d refused, leaving %d rows with their placeholder "
        "identifier",
        n_matched, len(pdsp_df), 100 * n_matched / max(len(pdsp_df), 1),
        n_shared, n_shared - len(refused), len(refused), n_refused_rows,
    )
    if not phase_of:
        logger.warning(
            "No ChEMBL name index was given, so no clinical phase was "
            "available and every shared drug name was refused"
        )
    return pdsp_df


def _match_dgidb_to_chembl(
    dgidb_df: pd.DataFrame,
    index: ChemblNameIndex,
) -> pd.DataFrame:
    """Upgrade DGIdb placeholder IDs to real ChEMBL IDs via the synonym index.

    For each row whose ``drug_chembl_id`` is not already a real
    ``CHEMBL\\d+`` token, attempt :func:`_resolve_synonym_index` on
    the row's ``drug_name``; if that misses, fall back to the
    ``_drug_claim_name`` carried from :func:`load_dgidb`.

    This function is a pure ``drug_chembl_id`` rewriter.  It does
    not mutate ``confidence`` - multi-source confidence upgrade is
    centralized in :func:`_deduplicate_records` and pre-mutating here
    would bias downstream ``confidence_filter`` behavior.

    The transient ``_drug_claim_name`` column is always dropped
    from the returned DataFrame (primary mitigation against schema
    leakage; :func:`_finalize_schema` provides a defensive net).
    """
    if dgidb_df.empty:
        return dgidb_df

    out = dgidb_df.copy()

    has_real_id = out["drug_chembl_id"].astype(str).str.startswith("CHEMBL")
    needs_resolve = ~has_real_id

    counters: dict[str, int] = defaultdict(int)
    new_ids = out["drug_chembl_id"].copy()

    drug_names = out["drug_name"].astype(object)
    if "_drug_claim_name" in out.columns:
        claim_names = out["_drug_claim_name"].astype(object)
    else:
        claim_names = pd.Series([""] * len(out), index=out.index, dtype=object)

    for idx in out.index[needs_resolve]:
        n = drug_names.loc[idx]
        cid, origin = _resolve_synonym_index(n, index)
        if cid is None:
            cn = claim_names.loc[idx]
            if cn and (not isinstance(n, str) or _normalize_drug_name(cn) != _normalize_drug_name(n)):
                cid_c, origin_c = _resolve_synonym_index(cn, index)
                if cid_c is not None:
                    new_ids.loc[idx] = cid_c
                    counters[f"claim:{origin_c}"] += 1
                    continue
            counters[f"name:{origin}"] += 1
        else:
            new_ids.loc[idx] = cid
            counters[f"name:{origin}"] += 1

    out["drug_chembl_id"] = new_ids

    n_total = int(needs_resolve.sum())
    n_resolved_now = int(
        out.loc[needs_resolve, "drug_chembl_id"]
        .astype(str)
        .str.startswith("CHEMBL")
        .sum()
    )
    logger.info(
        "DGIdb->ChEMBL synonym matching: %d / %d placeholder rows upgraded "
        "to real ChEMBL IDs (%.1f%%)",
        n_resolved_now, n_total,
        100.0 * n_resolved_now / max(n_total, 1),
    )
    if counters:
        breakdown = ", ".join(f"{k}={v}" for k, v in sorted(counters.items()))
        logger.info("  resolution breakdown: %s", breakdown)

    if "_drug_claim_name" in out.columns:
        out = out.drop(columns=["_drug_claim_name"])

    return out


def _match_expression_source_to_chembl(
    df: pd.DataFrame,
    index: ChemblNameIndex,
    source_label: str,
) -> pd.DataFrame:
    """Upgrade expression-source placeholder IDs to real ChEMBL IDs.

    Mirrors :func:`_match_dgidb_to_chembl` for
    expression-perturbation sources (CREEDS, DSigDB) which carry only a
    single ``drug_name`` column (no ``_drug_claim_name`` fallback).
    Placeholder IDs (e.g. ``CREEDS_<name>``, ``DSIGDB_<name>``) are
    resolved through :func:`_resolve_synonym_index` so the dedup step
    can collapse the same compound across target-family and
    expression sources.

    Like :func:`_match_dgidb_to_chembl` this is a **pure
    ``drug_chembl_id`` rewriter** - confidence-upgrade is centralised
    in :func:`_deduplicate_records` (where the tokenised
    target-family rule means an expression-only co-occurrence does
    NOT trigger the upgrade).
    """
    if df.empty:
        return df

    out = df.copy()
    has_real_id = out["drug_chembl_id"].astype(str).str.startswith("CHEMBL")
    needs_resolve = ~has_real_id

    counters: dict[str, int] = defaultdict(int)
    new_ids = out["drug_chembl_id"].copy()
    drug_names = out["drug_name"].astype(object)

    for idx in out.index[needs_resolve]:
        cid, origin = _resolve_synonym_index(drug_names.loc[idx], index)
        if cid is not None:
            new_ids.loc[idx] = cid
            counters[f"name:{origin}"] += 1
        else:
            counters[f"name:{origin}"] += 1

    out["drug_chembl_id"] = new_ids

    n_total = int(needs_resolve.sum())
    n_resolved_now = int(
        out.loc[needs_resolve, "drug_chembl_id"]
        .astype(str)
        .str.startswith("CHEMBL")
        .sum()
    )
    logger.info(
        "%s->ChEMBL synonym matching: %d / %d placeholder rows upgraded "
        "to real ChEMBL IDs (%.1f%%)",
        source_label.upper(), n_resolved_now, n_total,
        100.0 * n_resolved_now / max(n_total, 1),
    )
    if counters:
        breakdown = ", ".join(f"{k}={v}" for k, v in sorted(counters.items()))
        logger.info("  resolution breakdown: %s", breakdown)

    return out


def _propagate_chembl_atc_to_remapped(
    combined_df: pd.DataFrame,
    index: ChemblNameIndex,
    loaded_chembl_ids: Optional[set[str]] = None,
) -> pd.DataFrame:
    """Strictly-additive ATC/indication propagation for remapped rows.

    For every row whose ``drug_chembl_id`` is a real ``CHEMBL\\d+``
    token, fill ``atc_codes`` from ``index.chembl_to_atc.get(cid)``
    when the column is empty/null, and similarly for
    ``indication_mesh`` from ``index.chembl_to_ind``.

    Idempotent for rows already populated by the ChEMBL merge.
    Logs a coverage summary partitioned by whether the cid is in
    ``loaded_chembl_ids`` (post-merge cross-source) versus
    "ghost-but-ATC-coded" (real ChEMBL drug whose pharmacology was
    not loaded under the current scope but whose ATC is still
    propagated).
    """
    if combined_df.empty:
        return combined_df

    if "drug_chembl_id" not in combined_df.columns:
        return combined_df

    cid_str = combined_df["drug_chembl_id"].astype(object).astype(str)
    is_real = cid_str.str.startswith("CHEMBL")

    if not is_real.any():
        return combined_df

    atc_dict = index.chembl_to_atc
    ind_dict = index.chembl_to_ind

    n_atc_filled = 0
    n_ind_filled = 0
    n_in_loaded = 0
    n_ghost_with_atc = 0
    n_no_atc = 0

    df = combined_df.copy()
    if "atc_codes" not in df.columns:
        df["atc_codes"] = None
    if "indication_mesh" not in df.columns:
        df["indication_mesh"] = None

    atc_col = df["atc_codes"]
    ind_col = df["indication_mesh"]

    for idx in df.index[is_real]:
        cid = cid_str.loc[idx]
        if loaded_chembl_ids is not None:
            if cid in loaded_chembl_ids:
                n_in_loaded += 1
            elif cid in atc_dict:
                n_ghost_with_atc += 1
            else:
                n_no_atc += 1
        if _is_missing(atc_col.loc[idx]):
            atc_val = atc_dict.get(cid)
            if atc_val:
                atc_col.loc[idx] = list(atc_val)
                n_atc_filled += 1
        if _is_missing(ind_col.loc[idx]):
            ind_val = ind_dict.get(cid)
            if ind_val:
                ind_col.loc[idx] = list(ind_val)
                n_ind_filled += 1

    df["atc_codes"] = atc_col
    df["indication_mesh"] = ind_col

    if loaded_chembl_ids is not None:
        logger.info(
            "ChEMBL ATC propagation to remapped rows: %d filled (atc), %d filled (indication); "
            "of remapped real-CHEMBL rows: %d in loaded ChEMBL, %d ghost-but-ATC-coded, %d no-ATC",
            n_atc_filled, n_ind_filled,
            n_in_loaded, n_ghost_with_atc, n_no_atc,
        )
    else:
        logger.info(
            "ChEMBL ATC propagation to remapped rows: %d filled (atc), %d filled (indication)",
            n_atc_filled, n_ind_filled,
        )

    return df


_LIST_LIKE_COLS = frozenset({"atc_codes", "indication_mesh", "source_pmids"})


def _is_missing(value: object) -> bool:
    """Check if a dedup cell value is missing, handling list-like fields safely."""
    if value is None:
        return True
    if isinstance(value, (list, tuple, set)):
        return len(value) == 0
    try:
        return bool(pd.isna(value))
    except (ValueError, TypeError):
        return False


def _merge_list_values(series: pd.Series) -> list | None:
    """Merge list-like column values across duplicate rows (unique, order-preserved)."""
    seen: set = set()
    merged: list = []
    for val in series:
        if val is None or (isinstance(val, float) and pd.isna(val)):
            continue
        items = val if isinstance(val, (list, tuple, set)) else [val]
        for item in items:
            if item is not None and item not in seen:
                seen.add(item)
                merged.append(item)
    return merged if merged else None


_TARGET_SOURCE_FAMILY: frozenset[str] = frozenset({"chembl", "pdsp", "dgidb"})

#: Sources in the order de-duplication prefers them when two rows of a pair
#: fill the same number of fields (record 050). ChEMBL
#: first because its rows are the ones carrying curated mechanisms.
_SOURCE_ORDER: tuple[str, ...] = ("chembl", "pdsp", "dgidb", "creeds", "dsigdb")


def _dedup_sort_keys(df: pd.DataFrame) -> pd.DataFrame:
    """The tie-break columns that give de-duplication a total order.

    Richness decides first, as it always has. Where rows tie on it the
    order was the order the rows arrived in, which made the surviving row,
    and so the pair's interaction type, phase and affinity, depend on the
    machine and on the input (record 050; phase 1 measured 751 pairs whose
    interaction type moved when the input rows were shuffled). The keys
    here are source, in :data:`_SOURCE_ORDER`, and then the row's own
    values as text. Two rows that tie on all three are the same row in
    every column that is kept, so which of them survives cannot be
    observed.
    """
    rank = {name: i for i, name in enumerate(_SOURCE_ORDER)}
    first_token = (
        df["source"].fillna("").astype(str).str.lower()
        .str.split(",").str[0].str.strip()
    )
    out = pd.DataFrame(index=df.index)
    out["_source_rank"] = first_token.map(rank).fillna(len(rank)).astype(int)
    value_cols = [c for c in df.columns if c not in ("_richness", "source")]
    content = pd.Series("", index=df.index)
    # ``repr`` per cell rather than a frame-wide cast: the columns hold
    # lists, nullable integers and floats beside strings, and only an
    # elementwise call is guaranteed to give text for all of them.
    for col in value_cols:
        content = content + "|" + df[col].map(repr).astype(str)
    out["_content"] = content
    return out


def _deduplicate_records(df: pd.DataFrame) -> pd.DataFrame:
    """Deduplicate drug-gene pairs, keeping the richest record.

    When the same drug-gene pair appears from multiple sources, keep
    the record with the most populated fields.  Merge the ``source``
    column (comma-separated) and upgrade confidence if multiple
    independent sources agree.  List-like columns are merged across
    duplicates (unique values, order-preserved).

    Confidence upgrade:
        Only target-family source agreement (≥2 distinct of
        ``chembl``, ``pdsp``, ``dgidb``) triggers an upgrade to
        ``"high"``.  Mixed target+expression evidence (e.g. ChEMBL +
        CREEDS) does not upgrade because direct binding and
        downstream expression perturbation are not independent
        confirmations of the same biological claim.

        The check tokenises every row's ``source`` string by comma so
        compound tokens (``"chembl,dgidb"`` already merged from a
        prior dedup pass) are counted correctly.
    """
    if df.empty:
        return df

    key_cols = ["drug_chembl_id", "gene_symbol"]
    if not all(c in df.columns for c in key_cols):
        return df

    df = df.copy()
    df["_richness"] = df.notna().sum(axis=1)

    # The rows of pairs that appear more than once are the only ones whose
    # order can decide anything, so the tie-break keys are built for those
    # alone: on a full ChEMBL load that is a small part of the table.
    duplicated = df.duplicated(subset=key_cols, keep=False)
    if duplicated.any():
        keys = _dedup_sort_keys(df.loc[duplicated])
        order = keys.sort_values(["_source_rank", "_content"], kind="stable").index
        ordered = df.loc[duplicated].loc[order]
        df = pd.concat([df.loc[~duplicated], ordered], sort=False)

    groups = []
    for _, group in df.groupby(key_cols, sort=False):
        if len(group) == 1:
            groups.append(group.iloc[0])
            continue

        group = group.sort_values("_richness", ascending=False, kind="stable")
        best = group.iloc[0].copy()

        # The clinical phase of a pair is the highest its rows carry, not
        # the surviving row's (record 050). A salt record
        # at phase 0 beside its parent at phase 4 used to give the pair
        # whichever row filled more fields, and Branch A filters drugs on a
        # per-drug maximum of this column.
        if "max_phase" in group.columns:
            phases = pd.to_numeric(group["max_phase"], errors="coerce")
            if phases.notna().any():
                best["max_phase"] = int(phases.max())

        # Tokenise per-row so compound source
        # strings (e.g. "chembl,dgidb" merged in an earlier dedup
        # pass) are unioned at the atomic-token level, not treated
        # as opaque list elements.
        all_tokens: set[str] = set()
        for s in group["source"].dropna():
            for tok in str(s).split(","):
                tok = tok.strip().lower()
                if tok:
                    all_tokens.add(tok)
        best["source"] = ",".join(sorted(all_tokens))

        target_tokens = all_tokens & _TARGET_SOURCE_FAMILY
        if len(target_tokens) >= 2 and best.get("confidence") != "high":
            best["confidence"] = "high"

        for col in group.columns:
            if col in _LIST_LIKE_COLS:
                merged = _merge_list_values(group[col])
                if merged is not None:
                    best[col] = merged
            elif _is_missing(best.get(col)):
                non_null = group[col].dropna()
                if not non_null.empty:
                    best[col] = non_null.iloc[0]

        groups.append(best)

    result = pd.DataFrame(groups).reset_index(drop=True)
    result = result.drop(columns=["_richness"], errors="ignore")

    # The table's row order is part of its determinism: it decides which of
    # several tied drugs a reader of the enrichment metadata sees as the
    # top one, and which drug represents a collapsed PDSP signature
    # (record 010). The pair key is unique here, so sorting on it is a
    # total order.
    result = result.sort_values(key_cols, kind="stable").reset_index(drop=True)

    logger.info(
        "Deduplication: %d -> %d records", len(df), len(result),
    )
    return result


def _finalize_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure all DrugTargetRecord columns exist with correct types."""
    if df.empty:
        return df

    schema_cols = {
        "drug_name": str,
        "drug_chembl_id": str,
        "drug_inchikey": str,
        "drug_pubchem_cid": str,
        "drug_smiles": str,
        "gene_symbol": str,
        "gene_ensembl_id": str,
        "gene_uniprot_id": str,
        "gene_entrez_id": "Int64",
        "interaction_type": str,
        "action_type": str,
        "mechanism_of_action": str,
        "pchembl_value": float,
        "affinity_value": float,
        "affinity_type": str,
        "affinity_unit": str,
        # Where the affinity came from, and why it is absent (record 051).
        "affinity_source": str,
        "affinity_record_id": str,
        "affinity_assay_id": str,
        "affinity_assay_type": str,
        "affinity_relation": str,
        "affinity_n": "Int64",
        "affinity_spread": float,
        "affinity_route": str,
        "affinity_missing_reason": str,
        "max_phase": int,
        "atc_codes": object,
        "indication_mesh": object,
        "molecule_type": str,
        "is_withdrawn": bool,
        "has_boxed_warning": bool,
        "source": str,
        "confidence": str,
        "source_pmids": object,
    }

    # The barrier columns, taken from the one place their types are declared
    # so the canonical schema cannot drift from what the annotation writes
    # (criterion A12). They are filled later, in load_drug_targets, because
    # the curated label needs drug_pubchem_cid; declared here so a table that
    # never reached that step still carries them, empty, and so their order in
    # the table is the schema's rather than the order they were appended in.
    schema_cols.update(BARRIER_DTYPES)

    for col, dtype in schema_cols.items():
        if col not in df.columns:
            if dtype == "Int64":
                df[col] = pd.array([pd.NA] * len(df), dtype="Int64")
            elif dtype is object:
                df[col] = None
            elif dtype is bool:
                df[col] = False
            elif dtype is int:
                df[col] = 0
            elif dtype is float:
                df[col] = float("nan")
            else:
                df[col] = pd.NA

    if "gene_entrez_id" in df.columns and df["gene_entrez_id"].dtype != pd.Int64Dtype():
        df["gene_entrez_id"] = pd.to_numeric(
            df["gene_entrez_id"], errors="coerce"
        ).astype("Int64")

    if "gene_entrez_id" in df.columns:
        n_total = len(df)
        n_null = int(df["gene_entrez_id"].isna().sum())
        if n_null == n_total:
            logger.warning(
                "gene_entrez_id is null for ALL %d records. "
                "Check that reference.ncbi_gene_info and "
                "reference.ncbi_gene_history are set in configs/reference.yaml.",
                n_total,
            )
        elif n_null > 0:
            logger.info(
                "Entrez ID coverage: %d / %d records (%.1f%%) have gene_entrez_id",
                n_total - n_null,
                n_total,
                100.0 * (n_total - n_null) / n_total,
            )

    desired_order = [c for c in schema_cols if c in df.columns]
    extra_cols = [c for c in df.columns if c not in schema_cols]
    if extra_cols:
        # Defensive net: any transient or helper column that escaped
        # earlier dedup/strip steps is dropped here so the canonical
        # schema is the strict superset of output columns.  This is a
        # behavior tightening (not a contract change) and guards
        # against future leakage of leading-underscore columns.
        logger.debug(
            "_finalize_schema: dropping %d non-schema column(s): %s",
            len(extra_cols), extra_cols,
        )
    df = df[desired_order]

    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _standardize_interaction_type(raw: object) -> str:
    """Map a raw action_type string to a canonical interaction type."""
    if pd.isna(raw) or not str(raw).strip():
        return "other"
    raw_str = str(raw).strip()
    return INTERACTION_TYPE_STANDARDISATION.get(
        raw_str,
        INTERACTION_TYPE_STANDARDISATION.get(raw_str.upper(), "other"),
    )


def _parse_pipe_list(value: object) -> Optional[list[str]]:
    """Parse a pipe-delimited string into a list, or return None."""
    if pd.isna(value) or not str(value).strip():
        return None
    items = [v.strip() for v in str(value).split("|") if v.strip()]
    return items if items else None


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Load drug-target interactions from ChEMBL/PDSP/DGIdb"
    )
    parser.add_argument(
        "--chembl-sqlite", type=Path, required=True,
        help="Path to ChEMBL SQLite database",
    )
    parser.add_argument(
        "--pdsp-csv", type=Path, default=None,
        help="Path to PDSP Ki database CSV",
    )
    parser.add_argument(
        "--dgidb-tsv", type=Path, default=None,
        help="Path to DGIdb interactions TSV",
    )
    parser.add_argument(
        "--biomart-dir", type=Path,
        default=Path("resources/reference"),
        help="Directory containing BioMart dictionary files",
    )
    parser.add_argument(
        "--gene-info", type=Path, default=None,
        help="Path to NCBI gene_info.gz",
    )
    parser.add_argument(
        "--gene-history", type=Path, default=None,
        help="Path to NCBI gene_history.gz",
    )
    parser.add_argument(
        "--output", type=Path, required=True,
        help="Output Parquet file path",
    )
    parser.add_argument(
        "--min-pchembl", type=float, default=None,
        help="Minimum pChEMBL value",
    )
    parser.add_argument(
        "--max-phase", type=int, default=None,
        help="Minimum clinical phase filter",
    )
    parser.add_argument(
        "--chembl-scope", type=str, default="mechanism_only",
        choices=["mechanism_only", "mechanism_or_affinity"],
        help="ChEMBL inclusion mode (default: mechanism_only)",
    )
    parser.add_argument(
        "--unichem-mapping", type=Path, default=None,
        help="UniChem src1src22.txt.gz (ChEMBL->PubChem CID mapping)",
    )
    parser.add_argument(
        "--barrier-labels", type=Path, default=None,
        help=(
            "Pinned B3DB classification TSV, for the curated blood-brain "
            "barrier label. Matched on PubChem CID, so it needs "
            "--unichem-mapping to reach anything"
        ),
    )
    parser.add_argument(
        "--parent-salt-unification",
        dest="parent_salt_unification",
        action="store_true",
        default=True,
        help="Collapse child/salt CHEMBL IDs onto parent CID "
             "before drug-gene dedup (default: enabled).",
    )
    parser.add_argument(
        "--no-parent-salt-unification",
        dest="parent_salt_unification",
        action="store_false",
        help="Disable parent/salt unification (rollback / debug).",
    )
    parser.add_argument(
        "--expression-sources", type=str, default="",
        help=(
            "comma-separated expression-perturbation "
            "sources (subset of 'creeds,dsigdb').  Strictly disjoint "
            "from target-family sources.  Empty (default) means "
            "TARGETS-only (byte-identical to the previous behaviour)."
        ),
    )
    parser.add_argument(
        "--creeds-path", type=Path, default=None,
        help=(
            "Path to CREEDS single_drug_perturbations JSON.  "
            "Required iff 'creeds' is in --expression-sources."
        ),
    )
    parser.add_argument(
        "--dsigdb-path", type=Path, default=None,
        help=(
            "Path to DSigDB D3 GMT-like file.  Required iff "
            "'dsigdb' is in --expression-sources."
        ),
    )
    parser.add_argument(
        "--routes-output", type=Path, default=None,
        help=(
            "Where to write the curated ChEMBL mechanism pairs that the "
            "drug table lacks (record 042), read by Branch C only."
        ),
    )
    args = parser.parse_args()

    sources = ["chembl"]
    if args.pdsp_csv:
        sources.append("pdsp")
    if args.dgidb_tsv:
        sources.append("dgidb")

    expression_sources: list[str] = []
    if args.expression_sources:
        expression_sources = [
            s.strip().lower()
            for s in args.expression_sources.split(",")
            if s.strip()
        ]

    biomart = {
        "ensembl_to_name": args.biomart_dir / "biomart_dico1",
        "name_to_ensembl": args.biomart_dir / "biomart_dico2",
        "uniprot_to_ensembl": args.biomart_dir / "biomart_dico3",
    }
    converter = GeneIDConverter(
        biomart_dicts=biomart,
        entrez_mapping_file=args.gene_info,
        gene_history_file=args.gene_history,
    )

    result_df = load_drug_targets(
        chembl_sqlite=args.chembl_sqlite,
        pdsp_csv=args.pdsp_csv,
        dgidb_tsv=args.dgidb_tsv,
        gene_id_converter=converter,
        sources=sources,
        min_pchembl=args.min_pchembl,
        max_phase_filter=args.max_phase,
        chembl_scope=args.chembl_scope,
        unichem_mapping=args.unichem_mapping,
        barrier_labels=args.barrier_labels,
        parent_salt_unification=args.parent_salt_unification,
        expression_sources=expression_sources,
        creeds_path=args.creeds_path,
        dsigdb_path=args.dsigdb_path,
        annotate_dgidb_sources=True,
    )

    # Route, curated action and direction of each pair (records 042, 045,
    # 047), added as new columns; Branch A and B do not read them.
    from repogen.data.drug_mechanisms import (
        annotate_with_mechanisms,
        load_curated_mechanism_pairs,
        mechanism_rows_missing_from,
    )

    mechanism_pairs = load_curated_mechanism_pairs(args.chembl_sqlite, converter)
    result_df = annotate_with_mechanisms(result_df, mechanism_pairs)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result_df.to_parquet(output_path, engine="pyarrow", index=False)
    logger.info("Saved %d records to %s", len(result_df), output_path)

    if args.routes_output is not None:
        routes_df = mechanism_rows_missing_from(result_df, mechanism_pairs)
        # These rows carried no structure at all, so Branch C reported no
        # InChIKey for a pair whose only evidence is a curated mechanism
        # (record 054). The index is rebuilt here rather than returned by
        # load_drug_targets, for the reason that function already gives for
        # building it internally: changing its return type reaches the CLI,
        # the tests and every Snakemake rule, and a second read-only scan of
        # ChEMBL costs seconds against a loader run of minutes.
        if not routes_df.empty:
            try:
                routes_index = load_chembl_synonym_index(
                    args.chembl_sqlite,
                    extra_cids=set(
                        routes_df["drug_chembl_id"].dropna().astype(str)
                    ),
                )
                routes_df = annotate_drug_identity(routes_df, routes_index)
            except Exception as exc:  # pragma: no cover - defensive
                logger.warning(
                    "Could not describe the curated mechanism pairs from "
                    "ChEMBL (%s); the routes file keeps the columns it had",
                    exc,
                )
        routes_path = Path(args.routes_output)
        routes_path.parent.mkdir(parents=True, exist_ok=True)
        routes_df.attrs["provenance"] = {
            "chembl_sqlite": str(args.chembl_sqlite),
            "drug_table": str(output_path),
            "drug_table_rows": int(len(result_df)),
            "curated_pairs": int(len(mechanism_pairs)),
            "pairs_missing_from_table": int(len(routes_df)),
        }
        routes_df.to_parquet(routes_path, engine="pyarrow", index=False)
        logger.info("Saved %d curated mechanism pairs missing from the table to %s",
                    len(routes_df), routes_path)
