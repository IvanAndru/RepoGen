"""The affinity kept for a drug-gene pair, and the measurement it came from.

Records 050 and 051 (drug property audit, phase 2). In 2.1.0 the drug
table's affinity was whatever row survived de-duplication, which ranks rows
by how many fields they fill and settles ties by row order, so the kept
value was neither the strongest measurement nor any stated statistic, and it
depended on the order the input happened to arrive in. Nothing recorded
which measurement it was.

This module reduces every drug-gene pair's affinity in its own step, over
every measurement of that pair, and writes the value together with the
record it came from. The rule, in full:

1. A measurement counts for a pair when it is on the pair's gene, on a
   molecule of the pair's drug, and from a source the pair already rests on:
   a pair with no ChEMBL evidence is not given a ChEMBL value, and a pair
   with no PDSP evidence is not given a PDSP one. Pairs are neither created
   nor removed here. Salts reach their parent through the same map the
   loader rewrites the rows with, so the two sides agree on the drug by
   construction; a molecule that map does not cover keeps its own
   identifier on both sides, which means the family a pair reduces over is
   the family the loader resolves, not every molecule ChEMBL's hierarchy
   relates. A pair can therefore gain a value it did not report before,
   where a measurement sat on a row that did not survive de-duplication or
   on one the loading scope excluded; ``affinity_n`` says how many
   measurements stand behind each value.
2. Only exact measurements enter the statistic. A censored value (PDSP's
   ``Ki <``, record 049) says the drug binds at least that strongly but
   carries no number, so it can justify a pair without supplying a value.
3. Measurement types are kept apart, because an equilibrium constant and an
   assay-dependent value are not interchangeable: IC50 depends on substrate
   concentration through the Cheng-Prusoff relation. The first type tier
   present is used and the others are ignored, in the order
   :data:`AFFINITY_TIERS`: Kd and Ki, then IC50, then EC50.
4. Within that tier the kept value is the lower median of the exact
   measurements, that is the element at index ``(n - 1) // 2`` of the sorted
   values. For one measurement it is that measurement; for two it is the
   weaker; it is always an actual measurement, never an average of two, so
   the record it came from can be named. For an even count this understates
   the pair by half the gap between the two central measurements. That cost
   is accepted because the value has to be one measurement for its record to
   be nameable, and ``affinity_spread`` recovers the stronger one wherever
   the tier holds one or two measurements. The maximum is not used: its
   excess over a central value grows with the number of measurements, so a
   pair's affinity would partly measure how often the pair was studied, and
   it takes an upward recording error wherever one exists. Public values for
   one compound and target disagree by more than one log unit on about a
   quarter of pairs measured in different assays.
5. Measurements that tie on the kept value are ordered by source (ChEMBL
   before PDSP) and then by record identifier, numerically, so the chosen
   record does not depend on the order the rows arrived in.
6. Where the loader is given a potency floor (``--min-pchembl``), it applies
   to each measurement before the tier and the median are taken, so the kept
   value cannot sit below the floor the pair was admitted on. Branch A's
   ``min_pchembl`` is a different setting, applied to the finished table.

Everything the rule used is then written beside the value: its source,
record, assay, assay type and relation, how many exact measurements of that
tier the pair had and how far apart they were, the route by which it reaches
the gene, and, where there is no value, which of four reasons that is
(:data:`MISSING_REASONS`).

The step runs after de-duplication, on the finished pairs, in the manner of
:mod:`repogen.data.drug_mechanisms`: it reads no surviving row and changes
no other column, so which row survives cannot decide the affinity any more
and cannot be decided by it either.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from repogen.utils.logging import setup_logging

# The project's own configuration, not ``logging.getLogger``: with the plain
# logger this module's counts went nowhere in a pipeline run, so the one
# place that reports how many pairs changed was silent in the log that is
# the evidence for the run.
logger = setup_logging(__name__)

__all__ = [
    "AFFINITY_TIERS",
    "MISSING_REASONS",
    "PROVENANCE_COLUMNS",
    "VALUE_COLUMNS",
    "MEASUREMENT_COLUMNS",
    "annotate_with_affinity",
    "load_affinity_measurements",
    "measurements_frame",
    "select_per_pair",
]

#: Measurement types in the order the rule prefers them; the first tier a
#: pair has any exact measurement in is the only one used. Kd and Ki are
#: equilibrium constants and share a tier; IC50 and EC50 depend on assay
#: conditions and are ranked below them, IC50 first because the table holds
#: far more of it.
AFFINITY_TIERS: tuple[tuple[str, ...], ...] = (("Kd", "Ki"), ("IC50",), ("EC50",))

#: Target-family sources that carry no affinity measurement at all. A pair
#: resting only on these can never have a value, which is a reason and not a
#: gap (criterion A10).
SOURCES_WITHOUT_AFFINITY: frozenset[str] = frozenset({"dgidb", "creeds", "dsigdb"})

#: The closed list of reasons an affinity is absent (record 051, criterion
#: A10). ``censored_only``: the only measurements were bounds (record 049).
#: ``source_without_affinity``: no source of the pair measures affinity.
#: ``mechanism_without_measurement``: a curated mechanism with no admitted
#: measurement of its own. ``no_measurement``: anything else.
MISSING_REASONS: tuple[str, ...] = (
    "source_without_affinity",
    "censored_only",
    "mechanism_without_measurement",
    "no_measurement",
)

#: The four columns the rule decides the content of.
VALUE_COLUMNS: tuple[str, ...] = (
    "pchembl_value", "affinity_value", "affinity_type", "affinity_unit",
)

#: The nine columns record 051 adds.
PROVENANCE_COLUMNS: tuple[str, ...] = (
    "affinity_source",
    "affinity_record_id",
    "affinity_assay_id",
    "affinity_assay_type",
    "affinity_relation",
    "affinity_n",
    "affinity_spread",
    "affinity_route",
    "affinity_missing_reason",
)

#: One row per measurement, whatever its source.
MEASUREMENT_COLUMNS: tuple[str, ...] = (
    "drug_chembl_id", "gene_symbol", "affinity_source", "affinity_record_id",
    "affinity_assay_id", "affinity_assay_type", "affinity_relation",
    "affinity_type", "affinity_value", "affinity_unit", "pchembl_value",
)

KEY: list[str] = ["drug_chembl_id", "gene_symbol"]

#: Source order for ties (rule step 5). ChEMBL first: it names an assay and
#: an activity, so its provenance is the more complete of the two.
_SOURCE_RANK: dict[str, int] = {"chembl": 0, "pdsp": 1}

#: Every measurement the ChEMBL pair query could have used, with the fields
#: that say where it came from. The ``WHERE`` clause is deliberately the one
#: :data:`repogen.data.drug_loader._CHEMBL_QUERY_AFFINITIES` uses, so this
#: table is exactly the set of rows the pair-level reduction drew on and
#: never a different population; a test compares the two clauses.
_QUERY_MEASUREMENTS = """\
SELECT
    md.chembl_id             AS molecule_chembl_id,
    cseq.accession           AS uniprot_id,
    act.activity_id,
    act.assay_id,
    a.assay_type,
    act.standard_relation,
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
"""


def load_affinity_measurements(
    sqlite_path: Path,
    gene_id_converter,
    target_type_filter: Optional[list[str]] = None,
    parent_map: Optional[dict[str, str]] = None,
    min_pchembl: Optional[float] = None,
) -> pd.DataFrame:
    """Every admitted ChEMBL measurement, keyed by drug and gene.

    Args:
        sqlite_path: ChEMBL SQLite database.
        gene_id_converter: :class:`GeneIDConverter`; accessions are mapped
            by the same helper the pair table uses, so a measurement's gene
            symbol is the pair table's gene symbol or the row is dropped.
        target_type_filter: ChEMBL target types, as the pair query uses.
            Defaults to single proteins, which is what makes every route
            ``single_protein``.
        parent_map: ``drug_chembl_id`` to parent, the same map
            :func:`repogen.data.drug_loader._canonicalize_to_parent_chembl_id`
            applies to the rows, so both sides agree by construction. Pass
            ``None`` when the loader is not unifying salts with parents.
        min_pchembl: Potency floor; measurements below it are not admitted
            (rule step 6).

    Returns:
        A frame of :data:`MEASUREMENT_COLUMNS`.
    """
    from repogen.data.drug_loader import _annotate_genes_from_uniprot

    if target_type_filter is None:
        target_type_filter = ["SINGLE PROTEIN"]
    placeholders = ", ".join(f"'{t}'" for t in target_type_filter)

    logger.info("Querying ChEMBL for every admitted affinity measurement")
    conn = sqlite3.connect(str(sqlite_path))
    try:
        raw = pd.read_sql_query(
            _QUERY_MEASUREMENTS.format(target_types=placeholders), conn
        )
    finally:
        conn.close()
    logger.info("Affinity measurements: %d rows", len(raw))
    if raw.empty:
        return pd.DataFrame(columns=list(MEASUREMENT_COLUMNS))

    if min_pchembl is not None:
        before = len(raw)
        raw = raw[raw["pchembl_value"] >= min_pchembl].copy()
        logger.info(
            "Measurement potency floor (>=%.1f): %d -> %d", min_pchembl,
            before, len(raw),
        )

    if gene_id_converter is not None:
        raw = _annotate_genes_from_uniprot(raw, gene_id_converter)
    else:  # pragma: no cover - the loader always has a converter
        raw["gene_symbol"] = pd.NA
        raw = raw.iloc[0:0]

    ids = raw["molecule_chembl_id"].astype(str)
    if parent_map:
        ids = ids.map(parent_map).fillna(ids)
    out = pd.DataFrame({
        "drug_chembl_id": ids.values,
        "gene_symbol": raw["gene_symbol"].astype(str).values,
        "affinity_source": "chembl",
        "affinity_record_id": raw["activity_id"].astype("Int64").astype(str).values,
        "affinity_assay_id": raw["assay_id"].astype("Int64").astype(str).values,
        "affinity_assay_type": raw["assay_type"].values,
        # Every admitted row has a pChEMBL value, which ChEMBL does not
        # assign to a censored activity, so the relation is exact whatever
        # the column happens to say.
        "affinity_relation": "=",
        "affinity_type": raw["affinity_type"].values,
        "affinity_value": pd.to_numeric(raw["affinity_value"], errors="coerce").values,
        "affinity_unit": raw["affinity_unit"].values,
        "pchembl_value": pd.to_numeric(raw["pchembl_value"], errors="coerce").values,
    })
    logger.info(
        "ChEMBL measurements keyed by drug and gene: %d rows, %d pairs",
        len(out), out.groupby(KEY, sort=False).ngroups if len(out) else 0,
    )
    return out


def measurements_frame(*frames: pd.DataFrame) -> pd.DataFrame:
    """One measurement table from each source's own, columns aligned."""
    kept = [f for f in frames if f is not None and not f.empty]
    if not kept:
        return pd.DataFrame(columns=list(MEASUREMENT_COLUMNS))
    out = pd.concat(
        [f.reindex(columns=list(MEASUREMENT_COLUMNS)) for f in kept],
        ignore_index=True, sort=False,
    )
    out["drug_chembl_id"] = out["drug_chembl_id"].astype(str)
    out["gene_symbol"] = out["gene_symbol"].astype(str)
    out["affinity_record_id"] = out["affinity_record_id"].astype(str)
    return out


def _tier_of(types: pd.Series) -> pd.Series:
    """Each measurement's tier index; anything unexpected sorts last."""
    lookup: dict[str, int] = {}
    for rank, tier in enumerate(AFFINITY_TIERS):
        for name in tier:
            lookup[name.lower()] = rank
    return (
        types.astype(str).str.strip().str.lower()
        .map(lookup).fillna(len(AFFINITY_TIERS)).astype(int)
    )


def _order_keys(df: pd.DataFrame) -> pd.DataFrame:
    """The tie-break columns of rule step 5, as sortable values."""
    out = df.copy()
    out["_source_rank"] = (
        out["affinity_source"].astype(str).map(_SOURCE_RANK)
        .fillna(len(_SOURCE_RANK)).astype(int)
    )
    # Identifiers are integers in both sources, so compare them as numbers:
    # as strings, activity 100 would sort before activity 99.
    num = pd.to_numeric(out["affinity_record_id"], errors="coerce")
    out["_record_num"] = num.fillna(np.inf)
    out["_record_str"] = out["affinity_record_id"].astype(str)
    return out


def select_per_pair(measurements: pd.DataFrame) -> pd.DataFrame:
    """Apply the rule, one row per pair that has any measurement.

    Returns the pair key, the four value columns and the provenance
    columns except ``affinity_missing_reason``, which depends on the pair's
    own fields and is decided in :func:`annotate_with_affinity`.
    """
    cols = KEY + list(VALUE_COLUMNS) + [
        c for c in PROVENANCE_COLUMNS if c != "affinity_missing_reason"
    ]
    if measurements.empty:
        return pd.DataFrame(columns=cols)

    m = _order_keys(measurements)
    m["_tier"] = _tier_of(m["affinity_type"])

    exact = m[
        (m["affinity_relation"].astype(str) == "=") & m["pchembl_value"].notna()
    ].copy()

    chosen = pd.DataFrame(columns=cols)
    if not exact.empty:
        best_tier = exact.groupby(KEY, sort=False)["_tier"].min().rename("_best_tier")
        exact = exact.join(best_tier, on=KEY)
        in_tier = exact[exact["_tier"] == exact["_best_tier"]].copy()

        # How many measurements the kept value is the median of, and how far
        # they disagree: both within the tier the value came from, so that the
        # columns describe the value rather than the pair's evidence across
        # types. A measurement of another type is a different quantity, since
        # the Cheng-Prusoff relation makes an IC50 depend on its assay and
        # pKi sits about 0.35 log units above pIC50 in ChEMBL, so a count and
        # a spread over mixed types would report that offset as disagreement.
        grouped = in_tier.groupby(KEY, sort=False)["pchembl_value"]
        stats = pd.DataFrame({
            "affinity_n": grouped.size(),
            "affinity_spread": (grouped.max() - grouped.min()).round(6),
        })

        in_tier = in_tier.sort_values(
            KEY + ["pchembl_value", "_source_rank", "_record_num", "_record_str"],
            kind="stable",
        )
        position = in_tier.groupby(KEY, sort=False).cumcount()
        size = in_tier.groupby(KEY, sort=False)["pchembl_value"].transform("size")
        # The lower median: for an even count the weaker of the two middle
        # measurements, so the kept value is always one of the measurements.
        median = in_tier[position.values == ((size.values - 1) // 2)]
        in_tier = in_tier.join(
            median.set_index(pd.MultiIndex.from_frame(median[KEY]))["pchembl_value"]
            .rename("_median"),
            on=KEY,
        )
        # Several measurements can sit on that value. Which of them the
        # provenance names is then the tie rule's business, not the median's:
        # the first by source and record identifier, which is why the value
        # at the median position is not simply taken as the record.
        at_median = in_tier[in_tier["pchembl_value"] == in_tier["_median"]]
        chosen = (
            at_median
            .sort_values(KEY + ["_source_rank", "_record_num", "_record_str"],
                         kind="stable")
            .groupby(KEY, sort=False).head(1)
            .copy()
        )
        chosen = chosen.join(stats, on=KEY)
        chosen["affinity_route"] = "single_protein"
        chosen = chosen[cols]

    # A pair whose only measurements are bounds keeps no value, but the bound
    # is why the pair is there, so it is named (record 049, record 051).
    censored = m[m["affinity_relation"].astype(str) == "<"].copy()
    if not censored.empty:
        censored = censored.sort_values(
            KEY + ["_source_rank", "_record_num", "_record_str"], kind="stable"
        )
        censored = censored.groupby(KEY, sort=False).head(1)
        if not chosen.empty:
            have = pd.MultiIndex.from_frame(chosen[KEY])
            censored = censored[~pd.MultiIndex.from_frame(censored[KEY]).isin(have)]
    if not censored.empty:
        censored["pchembl_value"] = np.nan
        censored["affinity_value"] = np.nan
        censored["affinity_n"] = 0
        censored["affinity_spread"] = np.nan
        censored["affinity_route"] = "single_protein"
        censored = censored[cols]
        chosen = pd.concat([chosen, censored], ignore_index=True, sort=False)

    if chosen.empty:
        return pd.DataFrame(columns=cols)
    chosen["affinity_n"] = (
        pd.to_numeric(chosen["affinity_n"], errors="coerce").fillna(0).astype("Int64")
    )
    return chosen.reset_index(drop=True)


def _pair_keys(df: pd.DataFrame) -> pd.MultiIndex:
    return pd.MultiIndex.from_arrays(
        [df["drug_chembl_id"].astype(str), df["gene_symbol"].astype(str)],
        names=KEY,
    )


def _allowed_measurements(
    table: pd.DataFrame, measurements: pd.DataFrame
) -> pd.DataFrame:
    """Measurements of pairs in *table*, from sources the pair rests on.

    Rule step 1. Without this a pair known only to DGIdb could be given a
    ChEMBL value, which would add affinity to pairs rather than choose
    between the measurements of a pair, and that is record 053's question,
    not this one.
    """
    if measurements.empty or table.empty:
        return measurements.iloc[0:0]
    tokens = (
        table["source"].fillna("").astype(str).str.lower().str.split(",")
    )
    rows = []
    for source in sorted(_SOURCE_RANK):
        has = tokens.map(lambda ts, s=source: s in {t.strip() for t in ts})
        if not has.any():
            continue
        allowed = table.loc[has, KEY].copy()
        allowed["affinity_source"] = source
        rows.append(allowed)
    if not rows:
        return measurements.iloc[0:0]
    allowed = pd.concat(rows, ignore_index=True, sort=False)
    allowed["drug_chembl_id"] = allowed["drug_chembl_id"].astype(str)
    allowed["gene_symbol"] = allowed["gene_symbol"].astype(str)
    allowed = allowed.drop_duplicates()
    return measurements.merge(
        allowed, on=KEY + ["affinity_source"], how="inner", sort=False
    )


def _missing_reason(table: pd.DataFrame, has_value: pd.Series,
                    is_censored: pd.Series) -> pd.Series:
    """Why a pair has no value, from the closed list."""
    tokens = table["source"].fillna("").astype(str).str.lower().str.split(",")
    only_without = tokens.map(
        lambda ts: bool(ts) and all(
            (t.strip() in SOURCES_WITHOUT_AFFINITY) for t in ts if t.strip()
        )
    )
    if "mechanism_of_action" in table.columns:
        has_mechanism = table["mechanism_of_action"].notna()
    else:  # pragma: no cover - the column is in the schema
        has_mechanism = pd.Series(False, index=table.index)

    reason = pd.Series(pd.NA, index=table.index, dtype=object)
    blank = ~has_value
    reason[blank & is_censored] = "censored_only"
    rest = blank & reason.isna()
    reason[rest & only_without] = "source_without_affinity"
    rest = blank & reason.isna()
    reason[rest & has_mechanism] = "mechanism_without_measurement"
    reason[blank & reason.isna()] = "no_measurement"
    return reason


def annotate_with_affinity(
    table: pd.DataFrame, measurements: pd.DataFrame
) -> pd.DataFrame:
    """Write each pair's kept affinity and its provenance onto *table*.

    The four value columns are rewritten from the rule and the nine
    provenance columns are added. No other column is touched, and no row is
    added or removed.
    """
    out = table.copy()
    if out.empty:
        for col in PROVENANCE_COLUMNS:
            out[col] = pd.Series(dtype="Int64" if col == "affinity_n" else object)
        return out

    before_values = out["pchembl_value"].notna() if "pchembl_value" in out else pd.Series(False, index=out.index)
    before_values = before_values.copy()

    usable = _allowed_measurements(out, measurements)
    chosen = select_per_pair(usable)

    keys = _pair_keys(out)
    if chosen.empty:
        picked = pd.DataFrame(index=keys)
        for col in list(VALUE_COLUMNS) + [
            c for c in PROVENANCE_COLUMNS if c != "affinity_missing_reason"
        ]:
            picked[col] = pd.NA
    else:
        picked = chosen.set_index(_pair_keys(chosen)).reindex(keys)

    for col in VALUE_COLUMNS:
        vals = picked[col]
        if col in ("pchembl_value", "affinity_value"):
            out[col] = pd.to_numeric(vals, errors="coerce").values
        else:
            out[col] = vals.astype(object).where(vals.notna(), None).values

    for col in PROVENANCE_COLUMNS:
        if col == "affinity_missing_reason":
            continue
        vals = picked[col]
        if col == "affinity_n":
            # Zero, not blank, for a pair with no exact measurement: the
            # count is a statement about the evidence and there is none.
            out[col] = (
                pd.to_numeric(vals, errors="coerce").fillna(0).astype("Int64").values
            )
        elif col == "affinity_spread":
            out[col] = pd.to_numeric(vals, errors="coerce").values
        else:
            out[col] = vals.astype(object).where(vals.notna(), None).values

    has_value = out["pchembl_value"].notna()
    is_censored = (
        out["affinity_relation"].astype(object).map(lambda v: v == "<").fillna(False)
        if "affinity_relation" in out.columns
        else pd.Series(False, index=out.index)
    )
    out["affinity_missing_reason"] = _missing_reason(out, has_value, is_censored).values
    # A pair with no value and no censored bound carries no relation either;
    # the relation describes a measurement, and there is none.
    out.loc[~has_value & ~is_censored, "affinity_relation"] = None

    gained = int((has_value & ~before_values).sum())
    lost = int((~has_value & before_values).sum())
    logger.info(
        "Affinity reduction (records 050, 051): %d pairs, %d with a value "
        "(%d gained, %d lost), %d censored only, reasons %s",
        len(out), int(has_value.sum()), gained, lost,
        int((is_censored & ~has_value).sum()),
        out.loc[~has_value, "affinity_missing_reason"].value_counts().to_dict(),
    )
    if lost:
        # Every value in the baseline table came from one of these
        # measurements, so a value that cannot be traced to one is a defect
        # in this step, not a property of the data (criterion A9).
        logger.warning(
            "%d pairs lost an affinity value for want of a traceable "
            "measurement; expected 0", lost,
        )
    return out
