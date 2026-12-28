"""Blood-brain barrier evidence for each drug, kept by quantity and source.

Brain delivery is not one number. An unbound brain-to-plasma ratio, a total
ratio, a curated penetration label and a calculated desirability score differ
by orders of magnitude in spread and are not interchangeable, so each is stored
in its own column with its own provenance and never merged into a single
"barrier value" (records 055 to 058, criterion A3).

Two derived columns carry the hierarchy instead. ``barrier_call`` is filled
from the first kind that has a value for the drug, in the order unbound ratio,
total ratio, curated label, and ``barrier_call_source`` names the kind it was
taken from. The computed score is written and exported but is deliberately
excluded from that order, so an analysis can use it only by reaching for it.

The pair is three states, not two, and the third is the interesting one:

* a call of ``penetrant`` or ``restricted`` with a source, which is a decision;
* ``unknown`` with a source, which means that kind was consulted and could not
  decide - an unbound ratio inside the 0.1 to 0.3 band, where the literature
  gives no cut. It is not the same as having nothing, and the hierarchy stops
  there rather than falling through to a weaker kind, because the kind that
  said "I cannot tell" is the kind that has never been wrong here. On the
  shipped SCZ configuration this is 103 drugs, of which 59 carry a total ratio
  or a logBB and 8 a curated label that a fall-through would have used;
* ``unknown`` with an empty source, which means nothing admitted was found.

What this data is worth is recorded honestly rather than implied. Every
evidence kind here failed the audit's matched-pair control, and the failures
were not spread evenly. The unbound ratio got every drug it classified right;
the measured-ratio kind's one wrong call came from a total ratio, the curated
label made three of the ten it classified, and the score four of thirteen with
no pair correct on both sides (records 055 to 057). So the unbound ratio is
the only kind here that has never been wrong on a control drug, and it is also
the one that exists for the fewest drugs. ``barrier_call_source`` is what keeps
that distinction visible to whoever uses the table.

Nothing in RepoGen weights by any of these columns.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)

#: Unbound brain-to-plasma ratio, the quantity that corresponds to target
#: engagement. ChEMBL records it under these standard types.
UNBOUND_TYPES = ("K(p,uu,brain)", "Kp,uu", "Kpuu")

#: Total brain-to-plasma ratio, recorded as a plain ratio.
TOTAL_RATIO_TYPES = ("BPR", "BBR", "Kp", "Brain/Plasma", "B/P", "Kbb")

#: The same quantity already on a log scale.
LOGBB_TYPES = ("logBB", "Log BB", "log BB")

#: P-glycoprotein substrate readouts. An IC50 or an inhibition percentage on
#: the transporter says the drug inhibits it, which is a different claim, so
#: those types are not admitted (record 058).
EFFLUX_TYPES = ("Ratio_Papp", "Ratio_ATPase activity")

#: Units a ratio may carry. Unitless is the common case; a percentage is
#: divided by 100. Everything else under an admitted type is some other
#: quantity, such as a permeability in cm/s, a rate, a distribution volume in
#: ml/g or a concentration in nM, and is excluded (record 055, amended
#: 2026-12-16).
RATIO_UNITS_UNITLESS = (None, "", "ratio")
RATIO_UNITS_PERCENT = ("%",)

#: Only an exact measurement is admitted. A bound is not a measurement, which
#: is the defect record 049 removed from the affinity fields; a missing
#: relation is read as exact, as the loader does elsewhere (record 055, amended
#: 2026-12-16).
ADMITTED_RELATIONS = (None, "", "=")

#: Above this unbound ratio a drug is taken to be brain penetrant. The band is
#: the industry consensus reported by Loryan 2022, which the same paper calls
#: an initial calibration rather than a decision rule.
UNBOUND_PENETRANT = 0.3

#: Below this unbound ratio a drug is taken to be restricted. A three-fold
#: margin below the penetrant band; this audit's convention, because the
#: literature gives no agreed lower cut. Between the two the call is unknown.
UNBOUND_RESTRICTED = 0.1

#: The most widely used cut for a total ratio, equivalently logBB of -1
#: (Meng 2021). Unlike the unbound rule this splits at a single point, with no
#: unknown band, which is what produced the one wrong call in its control.
TOTAL_RATIO_PENETRANT = 0.1
LOGBB_PENETRANT = -1.0

#: A score at or above this is penetrant, at or below the lower bound
#: restricted. The upper figure is the published threshold at which 74 per cent
#: of marketed central drugs sat against 60 per cent of candidates
#: (Wager 2010); the lower is this audit's convention.
SCORE_PENETRANT = 4.0
SCORE_RESTRICTED = 2.0

#: Fewer terms than this and the score is not reported as a call.
SCORE_MIN_TERMS = 5

PENETRANT = "penetrant"
RESTRICTED = "restricted"
UNKNOWN = "unknown"


def admits_relation(relation: Optional[str]) -> bool:
    """Whether a measurement's relation makes it an exact value."""
    if relation is None:
        return True
    return str(relation).strip() in ADMITTED_RELATIONS


def ratio_in_units(value: Optional[float], units: Optional[str]) -> Optional[float]:
    """A ratio from a value and its units, or ``None`` if it is not a ratio.

    A percentage is divided by 100. Any other unit under an admitted type is a
    different quantity and is refused rather than silently rescaled.
    """
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    text = "" if units is None else str(units).strip()
    if text.lower() in {u for u in RATIO_UNITS_UNITLESS if u is not None} or text == "":
        return number
    if text in RATIO_UNITS_PERCENT:
        return number / 100.0
    return None


def logbb_from_ratio(ratio: Optional[float]) -> Optional[float]:
    """The log of a total ratio, or ``None`` where it has none.

    A ratio of zero or below has no logarithm. The measured ratio is kept in
    its own column either way, and no floor is substituted, because a
    substituted floor would be a value nobody measured (record 055, amended
    2026-12-16).
    """
    if ratio is None or ratio <= 0:
        return None
    return math.log10(ratio)


# --- The computed desirability score ---------------------------------------
#
# Six equally weighted terms summed to a score of 0 to 6, from Table 1 of
# Wager 2010, confirmed against the article's own text in PMC3368654 on
# 2026-12-16. Five terms decrease monotonically from a desirable plateau to an
# undesirable one; the polar surface area term is a hump, desirable in a middle
# band and undesirable on both sides. The article states that the
# transformation between inflection points is linear in both shapes, which is
# why these are straight ramps rather than curves.
#
# The inputs here are ChemAxon calculations as ChEMBL records them, where the
# published score used other software, so this is a different score however
# similar and does not carry the published name.


def _ramp_down(value: float, desirable_at_or_below: float, zero_above: float) -> float:
    """A monotonic decreasing term: 1 up to a point, 0 past another, linear between."""
    if value <= desirable_at_or_below:
        return 1.0
    if value > zero_above:
        return 0.0
    span = zero_above - desirable_at_or_below
    if span <= 0:
        return 0.0
    return (zero_above - value) / span


def _hump(
    value: float,
    zero_at_or_below: float,
    desirable_above: float,
    desirable_at_or_below: float,
    zero_above: float,
) -> float:
    """The polar surface area term: 1 in a middle band, 0 outside, linear between."""
    if value <= zero_at_or_below or value > zero_above:
        return 0.0
    if desirable_above < value <= desirable_at_or_below:
        return 1.0
    if value <= desirable_above:
        span = desirable_above - zero_at_or_below
        return (value - zero_at_or_below) / span if span > 0 else 0.0
    span = zero_above - desirable_at_or_below
    return (zero_above - value) / span if span > 0 else 0.0


def score_terms(
    clogp: Optional[float] = None,
    clogd: Optional[float] = None,
    mw: Optional[float] = None,
    tpsa: Optional[float] = None,
    hbd: Optional[float] = None,
    basic_pka: Optional[float] = None,
) -> dict[str, float]:
    """Each desirability term that can be computed, by name.

    A term whose input is missing is absent from the result rather than scored
    as zero, because a missing property is not an undesirable one; the caller
    reports how many terms the score rests on.
    """
    terms: dict[str, float] = {}
    if clogp is not None and math.isfinite(float(clogp)):
        terms["clogp"] = _ramp_down(float(clogp), 3.0, 5.0)
    if clogd is not None and math.isfinite(float(clogd)):
        terms["clogd"] = _ramp_down(float(clogd), 2.0, 4.0)
    if mw is not None and math.isfinite(float(mw)):
        terms["mw"] = _ramp_down(float(mw), 360.0, 500.0)
    if tpsa is not None and math.isfinite(float(tpsa)):
        terms["tpsa"] = _hump(float(tpsa), 20.0, 40.0, 90.0, 120.0)
    if hbd is not None and math.isfinite(float(hbd)):
        terms["hbd"] = _ramp_down(float(hbd), 0.5, 3.5)
    if basic_pka is not None and math.isfinite(float(basic_pka)):
        terms["basic_pka"] = _ramp_down(float(basic_pka), 8.0, 10.0)
    return terms


def barrier_score(**properties: Optional[float]) -> tuple[Optional[float], int]:
    """The summed desirability score and how many terms it rests on."""
    terms = score_terms(**properties)
    if not terms:
        return None, 0
    return sum(terms.values()), len(terms)


# --- Classification, one rule per evidence kind -----------------------------
#
# Each rule was fixed before any control drug was looked up (criterion A1), and
# each kind's verdict was scored on 2026-12-02. None of them is tuned here: a
# threshold changed after seeing a control drug's call is the failure the
# criteria exist to prevent.


def call_from_unbound(ratio: Optional[float]) -> str:
    """Penetrant at or above 0.3, restricted below 0.1, unknown between."""
    if ratio is None:
        return UNKNOWN
    if ratio >= UNBOUND_PENETRANT:
        return PENETRANT
    if ratio < UNBOUND_RESTRICTED:
        return RESTRICTED
    return UNKNOWN


def call_from_total_ratio(ratio: Optional[float]) -> str:
    """Penetrant above 0.1, restricted at or below it.

    This rule has no unknown band, which is why a mouse ratio of 0.138 put
    fexofenadine on the penetrant side and failed this kind's control. The
    weakness is recorded rather than corrected: the drug's unbound ratio would
    have classified it correctly and ChEMBL holds none.
    """
    if ratio is None:
        return UNKNOWN
    return PENETRANT if ratio > TOTAL_RATIO_PENETRANT else RESTRICTED


def call_from_logbb(logbb: Optional[float]) -> str:
    """The same rule on the log scale: penetrant above -1."""
    if logbb is None:
        return UNKNOWN
    return PENETRANT if logbb > LOGBB_PENETRANT else RESTRICTED


def call_from_label(label: Optional[str], group: Optional[str]) -> str:
    """A curated label, read only from the groups whose threshold is stated.

    Groups C and D are not evidence of equal standing: C's sources do not state
    the threshold they used and D's disagree, so neither produces a call
    (record 056).
    """
    if label is None or group not in ("A", "B"):
        return UNKNOWN
    text = str(label).strip()
    if text == "BBB+":
        return PENETRANT
    if text == "BBB-":
        return RESTRICTED
    return UNKNOWN


def call_from_score(score: Optional[float], n_terms: int) -> str:
    """The computed score's own rule.

    Used for reporting this kind's control outcome, never to fill
    ``barrier_call``: Ivan's decision of 2026-12-02 stops the hierarchy before
    the score, so a calculation cannot reach a call through the fallback.
    """
    if score is None or n_terms < SCORE_MIN_TERMS:
        return UNKNOWN
    if score >= SCORE_PENETRANT:
        return PENETRANT
    if score <= SCORE_RESTRICTED:
        return RESTRICTED
    return UNKNOWN


@dataclass(frozen=True)
class BarrierCall:
    """A drug's call and the evidence kind that produced it."""

    call: str = UNKNOWN
    source: str = ""


def resolve_call(
    unbound_ratio: Optional[float] = None,
    total_ratio: Optional[float] = None,
    logbb: Optional[float] = None,
    label: Optional[str] = None,
    label_group: Optional[str] = None,
    logbb_source: Optional[str] = None,
) -> BarrierCall:
    """The first kind that has a value for this drug, in the fixed order.

    Unbound ratio, then total ratio, then curated label. The computed score is
    not in the order. Where a drug has both an unbound and a total ratio the
    unbound one decides, because it is the quantity that corresponds to target
    engagement.

    The order is both the literature's and the one this audit's own controls
    support: the unbound ratio made no wrong call and every wrong call anywhere
    came from a total ratio, a label or a score. Coverage runs the opposite
    way, so most calls come from the least reliable admitted kind, and that is
    the finding rather than a problem to be tuned away.

    The order stops at the first kind that has a value, not at the first kind
    that produces a call. The difference shows on a drug whose unbound ratio
    falls in the indeterminate band between 0.1 and 0.3: that drug's call is
    unknown, and a curated label does not override it. Letting it fall through
    would mean the least reliable kind deciding for precisely the drugs where
    the most reliable kind was measured, and would make
    ``barrier_call_source`` say ``curated_label`` for a drug that has a
    measured unbound ratio.

    ``logbb_source`` is what keeps the source column honest, and it is not
    cosmetic. Record 055 defines the column as the tier, and emphasises the
    word "is" where it does so: the name is the tier, and a user who trusts
    only measured unbound data filters to
    ``barrier_call_source == 'unbound_ratio'``. A logBB can come from two
    places, ChEMBL's own measurement or the curated file's literature value
    against a threshold, and the same record separates them on exactly that
    ground. So a logBB from the curated file is reported as ``curated_label``,
    the tier whose control performance was measured on those very entries in
    record 056, and only a logBB from ChEMBL counts as a measured ratio. The
    call itself does not change either way, because the curated labels of
    groups A and B are themselves derived from logBB against the same
    threshold; what changes is whether a reader filtering for measured data
    gets handed a curated one. Written as ``total_ratio`` for both, as the
    first implementation did, that is 329 drugs of 3,194 calls on the shipped
    configuration.
    """
    if unbound_ratio is not None:
        return BarrierCall(call_from_unbound(unbound_ratio), "unbound_ratio")

    if total_ratio is not None:
        return BarrierCall(call_from_total_ratio(total_ratio), "total_ratio")
    if logbb is not None:
        tier = "curated_label" if logbb_source == "b3db" else "total_ratio"
        return BarrierCall(call_from_logbb(logbb), tier)

    from_label = call_from_label(label, label_group)
    if from_label != UNKNOWN:
        return BarrierCall(from_label, "curated_label")

    return BarrierCall(UNKNOWN, "")


@dataclass(frozen=True)
class QuantityEvidence:
    """One quantity's median value for a drug, with where it came from."""

    value: Optional[float] = None
    n_measurements: int = 0
    standard_type: Optional[str] = None
    species: Optional[str] = None
    n_species: int = 0
    activity_id: Optional[int] = None


def reduce_measurements(
    measurements: list[tuple[float, Optional[str], Optional[str], Optional[int]]],
) -> QuantityEvidence:
    """The median of a drug's admitted measurements of one quantity.

    Each measurement is a value, its standard type, its assay organism and its
    activity id. For an even count there is no single median row, which happens
    on about a seventh of the groups in ChEMBL 35, so the value is the mean of
    the two central measurements and the provenance names the lower-valued of
    the two, ties broken on activity id ascending. Sorting on value and then id
    makes the result independent of the order the rows arrived in, which
    criterion A6 requires (record 055, amended 2026-12-16).

    The species named is the one belonging to the row the provenance points at,
    and ``n_species`` says how many distinct organisms the median pooled, so a
    pooled median is visible rather than labelled with one species. No call is
    adjusted for species.
    """
    if not measurements:
        return QuantityEvidence()

    ordered = sorted(
        measurements,
        key=lambda m: (m[0], m[3] if m[3] is not None else -1),
    )
    n = len(ordered)
    middle = n // 2
    if n % 2 == 1:
        chosen = ordered[middle]
        value = chosen[0]
    else:
        lower, upper = ordered[middle - 1], ordered[middle]
        chosen = lower
        value = (lower[0] + upper[0]) / 2.0

    species = {m[2] for m in ordered if m[2]}
    return QuantityEvidence(
        value=value,
        n_measurements=n,
        standard_type=chosen[1],
        species=chosen[2],
        n_species=len(species),
        activity_id=chosen[3],
    )


@dataclass(frozen=True)
class DrugBarrier:
    """Every barrier and efflux value known for one drug."""

    unbound: QuantityEvidence = field(default_factory=QuantityEvidence)
    total_ratio: QuantityEvidence = field(default_factory=QuantityEvidence)
    logbb_chembl: Optional[float] = None
    logbb_b3db: Optional[float] = None
    label: Optional[str] = None
    label_group: Optional[str] = None
    score: Optional[float] = None
    score_terms: int = 0
    efflux: QuantityEvidence = field(default_factory=QuantityEvidence)

    @property
    def logbb(self) -> Optional[float]:
        """ChEMBL's value where there is one, else B3DB's.

        The two are the same quantity from two sources, so they share a column
        with the source recorded per value. ChEMBL takes precedence because its
        value carries an assay, an organism and an activity id where B3DB's
        carries a literature reference and a threshold (record 055, amended
        2026-12-16).
        """
        return self.logbb_chembl if self.logbb_chembl is not None else self.logbb_b3db

    @property
    def logbb_source(self) -> str:
        if self.logbb_chembl is not None:
            return "chembl"
        if self.logbb_b3db is not None:
            return "b3db"
        return ""

    def resolved(self) -> BarrierCall:
        return resolve_call(
            unbound_ratio=self.unbound.value,
            total_ratio=self.total_ratio.value,
            logbb=self.logbb,
            label=self.label,
            label_group=self.label_group,
            logbb_source=self.logbb_source,
        )


# --- Reading the evidence ---------------------------------------------------

#: Admitted barrier activities, driven from the assays that match rather than
#: from the drug list: there are a few thousand such rows in ChEMBL 35 against
#: six figures of drugs, so selecting the activities and mapping them back to
#: drugs is far cheaper than asking about every drug.
#:
#: The description filter is what keeps ordinary pharmacology out. ChEMBL's
#: bare ``Ratio``, ``Ratio AUC`` and ``Distribution ratio`` are excluded
#: entirely by the type lists above, because the same names carry efflux
#: ratios: one control drug has a mouse ``Ratio`` of 50, which can only be an
#: efflux ratio, and reading it as a brain-to-plasma ratio would mix quantities
#: (criterion A3).
QUERY_BARRIER_ACTIVITIES = """\
SELECT act.standard_type,
       act.standard_relation,
       act.standard_value,
       act.standard_units,
       act.activity_id,
       ass.assay_organism,
       COALESCE(mh.parent_molregno, act.molregno) AS parent_molregno
FROM activities act
JOIN assays ass ON ass.assay_id = act.assay_id
LEFT JOIN molecule_hierarchy mh ON mh.molregno = act.molregno
WHERE act.standard_type IN ({types})
  AND act.standard_value IS NOT NULL
  AND (LOWER(ass.description) LIKE '%brain%'
       OR LOWER(ass.description) LIKE '%logbb%'
       OR LOWER(ass.description) LIKE '%kp,uu%')
"""

#: Substrate readouts on P-glycoprotein. The target is named rather than
#: hard-coded as a numeric id so a different ChEMBL release still resolves it.
QUERY_EFFLUX_ACTIVITIES = """\
SELECT act.standard_type,
       act.standard_relation,
       act.standard_value,
       act.standard_units,
       act.activity_id,
       ass.assay_organism,
       COALESCE(mh.parent_molregno, act.molregno) AS parent_molregno
FROM activities act
JOIN assays ass ON ass.assay_id = act.assay_id
JOIN target_dictionary td ON td.tid = ass.tid
LEFT JOIN molecule_hierarchy mh ON mh.molregno = act.molregno
WHERE td.chembl_id = 'CHEMBL4302'
  AND act.standard_type IN ({types})
  AND act.standard_value IS NOT NULL
"""

#: The six inputs of the computed score, as ChEMBL records them.
QUERY_COMPOUND_PROPERTIES = """\
SELECT molregno, cx_logp, cx_logd, mw_freebase, psa, hbd, cx_most_bpka
FROM compound_properties
WHERE molregno IN ({placeholders})
"""

#: Tables each read needs. A trimmed export is missing some of them, and each
#: field is independent, so a missing table costs its own column and no other.
TABLES_BARRIER = ("activities", "assays", "molecule_hierarchy")
TABLES_EFFLUX = ("activities", "assays", "target_dictionary", "molecule_hierarchy")
TABLES_PROPERTIES = ("compound_properties",)


def _existing_tables(conn) -> set[str]:
    return {
        str(row[0])
        for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
    }


def _in_chunks(conn, query: str, values: list[int], size: int = 900):
    """Run a query whose placeholders hold *values*, a chunk at a time.

    SQLite caps the variables in one statement, and the molregno list runs to
    six figures, so the read is split. Results are concatenated in the order
    the chunks were read; nothing downstream depends on that order.
    """
    out = []
    for start in range(0, len(values), size):
        chunk = values[start:start + size]
        placeholders = ",".join("?" * len(chunk))
        out.extend(conn.execute(query.format(placeholders=placeholders), chunk))
    return out


def _quantity_of_type(standard_type: Optional[str]) -> Optional[str]:
    """Which quantity a ChEMBL standard type belongs to, if any."""
    if standard_type is None:
        return None
    text = str(standard_type).strip()
    if text in UNBOUND_TYPES:
        return "unbound"
    if text in TOTAL_RATIO_TYPES:
        return "total_ratio"
    if text in LOGBB_TYPES:
        return "logbb"
    return None


def _admitted_rows(rows, as_logbb: bool):
    """Keep the rows that are an exact measurement of a ratio.

    Three filters, each from a decision rather than from taste: a bound is not
    a measurement, a unit other than unitless or percent means the row is some
    other quantity under an admitted type, and a value that cannot be read as a
    number is no value at all. Rejected rows are counted by reason so the
    caller can say why a drug has no value (criterion A10).
    """
    kept: list[tuple] = []
    rejected = {"relation": 0, "units": 0, "value": 0}
    for standard_type, relation, value, units, activity_id, organism, parent in rows:
        if not admits_relation(relation):
            rejected["relation"] += 1
            continue
        if as_logbb:
            try:
                number = float(value)
            except (TypeError, ValueError):
                rejected["value"] += 1
                continue
            if not math.isfinite(number):
                rejected["value"] += 1
                continue
        else:
            number = ratio_in_units(value, units)
            if number is None:
                rejected["units"] += 1
                continue
        kept.append((number, standard_type, organism, activity_id, parent))
    return kept, rejected


@dataclass(frozen=True)
class B3dbEntry:
    """One B3DB molecule's curated label and its numeric value, if any."""

    label: Optional[str] = None
    group: Optional[str] = None
    logbb: Optional[float] = None


def read_b3db(path) -> dict[str, B3dbEntry]:
    """B3DB's curated labels, keyed by PubChem CID as a string.

    Only groups A and B carry a label this reads as evidence: group C's sources
    do not state the threshold they used and group D's disagree, so C is kept
    with its group recorded and D is not read at all. A CID that appears twice
    with different labels is dropped rather than resolved, because there is no
    basis for preferring one (record 056).

    Matching is by PubChem CID alone. B3DB also ships a full InChI, and so does
    ChEMBL, so the two could be matched on structure without any toolkit; that
    route was measured and reaches two molecules the identifier route does not,
    so it is not used.
    """
    import csv

    entries: dict[str, B3dbEntry] = {}
    conflicting: set[str] = set()
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            group = (row.get("group") or "").strip()
            if group == "D":
                continue
            cid = (row.get("CID") or "").strip()
            if not cid:
                continue
            # A CID may be written as a float by whatever wrote the file.
            if cid.endswith(".0"):
                cid = cid[:-2]
            label = (row.get("BBB+/BBB-") or "").strip() or None
            raw = (row.get("logBB") or "").strip()
            try:
                logbb = float(raw) if raw else None
            except ValueError:
                logbb = None
            entry = B3dbEntry(label=label, group=group or None, logbb=logbb)
            if cid in entries and entries[cid] != entry:
                if entries[cid].label != entry.label:
                    conflicting.add(cid)
                continue
            entries[cid] = entry
    for cid in conflicting:
        entries.pop(cid, None)
    return entries


def read_chembl_barrier(
    conn,
    parent_molregno_of_cid: dict[str, int],
) -> dict[str, DrugBarrier]:
    """Every barrier and efflux value ChEMBL holds, keyed by drug.

    ``parent_molregno_of_cid`` maps each drug identifier to the molregno whose
    record describes it, which is the parent's where there is a hierarchy edge.
    Several identifiers can share a parent, a salt and its parent among them,
    and each of them gets the parent's evidence.

    The activity reads are driven from the assays that match rather than from
    the drug list, because ChEMBL 35 holds a few thousand such rows against six
    figures of drugs. The score's inputs are the one bulk read, and it is
    chunked.

    A drug with no admitted measurement of any quantity is left out of the
    result rather than given an empty record, so a caller can tell "nothing
    recorded" from "a record that says nothing".
    """
    if not parent_molregno_of_cid:
        return {}

    have = _existing_tables(conn)
    cids_of_parent: dict[int, list[str]] = {}
    for cid, parent in parent_molregno_of_cid.items():
        if parent is not None:
            cids_of_parent.setdefault(int(parent), []).append(cid)

    per_parent: dict[int, dict[str, object]] = {}

    def _collect(query_template: str, types: tuple[str, ...], tables, what: str,
                 bucket: str) -> None:
        missing = [t for t in tables if t not in have]
        if missing:
            logger.info(
                "ChEMBL export has no %s table, so %s is not read",
                " or ".join(missing), what,
            )
            return
        placeholders = ",".join("?" * len(types))
        rows = list(conn.execute(query_template.format(types=placeholders), types))
        if bucket == "logbb":
            kept, rejected = _admitted_rows(rows, as_logbb=True)
        else:
            kept, rejected = _admitted_rows(rows, as_logbb=False)
        logger.info(
            "ChEMBL %s: %d rows read, %d admitted "
            "(%d rejected as a bound, %d for units, %d unreadable)",
            what, len(rows), len(kept),
            rejected["relation"], rejected["units"], rejected["value"],
        )
        for number, standard_type, organism, activity_id, parent in kept:
            if parent is None:
                continue
            slot = per_parent.setdefault(int(parent), {})
            slot.setdefault(bucket, []).append(
                (number, standard_type, organism, activity_id)
            )

    # The three barrier quantities come from one query over all admitted types,
    # then split by which quantity each type belongs to.
    barrier_types = UNBOUND_TYPES + TOTAL_RATIO_TYPES + LOGBB_TYPES
    missing_barrier = [t for t in TABLES_BARRIER if t not in have]
    if missing_barrier:
        logger.info(
            "ChEMBL export has no %s table, so no barrier measurement is read",
            " or ".join(missing_barrier),
        )
        rows = []
    else:
        placeholders = ",".join("?" * len(barrier_types))
        rows = list(
            conn.execute(
                QUERY_BARRIER_ACTIVITIES.format(types=placeholders), barrier_types
            )
        )
    by_quantity: dict[str, list[tuple]] = {"unbound": [], "total_ratio": [], "logbb": []}
    for row in rows:
        quantity = _quantity_of_type(row[0])
        if quantity is not None:
            by_quantity[quantity].append(row)

    totals = {"relation": 0, "units": 0, "value": 0}
    for quantity, quantity_rows in by_quantity.items():
        kept, rejected = _admitted_rows(quantity_rows, as_logbb=(quantity == "logbb"))
        for key in totals:
            totals[key] += rejected[key]
        for number, standard_type, organism, activity_id, parent in kept:
            if parent is None:
                continue
            slot = per_parent.setdefault(int(parent), {})
            slot.setdefault(quantity, []).append(
                (number, standard_type, organism, activity_id)
            )
    if rows:
        logger.info(
            "ChEMBL barrier measurements: %d rows read, %d rejected as a bound, "
            "%d for units that are not a ratio, %d unreadable",
            len(rows), totals["relation"], totals["units"], totals["value"],
        )

    _collect(
        QUERY_EFFLUX_ACTIVITIES, EFFLUX_TYPES, TABLES_EFFLUX,
        "P-glycoprotein substrate readouts", "efflux",
    )

    # The score's inputs, the one read keyed on the drug list.
    properties: dict[int, tuple] = {}
    if all(t in have for t in TABLES_PROPERTIES):
        molregnos = sorted(cids_of_parent)
        for row in _in_chunks(conn, QUERY_COMPOUND_PROPERTIES, molregnos):
            properties[int(row[0])] = tuple(row[1:])
    else:
        logger.info(
            "ChEMBL export has no compound_properties table, so the computed "
            "score is not written"
        )

    out: dict[str, DrugBarrier] = {}
    for parent, cids in cids_of_parent.items():
        slot = per_parent.get(parent, {})
        props = properties.get(parent)
        score, n_terms = (None, 0)
        if props is not None:
            clogp, clogd, mw, psa, hbd, bpka = props
            score, n_terms = barrier_score(
                clogp=clogp, clogd=clogd, mw=mw, tpsa=psa, hbd=hbd, basic_pka=bpka
            )
        unbound = reduce_measurements(list(slot.get("unbound", [])))
        total = reduce_measurements(list(slot.get("total_ratio", [])))
        logbb_rows = reduce_measurements(list(slot.get("logbb", [])))
        efflux = reduce_measurements(list(slot.get("efflux", [])))

        # A total ratio and a logBB are the same quantity. Where ChEMBL holds a
        # logBB directly it is used as recorded; otherwise the total ratio is
        # converted, and a ratio at or below zero has no logarithm and leaves
        # the column empty rather than inventing a floor.
        logbb_chembl = logbb_rows.value
        if logbb_chembl is None:
            logbb_chembl = logbb_from_ratio(total.value)

        if (
            unbound.value is None and total.value is None
            and logbb_chembl is None and efflux.value is None and score is None
        ):
            continue
        record = DrugBarrier(
            unbound=unbound,
            total_ratio=total,
            logbb_chembl=logbb_chembl,
            efflux=efflux,
            score=score,
            score_terms=n_terms,
        )
        for cid in cids:
            out[cid] = record
    return out


def load_chembl_barrier(sqlite_path, parent_molregno_of_cid: dict[str, int]):
    """:func:`read_chembl_barrier` against a database on disk.

    Opens its own connection, as
    :func:`repogen.data.drug_affinity.load_affinity_measurements` does, rather
    than borrowing the one the name index is built on: a failure here must not
    be able to cost the loader its parent map, which would move results.
    """
    import sqlite3

    conn = sqlite3.connect(str(sqlite_path))
    try:
        return read_chembl_barrier(conn, parent_molregno_of_cid)
    finally:
        conn.close()


# --- Writing the columns onto the table -------------------------------------

#: Every column the barrier step writes. One per quantity and its provenance,
#: never one column per drug mixing kinds (criterion A3), plus the two derived
#: columns that carry the hierarchy.
#:
#: Every barrier column and the dtype the finished table carries it as.
#:
#: Only ``Int64``, ``float`` and ``str`` appear here, and the choice is a
#: criterion rather than a preference. A plain ``int`` or ``bool`` column has
#: to invent a value for a drug with no evidence, and 0 measurements or
#: ``False`` would read as a measured fact; criterion A10 requires an absence
#: to stay an absence with a reason, so every count is a nullable integer and
#: everything textual is a string left empty.
#:
#: ``str`` columns are object-dtype in the finished table, which is what every
#: other text column of the drug table already is; only the numeric ones are
#: cast, because an all-empty object column of floats is written to Parquet as
#: a null-typed column and comes back a different dtype than it went in as.
BARRIER_DTYPES: dict[str, object] = {
    "barrier_kp_uu": float,
    "barrier_kp_uu_n": "Int64",
    "barrier_kp_uu_type": str,
    "barrier_kp_uu_species": str,
    "barrier_kp_uu_n_species": "Int64",
    "barrier_kp_uu_activity_id": str,
    "barrier_total_ratio": float,
    "barrier_total_ratio_n": "Int64",
    "barrier_total_ratio_type": str,
    "barrier_total_ratio_species": str,
    "barrier_total_ratio_n_species": "Int64",
    "barrier_total_ratio_activity_id": str,
    "barrier_logbb": float,
    "barrier_logbb_source": str,
    "barrier_label": str,
    "barrier_label_group": str,
    "barrier_label_source": str,
    "barrier_score": float,
    "barrier_score_terms": "Int64",
    "efflux_ratio": float,
    "efflux_ratio_n": "Int64",
    "efflux_ratio_type": str,
    "efflux_ratio_species": str,
    "efflux_ratio_activity_id": str,
    "barrier_call": str,
    "barrier_call_source": str,
}

#: The barrier column names, in the order the table carries them. Derived from
#: :data:`BARRIER_DTYPES` rather than written twice, so a column cannot exist
#: without a declared type.
BARRIER_COLUMNS: tuple[str, ...] = tuple(BARRIER_DTYPES)


def cast_barrier_columns(df):
    """Give every barrier column present its declared dtype.

    Called at the end of the annotation, and safe to call again: a column the
    frame does not carry is skipped, and casting an already-cast column is a
    no-op.
    """
    import pandas as pd

    for column, dtype in BARRIER_DTYPES.items():
        if column not in df.columns:
            continue
        if dtype == "Int64":
            df[column] = pd.to_numeric(df[column], errors="coerce").astype("Int64")
        elif dtype is float:
            df[column] = pd.to_numeric(df[column], errors="coerce").astype(float)
        else:
            # The activity identifiers arrive as ChEMBL's integers, and a
            # column of integers declared str is a column that comes back from
            # Parquet as a number. They are provenance, never arithmetic, and
            # the affinity fields record their own identifiers as text, so they
            # are written as text here too. An absent value stays absent rather
            # than becoming the string "None".
            values = df[column]
            df[column] = values.where(
                values.isna(), values.astype(object).map(
                    lambda v: v if isinstance(v, str) else str(v)
                )
            ).astype(object)
    return df


def annotate_with_barrier(
    df,
    chembl_barrier: dict,
    b3db: Optional[dict] = None,
):
    """Write every barrier and efflux column onto the drug table.

    Runs after de-duplication, like the identity and mechanism annotations
    before it, so it cannot change which row survives. The values are per drug,
    so every row of a drug carries the same ones.

    The curated label is matched on ``drug_pubchem_cid``, and that column is
    what fixes where this step runs. ``_enrich_pubchem_cid`` fills it in
    :func:`repogen.data.drug_loader.load_drug_targets` after
    :func:`~repogen.data.drug_loader.merge_sources` has returned, so this
    annotation runs there too, after the UniChem enrichment. Called inside
    ``merge_sources`` instead, next to the identity annotation, it would run
    before the column exists and match no label at all, while every other
    column filled normally and every check passed.

    Without that column, or without the curated file, the label columns stay
    empty and everything else is unaffected; that is the same behaviour the
    loader already has when the UniChem mapping is absent, and the resource
    check reports it so the loss of coverage is not silent.

    Columns are built whole rather than assigned in place, because a drug with
    nothing recorded for a field needs an empty value and writing one into a
    numeric or boolean column raises rather than widening it.
    """
    import pandas as pd

    if df is None or len(df) == 0 or "drug_chembl_id" not in df.columns:
        return df

    df = df.copy()
    for column in BARRIER_COLUMNS:
        if column not in df.columns:
            df[column] = pd.NA

    cids = df["drug_chembl_id"].astype(object).astype(str)
    b3db = b3db or {}

    pubchem = None
    if "drug_pubchem_cid" in df.columns and b3db:
        pubchem = df["drug_pubchem_cid"].astype(object).map(
            lambda v: "" if v is None or (isinstance(v, float) and math.isnan(v))
            else str(v).strip().removesuffix(".0")
        )
    elif b3db:
        logger.info(
            "Barrier annotation: the table has no drug_pubchem_cid column, so "
            "no curated label can be matched; every other column is unaffected"
        )

    def _label_of(index) -> Optional[B3dbEntry]:
        if pubchem is None:
            return None
        return b3db.get(pubchem.iat[index])

    records = [chembl_barrier.get(cid) for cid in cids]
    labels = [_label_of(i) for i in range(len(df))] if pubchem is not None else [None] * len(df)

    def _column(getter) -> "pd.Series":
        return pd.Series(
            [getter(record, label) for record, label in zip(records, labels)],
            index=df.index, dtype="object",
        )

    def _q(name: str, attribute: str):
        return lambda record, _label: (
            getattr(getattr(record, name), attribute) if record is not None else None
        )

    df["barrier_kp_uu"] = _column(_q("unbound", "value"))
    df["barrier_kp_uu_n"] = _column(_q("unbound", "n_measurements"))
    df["barrier_kp_uu_type"] = _column(_q("unbound", "standard_type"))
    df["barrier_kp_uu_species"] = _column(_q("unbound", "species"))
    df["barrier_kp_uu_n_species"] = _column(_q("unbound", "n_species"))
    df["barrier_kp_uu_activity_id"] = _column(_q("unbound", "activity_id"))

    df["barrier_total_ratio"] = _column(_q("total_ratio", "value"))
    df["barrier_total_ratio_n"] = _column(_q("total_ratio", "n_measurements"))
    df["barrier_total_ratio_type"] = _column(_q("total_ratio", "standard_type"))
    df["barrier_total_ratio_species"] = _column(_q("total_ratio", "species"))
    df["barrier_total_ratio_n_species"] = _column(_q("total_ratio", "n_species"))
    df["barrier_total_ratio_activity_id"] = _column(_q("total_ratio", "activity_id"))

    df["efflux_ratio"] = _column(_q("efflux", "value"))
    df["efflux_ratio_n"] = _column(_q("efflux", "n_measurements"))
    df["efflux_ratio_type"] = _column(_q("efflux", "standard_type"))
    df["efflux_ratio_species"] = _column(_q("efflux", "species"))
    df["efflux_ratio_activity_id"] = _column(_q("efflux", "activity_id"))

    df["barrier_score"] = _column(
        lambda record, _label: record.score if record is not None else None
    )
    df["barrier_score_terms"] = _column(
        lambda record, _label: record.score_terms if record is not None else None
    )

    df["barrier_label"] = _column(
        lambda _record, label: label.label if label is not None else None
    )
    df["barrier_label_group"] = _column(
        lambda _record, label: label.group if label is not None else None
    )
    df["barrier_label_source"] = _column(
        lambda _record, label: "b3db" if label is not None else None
    )

    # The log-scale column takes ChEMBL's value where there is one and the
    # curated file's otherwise, with the source named per value.
    def _logbb(record, label):
        if record is not None and record.logbb_chembl is not None:
            return record.logbb_chembl
        if label is not None and label.logbb is not None:
            return label.logbb
        return None

    def _logbb_source(record, label):
        if record is not None and record.logbb_chembl is not None:
            return "chembl"
        if label is not None and label.logbb is not None:
            return "b3db"
        return None

    df["barrier_logbb"] = _column(_logbb)
    df["barrier_logbb_source"] = _column(_logbb_source)

    def _call(record, label) -> BarrierCall:
        return resolve_call(
            unbound_ratio=record.unbound.value if record is not None else None,
            total_ratio=record.total_ratio.value if record is not None else None,
            logbb=_logbb(record, label),
            label=label.label if label is not None else None,
            label_group=label.group if label is not None else None,
            # From the same helper the column is written from, so the tier a
            # call reports and the source the logBB column reports cannot
            # disagree.
            logbb_source=_logbb_source(record, label),
        )

    resolved = [_call(record, label) for record, label in zip(records, labels)]
    df["barrier_call"] = pd.Series(
        [c.call for c in resolved], index=df.index, dtype="object"
    )
    df["barrier_call_source"] = pd.Series(
        [c.source for c in resolved], index=df.index, dtype="object"
    )

    df = cast_barrier_columns(df)

    n_drugs = df["drug_chembl_id"].nunique()
    by_source: dict[str, int] = {}
    for call, source in zip(df["barrier_call"], df["barrier_call_source"]):
        if call != UNKNOWN:
            by_source[source] = by_source.get(source, 0) + 1
    logger.info(
        "Barrier annotation: %d rows over %d drugs; calls by evidence kind %s; "
        "%d rows carry an unbound ratio, %d a total ratio, %d a curated label, "
        "%d a computed score, %d an efflux ratio",
        len(df), n_drugs, by_source or "none",
        int(df["barrier_kp_uu"].notna().sum()),
        int(df["barrier_total_ratio"].notna().sum()),
        int(df["barrier_label"].notna().sum()),
        int(df["barrier_score"].notna().sum()),
        int(df["efflux_ratio"].notna().sum()),
    )
    return df
