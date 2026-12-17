"""Blood-brain barrier evidence for each drug, kept by quantity and source.

Brain delivery is not one number. An unbound brain-to-plasma ratio, a total
ratio, a curated penetration label and a calculated desirability score differ
by orders of magnitude in spread and are not interchangeable, so each is stored
in its own column with its own provenance and never merged into a single
"barrier value" (records 055 to 058, criterion A3).

Two derived columns carry the hierarchy instead. ``barrier_call`` is filled
from the first kind that has a value for the drug, in the order unbound ratio,
total ratio, curated label, and ``barrier_call_source`` names the kind that
produced it. The computed score is written and exported but is deliberately
excluded from that order, so an analysis can use it only by reaching for it.

What this data is worth is recorded honestly rather than implied. Every
evidence kind here failed the audit's matched-pair control: the unbound ratio
made one wrong call, the curated label three, and the score four. Only the
unbound ratio placed both sides of the antihistamine pair correctly, and it
exists for a small minority of drugs. ``barrier_call_source`` is what keeps
that visible to whoever uses the table.

Nothing in RepoGen weights by any of these columns.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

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
    """
    if unbound_ratio is not None:
        return BarrierCall(call_from_unbound(unbound_ratio), "unbound_ratio")

    if total_ratio is not None:
        return BarrierCall(call_from_total_ratio(total_ratio), "total_ratio")
    if logbb is not None:
        return BarrierCall(call_from_logbb(logbb), "total_ratio")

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
        )
