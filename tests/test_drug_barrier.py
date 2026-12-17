"""Tests for the barrier evidence rules.

The classification rules were fixed before any control drug was looked up, and
each evidence kind's verdict was scored against a matched pair of drugs. Several
tests here assert a WRONG answer on purpose: those calls are the recorded
outcome of the audit, and a test that quietly corrected one would hide the
finding the controls exist to produce.
"""

from __future__ import annotations

import itertools

import pytest

from repogen.data.drug_barrier import (
    PENETRANT,
    RESTRICTED,
    UNKNOWN,
    admits_relation,
    barrier_score,
    call_from_label,
    call_from_logbb,
    call_from_score,
    call_from_total_ratio,
    call_from_unbound,
    logbb_from_ratio,
    ratio_in_units,
    reduce_measurements,
    resolve_call,
    score_terms,
)


class TestDesirabilityScore:
    """The six terms, against the published table they come from."""

    def test_every_term_is_one_on_its_plateau(self) -> None:
        terms = score_terms(clogp=3, clogd=2, mw=360, tpsa=90, hbd=0.5, basic_pka=8)
        assert terms == {
            "clogp": 1.0, "clogd": 1.0, "mw": 1.0,
            "tpsa": 1.0, "hbd": 1.0, "basic_pka": 1.0,
        }
        assert barrier_score(
            clogp=3, clogd=2, mw=360, tpsa=90, hbd=0.5, basic_pka=8
        ) == (6.0, 6)

    def test_every_term_is_zero_past_its_limit(self) -> None:
        terms = score_terms(
            clogp=5.1, clogd=4.1, mw=501, tpsa=121, hbd=3.6, basic_pka=10.1
        )
        assert set(terms.values()) == {0.0}
        assert barrier_score(
            clogp=5.1, clogd=4.1, mw=501, tpsa=121, hbd=3.6, basic_pka=10.1
        ) == (0.0, 6)

    @pytest.mark.parametrize(
        "kwargs,name,expected",
        [
            ({"clogp": 4}, "clogp", 0.5),
            ({"clogd": 3}, "clogd", 0.5),
            ({"mw": 430}, "mw", 0.5),
            ({"hbd": 2}, "hbd", 0.5),
            ({"basic_pka": 9}, "basic_pka", 0.5),
        ],
    )
    def test_the_ramp_is_linear(self, kwargs, name, expected) -> None:
        """Halfway between the two inflection points is half desirable.

        The article states that the transformation between inflection points is
        linear, so a midpoint is the check that the ramp is a straight line and
        not a curve.
        """
        assert score_terms(**kwargs)[name] == pytest.approx(expected)

    @pytest.mark.parametrize(
        "tpsa,expected",
        [
            (10, 0.0), (20, 0.0), (30, 0.5), (40, 1.0), (65, 1.0),
            (90, 1.0), (105, 0.5), (120, 0.0), (200, 0.0),
        ],
    )
    def test_polar_surface_area_is_a_hump(self, tpsa, expected) -> None:
        """Undesirable on both sides, desirable in the middle band."""
        assert score_terms(tpsa=tpsa)["tpsa"] == pytest.approx(expected)

    def test_a_missing_property_is_absent_not_zero(self) -> None:
        """A property nobody measured is not an undesirable one."""
        terms = score_terms(clogp=3, mw=360)
        assert set(terms) == {"clogp", "mw"}
        assert barrier_score(clogp=3, mw=360) == (2.0, 2)

    def test_no_properties_gives_no_score(self) -> None:
        assert barrier_score() == (None, 0)


class TestClassificationRules:
    def test_unbound_has_an_indeterminate_band(self) -> None:
        assert call_from_unbound(0.3) == PENETRANT
        assert call_from_unbound(5.5) == PENETRANT
        assert call_from_unbound(0.09) == RESTRICTED
        assert call_from_unbound(0.2) == UNKNOWN
        assert call_from_unbound(None) == UNKNOWN

    def test_the_unbound_rule_resolves_both_sides_of_the_control_pair(self) -> None:
        """The one kind that placed the antihistamine pair correctly."""
        assert call_from_unbound(5.5) == PENETRANT      # diphenhydramine
        assert call_from_unbound(0.061) == RESTRICTED   # desloratadine

    def test_the_total_ratio_rule_splits_at_a_point(self) -> None:
        assert call_from_total_ratio(0.11) == PENETRANT
        assert call_from_total_ratio(0.1) == RESTRICTED
        assert call_from_total_ratio(None) == UNKNOWN

    def test_the_total_ratio_rule_reproduces_its_wrong_call(self) -> None:
        """Recorded as wrong, and kept wrong.

        A mouse total ratio of 0.138 puts fexofenadine on the penetrant side,
        where it does not belong. The rule has no indeterminate band, the drug
        has no unbound ratio in ChEMBL, and changing the threshold now would be
        tuning against a control drug.
        """
        assert call_from_total_ratio(0.138) == PENETRANT

    def test_logbb_matches_the_ratio_rule(self) -> None:
        assert call_from_logbb(-0.3) == PENETRANT
        assert call_from_logbb(-1.0) == RESTRICTED
        assert call_from_logbb(-1.5) == RESTRICTED

    def test_curated_labels_are_read_only_from_stated_groups(self) -> None:
        assert call_from_label("BBB+", "A") == PENETRANT
        assert call_from_label("BBB-", "B") == RESTRICTED
        assert call_from_label("BBB+", "C") == UNKNOWN
        assert call_from_label("BBB+", "D") == UNKNOWN
        assert call_from_label(None, "A") == UNKNOWN

    def test_the_label_reproduces_its_wrong_calls(self) -> None:
        """Two of the control drugs are labelled on the wrong side."""
        assert call_from_label("BBB+", "A") == PENETRANT   # loratadine
        assert call_from_label("BBB+", "A") == PENETRANT   # fexofenadine

    def test_the_score_rule_needs_enough_terms(self) -> None:
        assert call_from_score(4.0, 6) == PENETRANT
        assert call_from_score(2.0, 6) == RESTRICTED
        assert call_from_score(3.0, 6) == UNKNOWN
        assert call_from_score(5.63, 4) == UNKNOWN
        assert call_from_score(None, 6) == UNKNOWN

    def test_the_score_rule_reproduces_its_wrong_calls(self) -> None:
        """Four controls are placed wrongly by the score, as predicted."""
        assert call_from_score(5.63, 6) == PENETRANT   # cetirizine
        assert call_from_score(4.06, 6) == PENETRANT   # loratadine
        assert call_from_score(4.10, 6) == PENETRANT   # amlodipine
        assert call_from_score(4.50, 5) == PENETRANT   # methylnaltrexone


class TestCallHierarchy:
    def test_the_unbound_ratio_wins_wherever_it_exists(self) -> None:
        got = resolve_call(unbound_ratio=5.5, total_ratio=0.001, label="BBB-",
                           label_group="A")
        assert (got.call, got.source) == (PENETRANT, "unbound_ratio")

    def test_an_indeterminate_unbound_ratio_is_not_overridden(self) -> None:
        """The order stops at the first kind that HAS a value.

        A drug measured in the indeterminate band is unknown. Falling through
        would let a curated label decide for precisely the drugs where the most
        trusted kind was measured, and would make the source column name the
        wrong kind.
        """
        got = resolve_call(unbound_ratio=0.2, label="BBB-", label_group="B")
        assert (got.call, got.source) == (UNKNOWN, "unbound_ratio")

    def test_the_total_ratio_is_used_when_there_is_no_unbound(self) -> None:
        got = resolve_call(total_ratio=0.138, label="BBB-", label_group="A")
        assert (got.call, got.source) == (PENETRANT, "total_ratio")

    def test_logbb_stands_in_for_a_total_ratio(self) -> None:
        got = resolve_call(logbb=-0.3)
        assert (got.call, got.source) == (PENETRANT, "total_ratio")

    def test_the_label_is_the_last_resort(self) -> None:
        got = resolve_call(label="BBB+", label_group="A")
        assert (got.call, got.source) == (PENETRANT, "curated_label")

    def test_an_unreadable_group_leaves_the_call_unknown(self) -> None:
        got = resolve_call(label="BBB+", label_group="C")
        assert (got.call, got.source) == (UNKNOWN, "")

    def test_nothing_known_gives_an_empty_source(self) -> None:
        got = resolve_call()
        assert (got.call, got.source) == (UNKNOWN, "")

    def test_the_computed_score_can_never_reach_a_call(self) -> None:
        """The hierarchy takes no score argument at all.

        Ivan's decision of 2026-12-02 keeps the score as a column and out of
        the call, so the kind that failed four of its controls cannot reach a
        penetrant-or-restricted answer through the fallback. This asserts the
        signature, which is what makes that structural rather than a habit.
        """
        with pytest.raises(TypeError):
            resolve_call(score=6.0)  # type: ignore[call-arg]


class TestMeasurementReduction:
    def test_an_odd_count_takes_the_middle_measurement(self) -> None:
        got = reduce_measurements([
            (0.1, "BPR", "rat", 1),
            (0.5, "Kp", "rat", 2),
            (0.9, "BPR", "mouse", 3),
        ])
        assert got.value == 0.5
        assert got.activity_id == 2
        assert got.standard_type == "Kp"
        assert got.n_measurements == 3

    def test_an_even_count_averages_and_names_the_lower_row(self) -> None:
        """About a seventh of the groups in ChEMBL have an even count."""
        got = reduce_measurements([
            (0.10, "BPR", "rat", 7),
            (0.20, "BPR", "mouse", 3),
        ])
        assert got.value == pytest.approx(0.15)
        assert got.activity_id == 7
        assert got.species == "rat"

    def test_the_result_does_not_depend_on_row_order(self) -> None:
        """Criterion A6: the same inputs give the same answer however they arrive."""
        rows = [
            (0.10, "BPR", "rat", 7),
            (0.20, "BPR", "mouse", 3),
            (0.05, "Kp", "dog", 11),
        ]
        results = {reduce_measurements(list(p)) for p in itertools.permutations(rows)}
        assert len(results) == 1

    def test_equal_values_break_on_activity_id(self) -> None:
        got = reduce_measurements([
            (0.3, "BPR", "rat", 9),
            (0.3, "BPR", "mouse", 4),
        ])
        assert got.activity_id == 4

    def test_a_pooled_median_says_how_many_species_it_pooled(self) -> None:
        """One species is named, and the pooling stays visible beside it."""
        got = reduce_measurements([
            (0.1, "BPR", "rat", 1),
            (0.2, "BPR", "mouse", 2),
            (0.3, "BPR", "rat", 3),
        ])
        assert got.species == "mouse"
        assert got.n_species == 2

    def test_no_measurements_gives_an_empty_result(self) -> None:
        got = reduce_measurements([])
        assert got.value is None
        assert got.n_measurements == 0
        assert got.activity_id is None


class TestAdmission:
    @pytest.mark.parametrize("relation", [None, "", "="])
    def test_an_exact_measurement_is_admitted(self, relation) -> None:
        assert admits_relation(relation)

    @pytest.mark.parametrize("relation", ["<", ">", ">=", "<=", "~"])
    def test_a_bound_is_not_a_measurement(self, relation) -> None:
        """The defect record 049 removed from the affinity fields."""
        assert not admits_relation(relation)

    @pytest.mark.parametrize(
        "value,units,expected",
        [
            (5.5, None, 5.5),
            (5.5, "", 5.5),
            (13.8, "%", 0.138),
            (29.0, "ml/g", None),
            (1.0, "nM", None),
            (27.0, "10^-6 cm/s", None),
            (8.0, "10'-3/hr", None),
        ],
    )
    def test_only_a_ratio_is_read_as_a_ratio(self, value, units, expected) -> None:
        """An admitted type can still carry some other quantity's units."""
        assert ratio_in_units(value, units) == expected

    def test_a_non_positive_ratio_has_no_logarithm(self) -> None:
        """No floor is substituted, because that would invent a measurement."""
        assert logbb_from_ratio(0.0) is None
        assert logbb_from_ratio(-1.0) is None
        assert logbb_from_ratio(0.1) == pytest.approx(-1.0)
        assert logbb_from_ratio(1.0) == pytest.approx(0.0)
