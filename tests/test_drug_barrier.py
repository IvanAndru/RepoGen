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


# --- Reading from a database and from the curated file ----------------------


def _barrier_db(tmp_path):
    """A minimal ChEMBL-shaped database holding one drug per case under test."""
    import sqlite3

    path = tmp_path / "chembl_mini.db"
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE molecule_hierarchy (molregno INTEGER, parent_molregno INTEGER);
        CREATE TABLE assays (
            assay_id INTEGER, description TEXT, assay_organism TEXT, tid INTEGER
        );
        CREATE TABLE target_dictionary (tid INTEGER, chembl_id TEXT);
        CREATE TABLE activities (
            activity_id INTEGER, assay_id INTEGER, molregno INTEGER,
            standard_type TEXT, standard_relation TEXT,
            standard_value REAL, standard_units TEXT
        );
        CREATE TABLE compound_properties (
            molregno INTEGER, cx_logp REAL, cx_logd REAL, mw_freebase REAL,
            psa REAL, hbd INTEGER, cx_most_bpka REAL
        );
        """
    )
    # Assay 1 names the brain; assay 2 does not; assay 3 is the transporter.
    conn.executemany(
        "INSERT INTO assays VALUES (?,?,?,?)",
        [
            (1, "Brain to plasma ratio in rat", "Rattus norvegicus", 10),
            (2, "Binding affinity at the receptor", "Homo sapiens", 10),
            (3, "Efflux ratio across a monolayer", "Homo sapiens", 99),
        ],
    )
    conn.execute("INSERT INTO target_dictionary VALUES (99, 'CHEMBL4302')")
    conn.executemany(
        "INSERT INTO activities VALUES (?,?,?,?,?,?,?)",
        [
            # 1: an unbound ratio, admitted
            (101, 1, 1, "K(p,uu,brain)", "=", 0.42, None),
            # 2: a total ratio recorded as a percentage, divided by 100
            (102, 1, 2, "BPR", "=", 13.8, "%"),
            # 3: a bound, refused
            (103, 1, 3, "BPR", "<", 0.5, None),
            # 4: a permeability under an admitted type, refused on units
            (104, 1, 4, "Kp", "=", 27.0, "10^-6 cm/s"),
            # 5: a distribution volume under an admitted type, refused on units
            (105, 1, 5, "Kp", "=", 29.0, "ml/g"),
            # 6: a logBB recorded directly
            (106, 1, 6, "logBB", "=", -0.3, None),
            # 7: a total ratio of zero, which has no logarithm
            (107, 1, 7, "BPR", "=", 0.0, None),
            # 8: an ordinary pharmacology assay that happens to be on the drug
            (108, 2, 8, "Ki", "=", 5.0, "nM"),
            # 9: an efflux substrate readout
            (109, 3, 9, "Ratio_Papp", "=", 12.0, None),
            # 9 again: an inhibition readout on the transporter, not a substrate
            (110, 3, 9, "IC50", "=", 100.0, "nM"),
            # 10: a salt, whose measurement must reach its parent
            (111, 1, 11, "K(p,uu,brain)", "=", 0.9, None),
        ],
    )
    conn.execute("INSERT INTO molecule_hierarchy VALUES (11, 10)")
    conn.execute(
        "INSERT INTO compound_properties VALUES (12, 3.0, 2.0, 360.0, 90.0, 0, 8.0)"
    )
    conn.commit()
    return conn


class TestReadingFromChembl:
    @pytest.fixture()
    def conn(self, tmp_path):
        return _barrier_db(tmp_path)

    @staticmethod
    def _read(conn, mapping):
        from repogen.data.drug_barrier import read_chembl_barrier

        return read_chembl_barrier(conn, mapping)

    def test_an_unbound_activity_becomes_an_unbound_ratio(self, conn) -> None:
        got = self._read(conn, {"CHEMBL1": 1})
        assert got["CHEMBL1"].unbound.value == pytest.approx(0.42)
        assert got["CHEMBL1"].unbound.standard_type == "K(p,uu,brain)"
        assert got["CHEMBL1"].unbound.species == "Rattus norvegicus"

    def test_a_percentage_ratio_is_divided_by_one_hundred(self, conn) -> None:
        got = self._read(conn, {"CHEMBL2": 2})
        assert got["CHEMBL2"].total_ratio.value == pytest.approx(0.138)

    def test_a_bound_is_not_admitted(self, conn) -> None:
        got = self._read(conn, {"CHEMBL3": 3})
        assert "CHEMBL3" not in got

    @pytest.mark.parametrize("cid,molregno", [("CHEMBL4", 4), ("CHEMBL5", 5)])
    def test_an_admitted_type_with_other_units_is_refused(
        self, conn, cid, molregno
    ) -> None:
        """A permeability and a distribution volume are not ratios."""
        got = self._read(conn, {cid: molregno})
        assert cid not in got

    def test_a_recorded_logbb_is_used_as_recorded(self, conn) -> None:
        got = self._read(conn, {"CHEMBL6": 6})
        assert got["CHEMBL6"].logbb == pytest.approx(-0.3)
        assert got["CHEMBL6"].logbb_source == "chembl"

    def test_a_zero_ratio_leaves_the_log_empty(self, conn) -> None:
        """The measured ratio is kept; no floor is invented for the log."""
        got = self._read(conn, {"CHEMBL7": 7})
        assert got["CHEMBL7"].total_ratio.value == 0.0
        assert got["CHEMBL7"].logbb is None

    def test_pharmacology_on_a_drug_is_not_barrier_evidence(self, conn) -> None:
        got = self._read(conn, {"CHEMBL8": 8})
        assert "CHEMBL8" not in got

    def test_only_a_substrate_readout_becomes_an_efflux_ratio(self, conn) -> None:
        """An inhibition readout on the transporter is a different claim."""
        got = self._read(conn, {"CHEMBL9": 9})
        assert got["CHEMBL9"].efflux.value == pytest.approx(12.0)
        assert got["CHEMBL9"].efflux.n_measurements == 1

    def test_a_salts_measurement_reaches_its_parent(self, conn) -> None:
        """Both the salt and the parent carry the parent's evidence."""
        got = self._read(conn, {"CHEMBL10": 10, "CHEMBL10_SALT": 10})
        assert got["CHEMBL10"].unbound.value == pytest.approx(0.9)
        assert got["CHEMBL10_SALT"].unbound.value == pytest.approx(0.9)

    def test_the_score_is_computed_from_the_properties_table(self, conn) -> None:
        got = self._read(conn, {"CHEMBL12": 12})
        assert got["CHEMBL12"].score == pytest.approx(6.0)
        assert got["CHEMBL12"].score_terms == 6

    def test_a_drug_with_nothing_recorded_is_left_out(self, conn) -> None:
        got = self._read(conn, {"CHEMBL999": 999})
        assert "CHEMBL999" not in got

    def test_a_trimmed_export_costs_only_its_own_field(self, conn) -> None:
        """A missing properties table loses the score and nothing else."""
        conn.execute("DROP TABLE compound_properties")
        got = self._read(conn, {"CHEMBL1": 1, "CHEMBL12": 12})
        assert got["CHEMBL1"].unbound.value == pytest.approx(0.42)
        assert "CHEMBL12" not in got

    def test_no_drugs_asked_about_reads_nothing(self, conn) -> None:
        assert self._read(conn, {}) == {}


class TestReadingB3db:
    @staticmethod
    def _write(tmp_path, rows):
        header = (
            "NO.\tcompound_name\tIUPAC_name\tSMILES\tCID\tlogBB\tBBB+/BBB-"
            "\tInchi\tthreshold\treference\tgroup\tcomments"
        )
        lines = [header]
        for n, (cid, logbb, label, group) in enumerate(rows, start=1):
            lines.append(
                f"{n}\tname{n}\tiupac\tCCO\t{cid}\t{logbb}\t{label}"
                f"\tInChI=1S/x\t-1\tref\t{group}\t"
            )
        path = tmp_path / "b3db.tsv"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    def test_groups_a_and_b_are_read_and_d_is_not(self, tmp_path) -> None:
        from repogen.data.drug_barrier import read_b3db

        path = self._write(tmp_path, [
            ("111", "1.3", "BBB+", "A"),
            ("222", "", "BBB-", "B"),
            ("333", "", "BBB+", "C"),
            ("444", "", "BBB+", "D"),
        ])
        got = read_b3db(path)
        assert set(got) == {"111", "222", "333"}
        assert got["111"].logbb == pytest.approx(1.3)
        assert got["333"].group == "C"

    def test_a_cid_written_as_a_float_is_normalised(self, tmp_path) -> None:
        from repogen.data.drug_barrier import read_b3db

        got = read_b3db(self._write(tmp_path, [("555.0", "", "BBB+", "A")]))
        assert "555" in got

    def test_a_cid_labelled_both_ways_is_dropped(self, tmp_path) -> None:
        """There is no basis for preferring one of two disagreeing labels."""
        from repogen.data.drug_barrier import read_b3db

        got = read_b3db(self._write(tmp_path, [
            ("777", "", "BBB+", "A"),
            ("777", "", "BBB-", "B"),
        ]))
        assert "777" not in got

    def test_a_repeated_cid_that_agrees_is_kept_once(self, tmp_path) -> None:
        from repogen.data.drug_barrier import read_b3db

        got = read_b3db(self._write(tmp_path, [
            ("888", "", "BBB+", "A"),
            ("888", "", "BBB+", "A"),
        ]))
        assert got["888"].label == "BBB+"

    def test_a_row_with_no_cid_cannot_be_matched(self, tmp_path) -> None:
        from repogen.data.drug_barrier import read_b3db

        got = read_b3db(self._write(tmp_path, [("", "", "BBB+", "A")]))
        assert got == {}


class TestAnnotatingTheTable:
    @staticmethod
    def _frame(**overrides):
        import pandas as pd

        data = {
            "drug_chembl_id": ["CHEMBL1", "CHEMBL1", "CHEMBL2", "CHEMBL9"],
            "drug_name": ["one", "one", "two", "nine"],
            "drug_pubchem_cid": ["11", "11", "22", None],
            "gene_symbol": ["A", "B", "C", "D"],
        }
        data.update(overrides)
        return pd.DataFrame(data)

    @staticmethod
    def _evidence():
        from repogen.data.drug_barrier import DrugBarrier, QuantityEvidence

        return {
            "CHEMBL1": DrugBarrier(
                unbound=QuantityEvidence(5.5, 3, "K(p,uu,brain)", "rat", 1, 777),
                score=4.2, score_terms=6,
            ),
            "CHEMBL2": DrugBarrier(
                total_ratio=QuantityEvidence(0.05, 2, "BPR", "mouse", 1, 888),
                logbb_chembl=-1.3,
            ),
        }

    def _annotate(self, frame=None, evidence=None, b3db=None):
        from repogen.data.drug_barrier import annotate_with_barrier

        return annotate_with_barrier(
            self._frame() if frame is None else frame,
            self._evidence() if evidence is None else evidence,
            b3db,
        )

    def test_every_column_is_written(self) -> None:
        from repogen.data.drug_barrier import BARRIER_COLUMNS

        out = self._annotate()
        assert set(BARRIER_COLUMNS) <= set(out.columns)

    def test_every_row_of_a_drug_carries_the_same_values(self) -> None:
        """The values are per drug, so rows of one drug cannot disagree."""
        out = self._annotate()
        first, second = out.iloc[0], out.iloc[1]
        assert first["barrier_kp_uu"] == second["barrier_kp_uu"]
        assert first["barrier_call"] == second["barrier_call"]
        assert first["barrier_call_source"] == second["barrier_call_source"]

    def test_provenance_travels_with_the_value(self) -> None:
        out = self._annotate()
        row = out.iloc[0]
        assert row["barrier_kp_uu"] == pytest.approx(5.5)
        assert row["barrier_kp_uu_n"] == 3
        assert row["barrier_kp_uu_type"] == "K(p,uu,brain)"
        assert row["barrier_kp_uu_species"] == "rat"
        # Text, not ChEMBL's integer: the column is declared str, and a
        # column of integers declared str comes back from Parquet a number.
        assert row["barrier_kp_uu_activity_id"] == "777"

    def test_a_drug_with_nothing_recorded_gets_empty_values(self) -> None:
        out = self._annotate()
        row = out[out["drug_chembl_id"] == "CHEMBL9"].iloc[0]
        assert pd_isna(row["barrier_kp_uu"])
        assert pd_isna(row["barrier_score"])
        assert row["barrier_call"] == UNKNOWN
        assert row["barrier_call_source"] == ""

    def test_a_curated_label_is_matched_on_the_pubchem_identifier(self) -> None:
        from repogen.data.drug_barrier import B3dbEntry

        out = self._annotate(b3db={"22": B3dbEntry("BBB+", "A", None)})
        row = out[out["drug_chembl_id"] == "CHEMBL2"].iloc[0]
        assert row["barrier_label"] == "BBB+"
        assert row["barrier_label_group"] == "A"
        assert row["barrier_label_source"] == "b3db"

    def test_a_label_does_not_override_a_measured_ratio(self) -> None:
        """The drug has a total ratio, so the label is recorded but not used."""
        from repogen.data.drug_barrier import B3dbEntry

        out = self._annotate(b3db={"22": B3dbEntry("BBB+", "A", None)})
        row = out[out["drug_chembl_id"] == "CHEMBL2"].iloc[0]
        assert row["barrier_label"] == "BBB+"
        assert row["barrier_call"] == RESTRICTED
        assert row["barrier_call_source"] == "total_ratio"

    def test_chembl_wins_the_shared_log_column(self) -> None:
        from repogen.data.drug_barrier import B3dbEntry

        out = self._annotate(b3db={"22": B3dbEntry("BBB+", "A", 2.0)})
        row = out[out["drug_chembl_id"] == "CHEMBL2"].iloc[0]
        assert row["barrier_logbb"] == pytest.approx(-1.3)
        assert row["barrier_logbb_source"] == "chembl"

    def test_the_curated_value_fills_the_log_column_when_chembl_has_none(self) -> None:
        from repogen.data.drug_barrier import B3dbEntry

        out = self._annotate(b3db={"11": B3dbEntry("BBB+", "A", 1.1)})
        row = out.iloc[0]
        assert row["barrier_logbb"] == pytest.approx(1.1)
        assert row["barrier_logbb_source"] == "b3db"

    def test_without_the_identifier_column_only_labels_are_lost(self) -> None:
        """The same behaviour the loader already has without the mapping."""
        from repogen.data.drug_barrier import B3dbEntry

        frame = self._frame()
        frame = frame.drop(columns=["drug_pubchem_cid"])
        out = self._annotate(frame=frame, b3db={"22": B3dbEntry("BBB+", "A", None)})
        assert out["barrier_label"].isna().all()
        assert out.iloc[0]["barrier_kp_uu"] == pytest.approx(5.5)

    def test_an_empty_table_is_returned_unchanged(self) -> None:
        import pandas as pd

        empty = pd.DataFrame({"drug_chembl_id": []})
        out = self._annotate(frame=empty)
        assert len(out) == 0

    def test_the_score_is_written_but_reaches_no_call(self) -> None:
        """CHEMBL1 scores above the threshold; its call comes from the ratio."""
        out = self._annotate()
        row = out.iloc[0]
        assert row["barrier_score"] == pytest.approx(4.2)
        assert row["barrier_score_terms"] == 6
        assert row["barrier_call_source"] == "unbound_ratio"

    def test_a_score_alone_never_produces_a_call(self) -> None:
        from repogen.data.drug_barrier import DrugBarrier

        out = self._annotate(evidence={"CHEMBL1": DrugBarrier(score=6.0, score_terms=6)})
        row = out.iloc[0]
        assert row["barrier_score"] == pytest.approx(6.0)
        assert row["barrier_call"] == UNKNOWN
        assert row["barrier_call_source"] == ""


def pd_isna(value) -> bool:
    import pandas as pd

    return bool(pd.isna(value))


class TestTheThreeStatesOfACall:
    """``barrier_call`` and ``barrier_call_source`` carry three states.

    Documented in `docs/data_requirements.md` section 5.11 as a contract, and
    measured on the shipped configuration at 3,194 drugs decided and 103
    consulted but undecided, of which 59 carry a total ratio or a logBB and 8
    a curated label that a fall-through would have used. The third state is
    the one a reader is most likely to misread, so it is pinned here.
    """

    def test_a_decided_call_names_its_kind(self) -> None:
        call = resolve_call(unbound_ratio=0.8)
        assert (call.call, call.source) == (PENETRANT, "unbound_ratio")
        call = resolve_call(unbound_ratio=0.05)
        assert (call.call, call.source) == (RESTRICTED, "unbound_ratio")

    def test_an_indeterminate_kind_is_unknown_but_still_named(self) -> None:
        # The band is closed below and open above: penetrant at or above 0.3,
        # restricted strictly below 0.1. The real table's 103 undecided drugs
        # span 0.1 to 0.292, which is that band.
        for ratio in (0.1, 0.2, 0.292, 0.2999):
            call = resolve_call(unbound_ratio=ratio)
            assert call.call == UNKNOWN, ratio
            assert call.source == "unbound_ratio", (
                f"an unbound ratio of {ratio} is undecided, and the column has "
                "to say which kind was undecided about it"
            )
        # Either edge is a decision, not an absence of one.
        assert resolve_call(unbound_ratio=0.3).call == PENETRANT
        assert resolve_call(unbound_ratio=0.0999).call == RESTRICTED

    def test_nothing_found_is_unknown_with_no_kind(self) -> None:
        call = resolve_call()
        assert (call.call, call.source) == (UNKNOWN, "")

    def test_an_undecided_kind_does_not_fall_through(self) -> None:
        """The measured behaviour of 59 drugs on the shipped configuration.

        An unbound ratio in the indeterminate band must not be overridden by a
        total ratio, a logBB or a curated label. Record 055 resolves on the
        first kind that has a value, and every wrong call the audit scored came
        from one of the kinds below the unbound ratio, so falling through would
        trade a truthful "cannot tell" for a call from a kind that has been
        wrong.
        """
        call = resolve_call(
            unbound_ratio=0.2, total_ratio=5.0, logbb=0.7,
            label="BBB+", label_group="A",
        )
        assert (call.call, call.source) == (UNKNOWN, "unbound_ratio")

    def test_a_score_alone_never_reaches_any_state_but_the_third(self) -> None:
        """594,913 drugs on the shipped configuration have only a score."""
        call = resolve_call()
        assert (call.call, call.source) == (UNKNOWN, "")
        # The score is not a parameter of the resolution at all, which is the
        # structural reason it cannot leak into a call.
        import inspect
        assert "score" not in inspect.signature(resolve_call).parameters


class TestTheSourceIsTheTier:
    """``barrier_call_source`` is the reliability tier, not the quantity name.

    Record 055 says the name is the tier, emphasising the word "is": a user
    who trusts only measured unbound data filters to ``barrier_call_source ==
    'unbound_ratio'``. A logBB has two possible origins, ChEMBL's measurement
    and the curated file's literature value against a threshold, and the same
    record separates them on that ground. Reporting a curated value under a
    measured tier was 329 drugs of 3,194 calls on the shipped configuration.
    """

    def test_a_chembl_logbb_is_a_measured_ratio(self) -> None:
        call = resolve_call(logbb=0.5, logbb_source="chembl")
        assert call.source == "total_ratio"

    def test_a_curated_logbb_is_not(self) -> None:
        call = resolve_call(logbb=0.5, logbb_source="b3db")
        assert call.source == "curated_label", (
            "a logBB read from the curated file is a literature value against "
            "a threshold, and a reader filtering for measured ratios must not "
            "be handed it"
        )

    def test_the_call_itself_is_the_same_either_way(self) -> None:
        """Only the tier moves, because the threshold is the same one."""
        for logbb, expected in ((0.5, PENETRANT), (-2.0, RESTRICTED)):
            from_chembl = resolve_call(logbb=logbb, logbb_source="chembl")
            from_b3db = resolve_call(logbb=logbb, logbb_source="b3db")
            assert from_chembl.call == from_b3db.call == expected

    def test_a_measured_total_ratio_still_outranks_a_curated_logbb(self) -> None:
        call = resolve_call(total_ratio=0.5, logbb=-3.0, logbb_source="b3db")
        assert call.source == "total_ratio"

    def test_the_tier_agrees_with_the_logbb_source_column(self) -> None:
        """The table's two columns must not contradict each other."""
        import pandas as pd

        from repogen.data.drug_barrier import (
            B3dbEntry, DrugBarrier, annotate_with_barrier,
        )

        frame = pd.DataFrame({
            "drug_chembl_id": ["CHEMBL1", "CHEMBL2"],
            "drug_pubchem_cid": ["111", "222"],
        })
        chembl = {"CHEMBL1": DrugBarrier(logbb_chembl=0.5)}
        curated = {"222": B3dbEntry(label="BBB+", group="A", logbb=0.5)}
        out = annotate_with_barrier(frame, chembl, curated)
        by_drug = out.set_index("drug_chembl_id")
        assert by_drug.loc["CHEMBL1", "barrier_logbb_source"] == "chembl"
        assert by_drug.loc["CHEMBL1", "barrier_call_source"] == "total_ratio"
        assert by_drug.loc["CHEMBL2", "barrier_logbb_source"] == "b3db"
        assert by_drug.loc["CHEMBL2", "barrier_call_source"] == "curated_label"
