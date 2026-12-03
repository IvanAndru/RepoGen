"""Tests for repogen.data.drug_affinity (records 050, 051).

The rule itself (which measurement a pair keeps), its independence from the
order the rows arrive in, and the provenance every value carries.
"""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from repogen.data.drug_affinity import (
    MEASUREMENT_COLUMNS,
    MISSING_REASONS,
    PROVENANCE_COLUMNS,
    annotate_with_affinity,
    load_affinity_measurements,
    measurements_frame,
    select_per_pair,
)
from repogen.data.drug_loader import (
    _CHEMBL_QUERY_AFFINITIES,
    _finalize_schema,
    load_pdsp,
    merge_sources,
)

_GENES = {
    "P28223": ("HTR2A", "ENSG00000102468", "P28223", 3356),
    "P14416": ("DRD2", "ENSG00000149295", "P14416", 1813),
    "P35462": ("DRD3", "ENSG00000151577", "P35462", 1814),
}


class _Converter:
    def get_full_record(self, gene_id: str, id_type: str):
        g = _GENES.get(gene_id)
        if g is None:
            return None
        return {"symbol": g[0], "ensembl": g[1], "uniprot": g[2], "entrez": g[3]}

    def batch_annotate(self, df, id_column, id_type):  # pragma: no cover
        return df


def _measurement(
    drug: str = "CHEMBL1",
    gene: str = "HTR2A",
    source: str = "chembl",
    record: str = "1",
    assay: str | None = "11",
    assay_type: str | None = "B",
    relation: str = "=",
    atype: str = "Ki",
    pchembl: float | None = 8.0,
) -> dict:
    value = None if pchembl is None else 10 ** (9.0 - pchembl)
    return {
        "drug_chembl_id": drug,
        "gene_symbol": gene,
        "affinity_source": source,
        "affinity_record_id": record,
        "affinity_assay_id": assay,
        "affinity_assay_type": assay_type,
        "affinity_relation": relation,
        "affinity_type": atype,
        "affinity_value": value,
        "affinity_unit": "nM",
        "pchembl_value": pchembl,
    }


def _frame(*rows: dict) -> pd.DataFrame:
    return pd.DataFrame(list(rows), columns=list(MEASUREMENT_COLUMNS))


def _pair_table(**overrides) -> pd.DataFrame:
    row = {
        "drug_name": "drug A",
        "drug_chembl_id": "CHEMBL1",
        "gene_symbol": "HTR2A",
        "interaction_type": "antagonist",
        "max_phase": 4,
        "source": "chembl",
        "confidence": "high",
        "mechanism_of_action": "5-HT2A antagonist",
        "pchembl_value": np.nan,
        "affinity_value": np.nan,
        "affinity_type": None,
        "affinity_unit": None,
    }
    row.update(overrides)
    return pd.DataFrame([row])


class TestTheRule:
    """Which of a pair's measurements is kept (record 050)."""

    def test_equilibrium_constant_beats_an_assay_dependent_one(self) -> None:
        """A pair with a Ki and an IC50 keeps the Ki, however strong the IC50."""
        m = _frame(
            _measurement(record="1", atype="Ki", pchembl=6.0),
            _measurement(record="2", atype="IC50", pchembl=9.0),
        )
        kept = select_per_pair(m)
        assert len(kept) == 1
        assert kept.iloc[0]["affinity_type"] == "Ki"
        assert kept.iloc[0]["pchembl_value"] == 6.0
        assert kept.iloc[0]["affinity_record_id"] == "1"

    def test_the_lower_tier_is_used_when_no_equilibrium_measurement_exists(self) -> None:
        m = _frame(
            _measurement(record="1", atype="EC50", pchembl=7.0),
            _measurement(record="2", atype="IC50", pchembl=6.0),
        )
        kept = select_per_pair(m)
        assert kept.iloc[0]["affinity_type"] == "IC50"
        assert kept.iloc[0]["pchembl_value"] == 6.0

    def test_the_kept_value_is_one_of_the_measurements_not_an_average(self) -> None:
        """Four measurements: the lower median is the second of the four."""
        m = _frame(
            _measurement(record="1", pchembl=5.0),
            _measurement(record="2", pchembl=6.0),
            _measurement(record="3", pchembl=8.0),
            _measurement(record="4", pchembl=9.0),
        )
        kept = select_per_pair(m)
        value = kept.iloc[0]["pchembl_value"]
        assert value == 6.0
        assert value in set(m["pchembl_value"])
        assert kept.iloc[0]["affinity_record_id"] == "2"
        assert kept.iloc[0]["affinity_n"] == 4
        assert kept.iloc[0]["affinity_spread"] == pytest.approx(4.0)

    def test_an_odd_count_keeps_the_middle_measurement(self) -> None:
        m = _frame(
            _measurement(record="1", pchembl=5.0),
            _measurement(record="2", pchembl=7.5),
            _measurement(record="3", pchembl=9.0),
        )
        assert select_per_pair(m).iloc[0]["pchembl_value"] == 7.5

    def test_one_measurement_is_kept_as_it_is(self) -> None:
        m = _frame(_measurement(record="7", pchembl=8.4))
        kept = select_per_pair(m)
        assert kept.iloc[0]["pchembl_value"] == 8.4
        assert kept.iloc[0]["affinity_n"] == 1
        assert kept.iloc[0]["affinity_spread"] == pytest.approx(0.0)

    def test_the_maximum_is_not_what_is_kept(self) -> None:
        """The rule the baseline appeared to intend, stated as a difference."""
        m = _frame(
            _measurement(record="1", pchembl=5.0),
            _measurement(record="2", pchembl=9.0),
        )
        assert select_per_pair(m).iloc[0]["pchembl_value"] == 5.0

    def test_a_tie_goes_to_the_smaller_record_id(self) -> None:
        m = _frame(
            _measurement(record="300", pchembl=8.0),
            _measurement(record="42", pchembl=8.0),
        )
        assert select_per_pair(m).iloc[0]["affinity_record_id"] == "42"

    def test_a_tie_across_sources_goes_to_chembl(self) -> None:
        m = _frame(
            _measurement(record="9", source="pdsp", assay=None, assay_type=None, pchembl=8.0),
            _measurement(record="9", source="chembl", pchembl=8.0),
        )
        kept = select_per_pair(m)
        assert kept.iloc[0]["affinity_source"] == "chembl"

    def test_the_result_does_not_depend_on_the_order_of_the_measurements(self) -> None:
        rows = [
            _measurement(record=str(i), pchembl=p)
            for i, p in enumerate([7.0, 5.5, 9.1, 6.25, 8.0], start=1)
        ]
        first = select_per_pair(_frame(*rows))
        rng = np.random.default_rng(20261203)
        for _ in range(5):
            shuffled = _frame(*rows).sample(frac=1.0, random_state=rng.integers(1 << 30))
            later = select_per_pair(shuffled.reset_index(drop=True))
            pd.testing.assert_frame_equal(
                first.sort_index(axis=1), later.sort_index(axis=1),
            )

    def test_a_censored_measurement_does_not_enter_the_median(self) -> None:
        m = _frame(
            _measurement(record="1", pchembl=6.0),
            _measurement(record="2", source="pdsp", assay=None, assay_type=None,
                         relation="<", atype="Ki", pchembl=None),
        )
        kept = select_per_pair(m)
        assert kept.iloc[0]["pchembl_value"] == 6.0
        assert kept.iloc[0]["affinity_n"] == 1
        assert kept.iloc[0]["affinity_relation"] == "="

    def test_a_pair_whose_only_measurement_is_a_bound_keeps_no_value(self) -> None:
        m = _frame(
            _measurement(record="5", source="pdsp", assay=None, assay_type=None,
                         relation="<", pchembl=None),
        )
        kept = select_per_pair(m)
        assert len(kept) == 1
        assert pd.isna(kept.iloc[0]["pchembl_value"])
        assert kept.iloc[0]["affinity_relation"] == "<"
        assert kept.iloc[0]["affinity_record_id"] == "5"
        assert kept.iloc[0]["affinity_n"] == 0

    def test_pairs_are_reduced_independently(self) -> None:
        m = _frame(
            _measurement(drug="CHEMBL1", gene="HTR2A", record="1", pchembl=5.0),
            _measurement(drug="CHEMBL1", gene="HTR2A", record="2", pchembl=9.0),
            _measurement(drug="CHEMBL1", gene="DRD2", record="3", pchembl=7.0),
            _measurement(drug="CHEMBL2", gene="HTR2A", record="4", pchembl=8.0),
        )
        kept = select_per_pair(m).set_index(["drug_chembl_id", "gene_symbol"])
        assert kept.loc[("CHEMBL1", "HTR2A"), "pchembl_value"] == 5.0
        assert kept.loc[("CHEMBL1", "DRD2"), "pchembl_value"] == 7.0
        assert kept.loc[("CHEMBL2", "HTR2A"), "pchembl_value"] == 8.0


class TestTheCountAndSpreadDescribeTheKeptTier:
    """What the value is the median of, not what the pair holds in total.

    A pair with one Ki and ten IC50 values would otherwise report eleven
    measurements beside a single Ki, and a spread made mostly of the offset
    between the two types.
    """

    def test_measurements_of_a_lower_tier_are_not_counted(self) -> None:
        m = _frame(
            _measurement(record="1", atype="Ki", pchembl=8.0),
            _measurement(record="2", atype="IC50", pchembl=5.0),
            _measurement(record="3", atype="IC50", pchembl=6.0),
            _measurement(record="4", atype="IC50", pchembl=9.0),
        )
        kept = select_per_pair(m)
        assert kept.iloc[0]["pchembl_value"] == 8.0
        assert kept.iloc[0]["affinity_n"] == 1
        assert kept.iloc[0]["affinity_spread"] == pytest.approx(0.0)

    def test_the_spread_is_over_the_kept_tier_only(self) -> None:
        m = _frame(
            _measurement(record="1", atype="Ki", pchembl=7.0),
            _measurement(record="2", atype="Ki", pchembl=8.0),
            _measurement(record="3", atype="IC50", pchembl=4.0),
            _measurement(record="4", atype="IC50", pchembl=10.0),
        )
        kept = select_per_pair(m)
        assert kept.iloc[0]["pchembl_value"] == 7.0
        assert kept.iloc[0]["affinity_n"] == 2
        assert kept.iloc[0]["affinity_spread"] == pytest.approx(1.0)

    def test_the_spread_recovers_the_stronger_of_two(self) -> None:
        """The docstring's claim, as a test: the even-count cost is undoable."""
        m = _frame(
            _measurement(record="1", atype="Ki", pchembl=6.4),
            _measurement(record="2", atype="Ki", pchembl=7.9),
        )
        row = select_per_pair(m).iloc[0]
        assert row["pchembl_value"] == pytest.approx(6.4)
        assert row["pchembl_value"] + row["affinity_spread"] == pytest.approx(7.9)


class TestProvenanceAndAbsence:
    """Every value says where it came from, every absence says why (051)."""

    def test_a_value_carries_its_source_record_relation_and_assay(self) -> None:
        out = annotate_with_affinity(
            _pair_table(), _frame(_measurement(record="123", assay="456", assay_type="B"))
        )
        row = out.iloc[0]
        assert row["affinity_source"] == "chembl"
        assert row["affinity_record_id"] == "123"
        assert row["affinity_assay_id"] == "456"
        assert row["affinity_assay_type"] == "B"
        assert row["affinity_relation"] == "="
        assert row["affinity_route"] == "single_protein"
        assert pd.isna(row["affinity_missing_reason"])

    def test_no_value_is_written_without_provenance(self) -> None:
        table = pd.concat([
            _pair_table(),
            _pair_table(gene_symbol="DRD2", source="dgidb", mechanism_of_action=None),
            _pair_table(gene_symbol="DRD3", source="pdsp"),
        ], ignore_index=True)
        measurements = _frame(
            _measurement(gene="HTR2A", record="1", pchembl=8.0),
            _measurement(gene="DRD3", source="pdsp", record="2", assay=None,
                         assay_type=None, relation="<", pchembl=None),
        )
        out = annotate_with_affinity(table, measurements)
        valued = out[out["pchembl_value"].notna()]
        assert len(valued) == 1
        assert valued["affinity_source"].notna().all()
        assert valued["affinity_record_id"].notna().all()
        assert valued["affinity_relation"].notna().all()

    def test_every_absence_has_a_reason_from_the_closed_list(self) -> None:
        table = pd.concat([
            _pair_table(gene_symbol="DRD2", source="dgidb", mechanism_of_action=None),
            _pair_table(gene_symbol="DRD3", source="pdsp"),
            _pair_table(gene_symbol="HTR2A", source="chembl"),
        ], ignore_index=True)
        measurements = _frame(
            _measurement(gene="DRD3", source="pdsp", record="2", assay=None,
                         assay_type=None, relation="<", pchembl=None),
        )
        out = annotate_with_affinity(table, measurements)
        blank = out[out["pchembl_value"].isna()]
        assert len(blank) == 3
        assert set(blank["affinity_missing_reason"]) <= set(MISSING_REASONS)
        by_gene = blank.set_index("gene_symbol")["affinity_missing_reason"]
        assert by_gene["DRD2"] == "source_without_affinity"
        assert by_gene["DRD3"] == "censored_only"
        assert by_gene["HTR2A"] == "mechanism_without_measurement"

    def test_a_pair_with_no_mechanism_and_no_measurement_says_so(self) -> None:
        out = annotate_with_affinity(
            _pair_table(mechanism_of_action=None), _frame()
        )
        assert out.iloc[0]["affinity_missing_reason"] == "no_measurement"

    def test_a_pair_is_not_given_a_value_from_a_source_it_does_not_rest_on(self) -> None:
        """Choosing between a pair's measurements, not adding affinity to pairs."""
        out = annotate_with_affinity(
            _pair_table(source="dgidb", mechanism_of_action=None),
            _frame(_measurement(record="1", pchembl=9.0)),
        )
        assert pd.isna(out.iloc[0]["pchembl_value"])
        assert out.iloc[0]["affinity_missing_reason"] == "source_without_affinity"

    def test_a_merged_pair_may_use_either_source(self) -> None:
        out = annotate_with_affinity(
            _pair_table(source="chembl,pdsp"),
            _frame(
                _measurement(record="1", pchembl=9.0),
                _measurement(source="pdsp", record="2", assay=None,
                             assay_type=None, pchembl=5.0),
            ),
        )
        row = out.iloc[0]
        assert row["affinity_n"] == 2
        assert row["pchembl_value"] == 5.0
        assert row["affinity_source"] == "pdsp"

    def test_no_row_is_added_or_removed_and_no_other_column_changes(self) -> None:
        table = _pair_table(pchembl_value=9.9, affinity_type="Kd")
        out = annotate_with_affinity(table, _frame(_measurement(record="1", pchembl=6.0)))
        assert len(out) == len(table)
        for col in ("drug_name", "drug_chembl_id", "gene_symbol",
                    "interaction_type", "max_phase", "source", "confidence",
                    "mechanism_of_action"):
            assert out.iloc[0][col] == table.iloc[0][col]
        assert out.iloc[0]["pchembl_value"] == 6.0

    def test_the_columns_survive_the_schema(self) -> None:
        out = _finalize_schema(
            annotate_with_affinity(_pair_table(), _frame(_measurement(record="1")))
        )
        for col in PROVENANCE_COLUMNS:
            assert col in out.columns
        assert out.iloc[0]["affinity_record_id"] == "1"


def _affinity_db(tmp_path: Path) -> Path:
    """A ChEMBL-shaped database with the fields provenance needs."""
    db = tmp_path / "affinity.db"
    conn = sqlite3.connect(str(db))
    conn.executescript("""
        CREATE TABLE molecule_dictionary (molregno INTEGER, chembl_id TEXT,
                                          pref_name TEXT, max_phase INTEGER);
        CREATE TABLE target_dictionary (tid INTEGER, target_type TEXT, organism TEXT);
        CREATE TABLE target_components (tid INTEGER, component_id INTEGER);
        CREATE TABLE component_sequences (component_id INTEGER, accession TEXT);
        CREATE TABLE assays (assay_id INTEGER, tid INTEGER, assay_type TEXT);
        CREATE TABLE activities (
            activity_id INTEGER, assay_id INTEGER, molregno INTEGER,
            standard_type TEXT, standard_value REAL, standard_units TEXT,
            standard_relation TEXT, pchembl_value REAL,
            data_validity_comment TEXT
        );
    """)
    c = conn.cursor()
    c.execute("INSERT INTO target_dictionary VALUES (1, 'SINGLE PROTEIN', 'Homo sapiens')")
    c.execute("INSERT INTO target_components VALUES (1, 100)")
    c.execute("INSERT INTO component_sequences VALUES (100, 'P28223')")
    c.execute("INSERT INTO assays VALUES (11, 1, 'B')")
    c.execute("INSERT INTO assays VALUES (12, 1, 'A')")
    c.execute("INSERT INTO molecule_dictionary VALUES (10, 'CHEMBL10', 'drug_A', 4)")
    c.execute("INSERT INTO molecule_dictionary VALUES (20, 'CHEMBL20', 'drug_A salt', 4)")
    rows = [
        # (activity_id, assay_id, molregno, type, value, units, relation, pchembl)
        (1, 11, 10, "Ki", 10.0, "nM", "=", 8.0),
        (2, 11, 10, "Ki", 1000.0, "nM", "=", 6.0),
        (3, 12, 10, "IC50", 1.0, "nM", "=", 9.0),
        # the salt's own measurement, which belongs to the parent's pair
        (4, 11, 20, "Ki", 100.0, "nM", "=", 7.0),
        # excluded: no pChEMBL (ChEMBL assigns none to a censored activity)
        (5, 11, 10, "Ki", 10000.0, "nM", ">", None),
        # excluded: flagged by curation
        (6, 11, 10, "Ki", 5.0, "nM", "=", 8.3),
    ]
    for r in rows:
        comment = "Outside typical range" if r[0] == 6 else None
        c.execute(
            "INSERT INTO activities VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", r + (comment,)
        )
    conn.commit()
    conn.close()
    return db


class TestMeasurementsFromChembl:
    def test_the_measurements_carry_their_activity_assay_and_type(self, tmp_path: Path) -> None:
        m = load_affinity_measurements(_affinity_db(tmp_path), _Converter())
        assert set(m.columns) == set(MEASUREMENT_COLUMNS)
        assert sorted(m["affinity_record_id"]) == ["1", "2", "3", "4"]
        assert set(m["gene_symbol"]) == {"HTR2A"}
        by_id = m.set_index("affinity_record_id")
        assert by_id.loc["1", "affinity_assay_id"] == "11"
        assert by_id.loc["1", "affinity_assay_type"] == "B"
        assert by_id.loc["3", "affinity_assay_type"] == "A"
        assert (m["affinity_relation"] == "=").all()

    def test_the_parent_map_is_applied_so_a_salt_measures_its_parent(self, tmp_path: Path) -> None:
        m = load_affinity_measurements(
            _affinity_db(tmp_path), _Converter(),
            parent_map={"CHEMBL20": "CHEMBL10", "CHEMBL10": "CHEMBL10"},
        )
        assert set(m["drug_chembl_id"]) == {"CHEMBL10"}
        kept = select_per_pair(m)
        # Ki 8.0, 6.0 and the salt's 7.0; the IC50 is a lower tier.
        assert kept.iloc[0]["pchembl_value"] == 7.0
        assert kept.iloc[0]["affinity_record_id"] == "4"
        # Three Ki values, so three: the count is of the tier the value came
        # from, and the IC50 is not one of the values it is the median of.
        assert kept.iloc[0]["affinity_n"] == 3

    def test_a_kept_value_is_the_pchembl_of_the_activity_it_names(self, tmp_path: Path) -> None:
        db = _affinity_db(tmp_path)
        m = load_affinity_measurements(db, _Converter())
        kept = select_per_pair(m)
        conn = sqlite3.connect(str(db))
        try:
            for _, row in kept.iterrows():
                found = conn.execute(
                    "SELECT pchembl_value, standard_type, standard_units "
                    "FROM activities WHERE activity_id = ?",
                    (int(row["affinity_record_id"]),),
                ).fetchone()
                assert found is not None
                assert found[0] == pytest.approx(row["pchembl_value"])
                assert found[1] == row["affinity_type"]
                assert found[2] == row["affinity_unit"]
        finally:
            conn.close()

    def test_the_potency_floor_applies_to_each_measurement(self, tmp_path: Path) -> None:
        m = load_affinity_measurements(
            _affinity_db(tmp_path), _Converter(), min_pchembl=7.5,
        )
        assert sorted(m["affinity_record_id"]) == ["1", "3"]
        assert (m["pchembl_value"] >= 7.5).all()

    def test_the_measurement_query_admits_the_same_rows_as_the_pair_query(self) -> None:
        """The two queries must not drift apart: one is the other's detail."""
        from repogen.data.drug_affinity import _QUERY_MEASUREMENTS

        def conditions(sql: str) -> str:
            body = sql.split("WHERE", 1)[1].split("ORDER BY", 1)[0]
            return re.sub(r"\s+", " ", body).strip()

        assert conditions(_QUERY_MEASUREMENTS) == conditions(_CHEMBL_QUERY_AFFINITIES)


class TestThroughTheLoader:
    """The step as the pipeline runs it, over merged sources."""

    @staticmethod
    def _sources() -> dict[str, pd.DataFrame]:
        chembl = pd.DataFrame({
            "drug_name": ["drug A", "drug A"],
            "drug_chembl_id": ["CHEMBL1", "CHEMBL1"],
            "gene_symbol": ["HTR2A", "DRD2"],
            "interaction_type": ["antagonist", "antagonist"],
            "mechanism_of_action": ["5-HT2A antagonist", "D2 antagonist"],
            "max_phase": [4, 4],
            "source": ["chembl", "chembl"],
            "confidence": ["high", "high"],
            "pchembl_value": [9.0, 8.0],
            "affinity_value": [1.0, 10.0],
            "affinity_type": ["Ki", "Ki"],
            "affinity_unit": ["nM", "nM"],
        })
        dgidb = pd.DataFrame({
            "drug_name": ["drug A"],
            "drug_chembl_id": ["CHEMBL1"],
            "gene_symbol": ["DRD3"],
            "interaction_type": ["antagonist"],
            "max_phase": [0],
            "source": ["dgidb"],
            "confidence": ["low"],
        })
        return {"chembl": chembl, "dgidb": dgidb}

    @staticmethod
    def _measurements() -> pd.DataFrame:
        return _frame(
            _measurement(gene="HTR2A", record="1", pchembl=9.0),
            _measurement(gene="HTR2A", record="2", pchembl=5.0),
            _measurement(gene="DRD2", record="3", pchembl=8.0),
            _measurement(gene="DRD3", record="4", pchembl=7.0),
        )

    def test_the_merged_table_reports_the_rule_not_the_surviving_row(self) -> None:
        out = merge_sources(
            self._sources(), affinity_measurements=self._measurements(),
        ).set_index("gene_symbol")
        # HTR2A had 9.0 from the row; the pair's two measurements give 5.0.
        assert out.loc["HTR2A", "pchembl_value"] == 5.0
        assert out.loc["HTR2A", "affinity_record_id"] == "2"
        # DRD3 is DGIdb's; its ChEMBL measurement is not the pair's evidence.
        assert pd.isna(out.loc["DRD3", "pchembl_value"])
        assert out.loc["DRD3", "affinity_missing_reason"] == "source_without_affinity"

    def test_the_whole_table_is_the_same_when_the_input_is_shuffled(self) -> None:
        """Criterion A6: no value may depend on the order the rows arrive in."""
        measurements = self._measurements()
        first = merge_sources(
            self._sources(), affinity_measurements=measurements,
        ).set_index(["drug_chembl_id", "gene_symbol"]).sort_index()
        for seed in (1, 2, 3, 4, 5):
            frames = {
                name: df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
                for name, df in self._sources().items()
            }
            later = merge_sources(
                frames,
                affinity_measurements=measurements.sample(
                    frac=1.0, random_state=seed + 100
                ).reset_index(drop=True),
            ).set_index(["drug_chembl_id", "gene_symbol"]).sort_index()
            pd.testing.assert_frame_equal(first, later)

    def test_a_pdsp_value_names_the_row_of_the_file_it_came_from(
        self, tmp_path: Path
    ) -> None:
        csv = tmp_path / "pdsp.csv"
        csv.write_text(
            "Number,Drug Name,Target,ki,ki Note,species\n"
            "5001,drug B,5-HT2A,10,,HUMAN\n"
            "5002,drug B,5-HT2A,1000,,HUMAN\n"
            "5003,drug B,D2,250,<,HUMAN\n",
            encoding="utf-8",
        )
        rows = load_pdsp(csv)
        assert set(rows["_pdsp_number"]) == {"5001", "5002", "5003"}
        out = merge_sources({"pdsp": rows}).set_index("gene_symbol")
        # Two exact Ki values, 10 nM and 1000 nM: the weaker is kept.
        assert out.loc["HTR2A", "pchembl_value"] == pytest.approx(6.0)
        assert out.loc["HTR2A", "affinity_record_id"] == "5002"
        assert out.loc["HTR2A", "affinity_source"] == "pdsp"
        assert out.loc["HTR2A", "affinity_n"] == 2
        assert pd.isna(out.loc["HTR2A", "affinity_assay_id"])
        # The bound keeps its pair and names itself, without a value.
        assert pd.isna(out.loc["DRD2", "pchembl_value"])
        assert out.loc["DRD2", "affinity_relation"] == "<"
        assert out.loc["DRD2", "affinity_record_id"] == "5003"
        assert out.loc["DRD2", "affinity_missing_reason"] == "censored_only"

    def test_an_export_without_a_row_number_falls_back_to_the_position(
        self, tmp_path: Path
    ) -> None:
        csv = tmp_path / "pdsp_nonum.csv"
        csv.write_text(
            "Drug Name,Target,ki,species\n"
            "drug B,5-HT2A,10,HUMAN\n",
            encoding="utf-8",
        )
        rows = load_pdsp(csv)
        assert rows["_pdsp_number"].iloc[0] == "row:0"

    def test_a_duplicated_row_number_is_not_used_as_an_identifier(
        self, tmp_path: Path
    ) -> None:
        csv = tmp_path / "pdsp_dup.csv"
        csv.write_text(
            "Number,Drug Name,Target,ki,species\n"
            "7,drug B,5-HT2A,10,HUMAN\n"
            "7,drug B,D2,20,HUMAN\n",
            encoding="utf-8",
        )
        rows = load_pdsp(csv)
        assert sorted(rows["_pdsp_number"]) == ["row:0", "row:1"]

    def test_the_transient_columns_never_reach_the_table(self) -> None:
        csv_rows = pd.DataFrame({
            "drug_name": ["drug B"],
            "drug_chembl_id": ["PDSP_DRUG-B"],
            "gene_symbol": ["HTR2A"],
            "interaction_type": ["other"],
            "max_phase": [0],
            "source": ["pdsp"],
            "confidence": ["high"],
            "pchembl_value": [8.0],
            "affinity_value": [10.0],
            "affinity_type": ["Ki"],
            "affinity_unit": ["nM"],
            "_pdsp_number": ["1"],
            "_pdsp_relation": ["="],
        })
        out = merge_sources({"pdsp": csv_rows})
        assert "_pdsp_number" not in out.columns
        assert "_pdsp_relation" not in out.columns
        assert out.iloc[0]["affinity_record_id"] == "1"


class TestEdges:
    def test_an_empty_table_still_gains_the_columns(self) -> None:
        out = annotate_with_affinity(pd.DataFrame(columns=["drug_chembl_id"]), _frame())
        for col in PROVENANCE_COLUMNS:
            assert col in out.columns

    def test_no_measurements_at_all_leaves_every_pair_without_a_value(self) -> None:
        out = annotate_with_affinity(_pair_table(pchembl_value=8.0), _frame())
        assert pd.isna(out.iloc[0]["pchembl_value"])
        assert out.iloc[0]["affinity_missing_reason"] == "mechanism_without_measurement"

    def test_an_unknown_measurement_type_is_ranked_last_not_dropped(self) -> None:
        m = _frame(
            _measurement(record="1", atype="Potency", pchembl=9.0),
            _measurement(record="2", atype="EC50", pchembl=6.0),
        )
        kept = select_per_pair(m)
        assert kept.iloc[0]["affinity_type"] == "EC50"
        # The unknown type is ranked last, so the EC50 is the only
        # measurement in the kept tier.
        assert kept.iloc[0]["affinity_n"] == 1

    def test_measurements_frame_aligns_sources_with_different_columns(self) -> None:
        a = _frame(_measurement(record="1"))
        b = pd.DataFrame([{
            "drug_chembl_id": "CHEMBL2", "gene_symbol": "DRD2",
            "affinity_source": "pdsp", "affinity_record_id": 9,
            "affinity_relation": "=", "affinity_type": "Ki",
            "affinity_value": 10.0, "affinity_unit": "nM", "pchembl_value": 8.0,
        }])
        out = measurements_frame(a, b, None, pd.DataFrame())
        assert list(out.columns) == list(MEASUREMENT_COLUMNS)
        assert len(out) == 2
        assert out["affinity_record_id"].tolist() == ["1", "9"]


class TestTiesAtTheMedian:
    """Which record a tied median names (record 050).

    The value is the measurement at the median position; the record is the
    first measurement holding that value, by source and then identifier.
    Taking the row at the median position instead would name whichever
    record the sort happened to place there.
    """

    def test_three_measurements_tied_at_the_median_name_the_smallest_id(self) -> None:
        m = _frame(
            _measurement(record="500", pchembl=8.0),
            _measurement(record="42", pchembl=8.0),
            _measurement(record="300", pchembl=8.0),
        )
        kept = select_per_pair(m)
        assert kept.iloc[0]["pchembl_value"] == 8.0
        assert kept.iloc[0]["affinity_record_id"] == "42"

    def test_a_tie_at_the_median_prefers_chembl_over_pdsp(self) -> None:
        m = _frame(
            _measurement(record="2", source="chembl", pchembl=8.0),
            _measurement(record="1", source="pdsp", assay=None, assay_type=None,
                         pchembl=8.0),
            _measurement(record="3", source="chembl", pchembl=9.0),
        )
        kept = select_per_pair(m)
        assert kept.iloc[0]["pchembl_value"] == 8.0
        assert kept.iloc[0]["affinity_source"] == "chembl"
        assert kept.iloc[0]["affinity_record_id"] == "2"

    def test_five_measurements_with_a_tied_middle(self) -> None:
        m = _frame(
            _measurement(record="9", pchembl=5.0),
            _measurement(record="8", pchembl=7.0),
            _measurement(record="7", pchembl=7.0),
            _measurement(record="6", pchembl=7.0),
            _measurement(record="5", pchembl=9.0),
        )
        kept = select_per_pair(m)
        assert kept.iloc[0]["pchembl_value"] == 7.0
        assert kept.iloc[0]["affinity_record_id"] == "6"
        assert kept.iloc[0]["affinity_n"] == 5


class TestMergedPairsEndToEnd:
    """A pair two sources both carry, which is where order used to decide."""

    @staticmethod
    def _sources() -> dict[str, pd.DataFrame]:
        common = {
            "drug_name": ["drug A"],
            "drug_chembl_id": ["CHEMBL1"],
            "gene_symbol": ["HTR2A"],
            "max_phase": [4],
        }
        chembl = pd.DataFrame({
            **common,
            "interaction_type": ["antagonist"],
            "mechanism_of_action": ["5-HT2A antagonist"],
            "source": ["chembl"],
            "confidence": ["medium"],
        })
        pdsp = pd.DataFrame({
            **common,
            "interaction_type": ["other"],
            "mechanism_of_action": [None],
            "source": ["pdsp"],
            "confidence": ["high"],
            "pchembl_value": [7.0],
            "affinity_value": [100.0],
            "affinity_type": ["Ki"],
            "affinity_unit": ["nM"],
            "_pdsp_number": ["88"],
            "_pdsp_relation": ["="],
        })
        return {"chembl": chembl, "pdsp": pdsp}

    def test_the_merged_pair_reduces_over_both_sources(self) -> None:
        measurements = _frame(
            _measurement(record="1", pchembl=9.0),
            _measurement(record="2", pchembl=6.0),
        )
        out = merge_sources(self._sources(), affinity_measurements=measurements)
        assert len(out) == 1
        row = out.iloc[0]
        # Three exact measurements: ChEMBL 9.0 and 6.0, PDSP 7.0.
        assert row["affinity_n"] == 3
        assert row["pchembl_value"] == 7.0
        assert row["affinity_source"] == "pdsp"
        assert row["affinity_record_id"] == "88"
        assert row["affinity_spread"] == pytest.approx(3.0)

    def test_a_merged_pair_is_the_same_whichever_source_arrives_first(self) -> None:
        measurements = _frame(
            _measurement(record="1", pchembl=9.0),
            _measurement(record="2", pchembl=6.0),
        )
        frames = self._sources()
        first = merge_sources(dict(frames), affinity_measurements=measurements)
        swapped = merge_sources(
            {"pdsp": frames["pdsp"], "chembl": frames["chembl"]},
            affinity_measurements=measurements.iloc[::-1].reset_index(drop=True),
        )
        pd.testing.assert_frame_equal(
            first.sort_index(axis=1), swapped.sort_index(axis=1),
        )


class TestTheCountIsNeverBlank:
    def test_a_pair_with_no_measurement_counts_zero_not_nothing(self) -> None:
        out = annotate_with_affinity(_pair_table(), _frame())
        assert out.iloc[0]["affinity_n"] == 0

    def test_every_pair_has_a_count(self) -> None:
        table = pd.concat([
            _pair_table(),
            _pair_table(gene_symbol="DRD2", source="dgidb", mechanism_of_action=None),
        ], ignore_index=True)
        out = annotate_with_affinity(table, _frame(_measurement(record="1")))
        assert out["affinity_n"].notna().all()
