"""The batched and native code paths return what the code they stand in for returns."""

import os
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from repogen import native
from repogen.analysis import atc_enrichment, drug_enrichment, magma_gene, negative_correlation
from repogen.analysis import mendelian_randomisation as mr
from repogen.config.schema import MRConfig

needs_plink = pytest.mark.skipif(shutil.which("plink") is None, reason="PLINK 1.9 not on PATH")


@pytest.fixture(scope="module")
def kernels(tmp_path_factory):
    """Kernels compiled from the current source, whether or not the checkout has a build."""
    if not (os.environ.get("CXX") or any(map(shutil.which, native._COMPILERS))):
        pytest.skip("no C++ compiler")
    target = tmp_path_factory.mktemp("native") / "kernels.so"
    with patch.object(native, "library_path", return_value=target), patch.dict(os.environ, {"REPOGEN_NATIVE": "1"}):
        native.build()
        assert native.load() is not None
        yield
    native.load.cache_clear()


@pytest.fixture
def no_kernels(monkeypatch):
    monkeypatch.setenv("REPOGEN_NATIVE", "0")
    native.load.cache_clear()
    yield
    native.load.cache_clear()


# --- Mendelian randomisation ------------------------------------------------


def _write_panel(prefix: Path, rng: np.random.Generator, n_snps: int = 240, n_samples: int = 181) -> pd.DataFrame:
    """A chromosome-1 PLINK fileset with LD, missing calls and one repeated SNP ID."""
    haplotypes = np.empty((n_snps, 2 * n_samples), dtype=int)
    for i in range(n_snps):
        fresh = rng.random(2 * n_samples) < rng.uniform(0.1, 0.9)
        copied = haplotypes[i - 1] if i % 12 else fresh
        haplotypes[i] = np.where(rng.random(2 * n_samples) < 0.12, fresh, copied)
    copies = haplotypes[:, ::2] + haplotypes[:, 1::2]
    codes = np.array([3, 2, 0])[copies]
    codes[rng.random(codes.shape) < 0.02] = 1
    padded = np.zeros((n_snps, -(-n_samples // 4) * 4), dtype=np.uint8)
    padded[:, :n_samples] = codes
    packed = (padded.reshape(n_snps, -1, 4) << np.array([0, 2, 4, 6], dtype=np.uint8)).sum(axis=2).astype(np.uint8)
    Path(f"{prefix}.bed").write_bytes(b"\x6c\x1b\x01" + packed.tobytes())
    bim = pd.DataFrame({
        "chr": 1, "SNP": [f"rs{i}" for i in range(n_snps)], "cm": 0,
        "pos": 1_000_000 + 9_000 * np.arange(n_snps), "a1": "A", "a2": "G",
    })
    bim.loc[200, "SNP"] = "rs199"
    bim.to_csv(f"{prefix}.bim", sep="\t", header=False, index=False)
    Path(f"{prefix}.fam").write_text("".join(f"F{i} I{i} 0 0 0 -9\n" for i in range(n_samples)))
    return bim


@pytest.fixture
def mr_case(tmp_path):
    rng = np.random.default_rng(11)
    bim = _write_panel(tmp_path / "ref.chr1", rng)
    n = len(bim)
    gwas = pd.DataFrame({
        "SNP": bim["SNP"], "CHR": 1, "POS": bim["pos"], "A1": rng.choice(["A", "G", "T"], n), "A2": "C",
        "BETA": rng.normal(0, 0.05, n), "SE": 0.01, "P": 0.5, "N": 1000, "MAF": 0.3, "FCAS": 0.3, "FCON": 0.31,
        "IN_PANEL": True,
    }).drop_duplicates("SNP")
    gwas.loc[len(gwas)] = {**gwas.iloc[0].to_dict(), "SNP": "rs_not_in_panel", "POS": 999, "IN_PANEL": False}
    rows, genes = [], {}
    for g in range(9):
        picks = np.sort(rng.choice(np.arange(g * 20, g * 20 + 60), 25, replace=False))
        z = rng.normal(0, 1, len(picks)) + 8
        part = pd.DataFrame({
            "SNP": bim["SNP"].iloc[picks].to_numpy(), "gene": f"G{g}", "chr": 1, "pos": bim["pos"].iloc[picks].to_numpy(),
            "a1": gwas.set_index("SNP")["A1"].reindex(bim["SNP"].iloc[picks]).to_numpy(), "a2": "C",
            "beta": z * 0.02, "se": 0.02, "pval": 1e-12, "n": 500, "eaf": 0.3,
        })
        part.loc[part.index[:3], "a1"] = "C"
        part.loc[part.index[3], "SNP"] = f"rs_renamed_{g}"
        rows.append(part)
        genes[f"G{g}"] = {"chr": 1, "start": int(part["pos"].iloc[5]), "symbol": f"S{g}"}
    rows.append(rows[0].iloc[[5]].assign(gene="one_snp"))
    rows.append(rows[0].iloc[[5]].assign(gene="one_snp_outside_panel", SNP="rs_not_in_panel"))
    rows.append(rows[0].iloc[[5]].assign(gene="weak", pval=0.5))
    rows.append(rows[0].iloc[5:9].assign(gene="no_id", SNP=[None, "rs1", "rs2", "rs3"]))
    rows.append(rows[0].iloc[5:9].assign(gene="other_chromosome", chr=2))
    for g in ("one_snp", "one_snp_outside_panel", "weak", "no_id"):
        genes[g] = {"chr": 1, "start": genes["G0"]["start"], "symbol": g}
    genes["other_chromosome"] = {"chr": 2, "start": genes["G0"]["start"], "symbol": "x"}
    return SimpleNamespace(
        eqtl=pd.concat(rows, ignore_index=True), gwas=gwas.reset_index(drop=True), genes=genes, bfile=tmp_path / "ref",
        config=MRConfig(clump_r2=0.1, cis_window_kb=1000),
    )


def _sets(case):
    return mr._build_instrument_sets(
        case.eqtl, case.genes, case.gwas, case.config, case.bfile, mr._GwasJoinIndex(case.gwas), True, threads=2,
    )


@needs_plink
def test_batched_instruments_equal_plink_gene_by_gene(kernels, mr_case):
    sets = _sets(mr_case)
    plink, lookup = Path(shutil.which("plink")), mr._GwasJoinIndex(mr_case.gwas)
    compared = 0
    for gene, info in mr_case.genes.items():
        if gene not in sets:
            continue
        chosen, counts = sets[gene]
        candidates = mr.select_instruments(
            mr_case.eqtl, gene, mr_case.config.cis_window_kb, info["start"], info["chr"],
            mr_case.config.instrument_pval, mr_case.config.f_stat_threshold,
        )
        if candidates.empty:
            assert chosen.empty
            continue
        expected, expected_counts = mr._build_instrument_set(
            candidates, mr_case.gwas, mr_case.config, mr_case.bfile, plink, gene_chr=1, lookup=lookup,
        )
        assert chosen.empty == expected.empty
        if not expected.empty:
            pd.testing.assert_frame_equal(chosen, expected, check_exact=True)
            assert list(counts.items()) == list(expected_counts.items())
        compared += len(expected) > 1
    assert compared >= 5
    assert {"one_snp", "one_snp_outside_panel", "weak"} <= set(sets)


def test_genes_the_batch_cannot_match_are_left_to_plink(kernels, mr_case):
    sets = _sets(mr_case)
    assert "no_id" not in sets and "other_chromosome" not in sets
    with_repeated_id = set(mr_case.eqtl.loc[mr_case.eqtl["SNP"] == "rs199", "gene"])
    assert with_repeated_id and not with_repeated_id & set(sets)


def test_panel_with_relatives_is_left_to_plink(kernels, mr_case):
    fam = Path(f"{mr_case.bfile}.chr1.fam")
    fam.write_text(fam.read_text().replace("F3 I3 0 0", "F3 I3 I1 I2"))
    assert _sets(mr_case) == {}


def test_no_batch_without_kernels(no_kernels, mr_case):
    assert _sets(mr_case) == {}


def test_eqtl_chunks_come_back_unchanged_from_the_copy(tmp_path):
    path = tmp_path / "eqtl.tsv.gz"
    frame = pd.DataFrame({"gene": ["g1", "g2", "g1", None, "g3"], "p": [0.1, 1e-300, np.nan, 1 / 3, 1.0], "n": [1, 2, None, 4, 5]})
    frame.to_csv(path, sep="\t", index=False)
    options = {"dtype": {"gene": str, "p": float, "n": "Int64"}, "usecols": ["gene", "p", "n"]}
    cache = tmp_path / ".repogen_cache" / "eqtl.tsv.gz.parquet"

    def read(**kw):
        return [c.reset_index(drop=True) for c in mr._eqtl_chunks(path, 2, **kw, **options)]

    first = read()
    assert cache.exists() and [len(c) for c in first] == [2, 2, 1]
    with patch.object(mr.pd, "read_csv", wraps=pd.read_csv) as read_csv:
        for a, b in zip(first, read(), strict=True):
            pd.testing.assert_frame_equal(a, b, check_exact=True)
        only = pd.concat(read(genes=("gene", {"g1"})))
        assert only["gene"].tolist() == ["g1", "g1"]
        assert all(call.kwargs.get("nrows") == 0 for call in read_csv.call_args_list), "copy not used"

    options["dtype"]["n"] = float
    assert read()[0]["n"].dtype == float
    options["usecols"] = lambda c: c != "n"
    assert list(read()[0]) == ["gene", "p"]

    frame.head(1).to_csv(path, sep="\t", index=False)
    assert sum(map(len, read())) == 1


def test_eqtl_copy_is_not_kept_from_a_partial_read(tmp_path):
    path = tmp_path / "eqtl.tsv"
    pd.DataFrame({"gene": list("abcd")}).to_csv(path, sep="\t", index=False)
    reader = mr._eqtl_chunks(path, 2, dtype={"gene": str})
    next(reader)
    reader.close()
    assert list((tmp_path / ".repogen_cache").iterdir()) == []


def test_eqtl_table_is_read_when_the_copy_cannot_be_finished(tmp_path):
    path = tmp_path / "eqtl.tsv"
    pd.DataFrame({"gene": list("abc")}).to_csv(path, sep="\t", index=False)
    with patch.object(mr.os, "replace", side_effect=OSError("disk full")):
        chunks = list(mr._eqtl_chunks(path, 2, dtype={"gene": str}))
    assert pd.concat(chunks)["gene"].tolist() == list("abc")
    assert list((tmp_path / ".repogen_cache").iterdir()) == []


# --- Negative correlation ---------------------------------------------------


@pytest.fixture
def nc_case():
    rng = np.random.default_rng(3)
    genes = rng.choice(5000, 400, replace=False)
    drugs = {f"D{i}": dict(zip(genes.tolist(), rng.normal(size=400).round(1 if i == 2 else 6))) for i in range(6)}
    drugs["D5"] = dict.fromkeys(genes.tolist(), 0.0)
    tissues = {
        f"T{n}": dict(zip(rng.choice(genes, n, replace=False).tolist(), rng.normal(size=n))) for n in (300, 120, 20)
    }
    sigs = pd.DataFrame([
        {"tissue": t, "gene_entrez_id": g, "gene_symbol": f"S{g}", "zscore": z} for t, d in tissues.items() for g, z in d.items()
    ])
    meta = pd.DataFrame({"drug_name": list(drugs)}, index=list(drugs))
    return tissues, drugs, meta, sigs


def _correlate(case, **kw):
    rows, skipped = negative_correlation._run_correlation_loop(
        *case, {"by_inchikey": {}, "by_chembl_id": {}}, min_overlap=50, xsum_top_n=150, xsum_permutations=0, **kw,
    )
    return pd.DataFrame(rows), skipped


@pytest.mark.filterwarnings("ignore:An input array is constant")
def test_native_correlation_equals_pair_by_pair(kernels, nc_case):
    fast, fast_skipped = _correlate(nc_case, threads=2)
    with patch.object(negative_correlation, "_native_pair_stats", return_value=None):
        slow, slow_skipped = _correlate(nc_case)
    assert fast_skipped == slow_skipped == {"n_drugs_skipped_low_overlap": 6}
    pd.testing.assert_frame_equal(fast, slow, rtol=1e-10, atol=1e-13)


def test_drugs_with_different_genes_go_pair_by_pair(kernels, nc_case):
    tissues, drugs, _, _ = nc_case
    assert negative_correlation._native_pair_stats(tissues, drugs, 50, 150, 1) is not None
    drugs["D1"].popitem()
    assert negative_correlation._native_pair_stats(tissues, drugs, 50, 150, 1) is None


@pytest.mark.filterwarnings("ignore:An input array is constant")
def test_calibration_equals_pair_by_pair(nc_case):
    tissues, drugs, _, _ = nc_case
    observed = pd.DataFrame({"tissue": "T300", "spearman_pvalue": [0.1, 0.5, 0.9]})
    args = (tissues, drugs, observed, 4, 42, 50)
    fast = negative_correlation._run_calibration(*args)
    with patch.object(negative_correlation, "_drug_matrix", return_value=None):
        slow = negative_correlation._run_calibration(*args)
    assert fast["n_tests_global_null_pool"] == slow["n_tests_global_null_pool"] == 2 * 4 * 5
    assert fast["lambda_gc_empirical"] == pytest.approx(slow["lambda_gc_empirical"], rel=1e-9)


# --- Enrichment -------------------------------------------------------------


@pytest.mark.parametrize("decimals", [12, 1], ids=["exact", "ties"])
def test_wilcoxon_equals_scipy(decimals):
    rng = np.random.default_rng(1)
    z, genes = rng.normal(size=300).round(decimals), np.arange(300)
    strongest = np.argsort(-z)
    sets = {f"r{s}": rng.choice(genes, s, replace=False).tolist() for s in (2, 5, 8, 9, 40, 295)}
    sets |= {f"top{s}": genes[strongest[:s]].tolist() for s in (3, 8)}
    got = drug_enrichment.compute_wilcoxon_auc(pd.Series(z), sets, pd.Series(genes)).set_index("drug_chembl_id")
    for name, members in sets.items():
        inside = np.isin(genes, members)
        expected = stats.mannwhitneyu(z[inside], z[~inside], alternative="greater")
        assert got.loc[name, "wilcoxon_p"] == pytest.approx(expected.pvalue, rel=1e-9)
        assert got.loc[name, "wilcoxon_auc"] == expected.statistic / (inside.sum() * (~inside).sum())


def test_batched_gls_t_statistics_equal_one_by_one():
    rng = np.random.default_rng(2)
    n = 80
    loadings = rng.normal(size=(n, 5))
    precision = np.linalg.inv(loadings @ loadings.T * 0.1 + np.eye(n))
    y, n_genes = rng.normal(size=n), rng.integers(0, 50, n)
    members = np.stack([rng.choice(n, 6, replace=False) for _ in range(20)])
    expected = []
    for row in members:
        indicator = np.zeros(n)
        indicator[row] = 1.0
        expected.append(atc_enrichment.run_gls_regression(y, indicator, n_genes, precision)["t_stat"])
    assert atc_enrichment._ClassTStats(y, n_genes, precision)(members) == pytest.approx(expected, rel=1e-9)


# --- MAGMA by chromosome ----------------------------------------------------


@pytest.fixture
def magma_case(tmp_path):
    annot = tmp_path / "g.genes.annot"
    annot.write_text("# window_up = 35000\n10\t1:5:9\trs1\n20\t2:5:9\trs2\n30\tX:5:9\trs3\n")
    for chrom in (1, 2, 23):
        for ext in ("bed", "bim", "fam"):
            (tmp_path / f"ref.chr{chrom}.{ext}").touch()
    out = tmp_path / "out"
    out.mkdir()
    return SimpleNamespace(annot=annot, bfile=tmp_path / "ref", prefix=out / "study")


def _fake_magma(failing: dict[str, str], calls: list[list[str]]):
    """MAGMA that writes each run's chromosome, and fails with a message on some."""
    def run(cmd, **_):
        calls.append(cmd)
        prefix = cmd[cmd.index("--out") + 1]
        if "--batch" in cmd:
            chrom = cmd[cmd.index("--batch") + 1]
            if chrom in failing:
                return subprocess.CompletedProcess(cmd, 2, failing[chrom], "")
            prefix, text = f"{prefix}.batch{chrom}_chr", chrom
        elif "--merge" in cmd:
            if "merge" in failing:
                return subprocess.CompletedProcess(cmd, 1, failing["merge"], "")
            merged = Path(cmd[cmd.index("--merge") + 1])
            text = "+".join(sorted(p.read_text() for p in merged.parent.glob("*.genes.out")))
        else:
            text = "whole genome"
        for ext in ("out", "raw"):
            Path(f"{prefix}.genes.{ext}").write_text(text)
        return subprocess.CompletedProcess(cmd, 0, "", "")
    return run


def _gene_analysis(case, failing=None, **kw):
    calls: list[list[str]] = []
    with patch.object(magma_gene.subprocess, "run", side_effect=_fake_magma(failing or {}, calls)), \
            patch.object(mr, "_detect_plink_binary", return_value=Path("plink")):
        out, _ = magma_gene.run_magma_gene_analysis(
            Path("magma"), case.bfile, Path("pval.txt"), case.annot, case.prefix, sample_size=10, **kw,
        )
    assert not list(case.prefix.parent.glob("magma_batches_*"))
    return out.read_text(), calls


def test_magma_runs_each_chromosome_and_merges(magma_case):
    text, calls = _gene_analysis(magma_case, n_workers=3)
    assert text == "1+2+23"
    assert len(calls) == 4


def test_magma_skips_a_chromosome_without_gwas_snps(magma_case):
    message = {"23": f"ERROR - reading p-value file: {magma_gene._MAGMA_NO_SNPS}"}
    assert _gene_analysis(magma_case, message, n_workers=3)[0] == "1+2"
    assert _gene_analysis(magma_case, {**message, "2": message["23"]}, n_workers=3)[0] == "1"


def test_magma_falls_back_to_one_run(magma_case):
    assert _gene_analysis(magma_case, {"2": "out of memory"}, n_workers=3)[0] == "whole genome"
    assert _gene_analysis(magma_case, {"merge": "disk full"}, n_workers=3)[0] == "whole genome"
    assert _gene_analysis(magma_case, n_workers=1)[0] == "whole genome"
    assert _gene_analysis(magma_case, n_workers=3, memory_efficient=True)[0] == "whole genome"
    magma_case.annot.write_text("10\t1:5:9\trs1\n20\tY:5:9\trs2\n")
    assert _gene_analysis(magma_case, n_workers=3)[0] == "whole genome"
