"""Optional C++ kernels for LD clumping and drug-tissue correlation.

Build once per machine type, with any C++17 compiler on PATH (or ``$CXX``)::

    python -m repogen.native

RepoGen runs without them: when no library has been built, or it cannot be
loaded, the callers use their PLINK and Python code and give the same
results more slowly. ``REPOGEN_NATIVE=0`` turns the kernels off, for
comparing the two.
"""

from __future__ import annotations

import ctypes
import functools
import hashlib
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from repogen.utils.logging import setup_logging

logger = setup_logging(__name__)

_SOURCE = Path(__file__).with_name("kernels.cpp")
_COMPILERS = ("c++", "g++", "clang++")


def library_path() -> Path:
    """Where the library for this source and machine lives.

    The name carries a hash of the source, so a library built from an older
    ``kernels.cpp`` is ignored rather than loaded.
    """
    digest = hashlib.sha256(_SOURCE.read_bytes()).hexdigest()[:12]
    return _SOURCE.with_name(f"_kernels-{digest}-{sys.platform}-{platform.machine()}.so")


def build() -> Path:
    """Compile the kernels beside their source and return the library's path."""
    compiler = os.environ.get("CXX") or next(filter(None, map(shutil.which, _COMPILERS)), None)
    if compiler is None:
        raise FileNotFoundError("No C++ compiler found: install g++ or clang++, or set CXX")
    target = library_path()
    tmp = target.with_suffix(f".tmp{os.getpid()}")
    cmd = [compiler, "-std=c++17", "-O3", "-fopenmp", "-shared", "-fPIC"]
    if platform.machine().lower() in ("x86_64", "amd64"):
        # Any x86 CPU since 2009, so one build serves every node of a cluster.
        cmd.append("-march=x86-64-v2")
    try:
        subprocess.run([*cmd, str(_SOURCE), "-o", str(tmp)], check=True, capture_output=True, text=True)
        os.replace(tmp, target)
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"Building the native kernels failed:\n{e.stderr}") from e
    finally:
        tmp.unlink(missing_ok=True)
    load.cache_clear()
    return target


@functools.lru_cache(maxsize=1)
def load() -> ctypes.CDLL | None:
    """The compiled library, or None when callers must use their own code."""
    if os.environ.get("REPOGEN_NATIVE", "1") == "0":
        logger.info("Native kernels turned off by REPOGEN_NATIVE=0")
        return None
    path = library_path()
    if not path.exists():
        logger.info("Native kernels not built; using the slower code. Build them with: python -m repogen.native")
        return None
    try:
        lib = ctypes.CDLL(str(path))
    except OSError as e:
        logger.warning("Native kernels could not be loaded, using the slower code: %s", e)
        return None
    lib.clump_many.restype = lib.spearman_many.restype = None
    return lib


def _ptr(a: np.ndarray) -> ctypes.c_void_p:
    return a.ctypes.data_as(ctypes.c_void_p)


def clump_many(
    bed: np.ndarray, n_samples: int, offsets: np.ndarray, rows: np.ndarray, bp: np.ndarray,
    r2: float, kb: int, threads: int,
) -> np.ndarray:
    """Index SNPs of every gene, by PLINK 1.9's greedy ``--clump``.

    Gene ``g`` owns entries ``offsets[g]:offsets[g + 1]``, strongest first.
    ``rows`` holds each SNP's row in ``bed`` (variant-major, header removed),
    or -1 for a SNP the panel lacks, which is never an index SNP.
    """
    lib = load()
    offsets = np.ascontiguousarray(offsets, dtype=np.int64)
    rows = np.ascontiguousarray(rows, dtype=np.int64)
    bp = np.ascontiguousarray(bp, dtype=np.int32)
    keep = np.zeros(len(rows), dtype=np.uint8)
    lib.clump_many(
        _ptr(bed), ctypes.c_int64((n_samples + 3) // 4), ctypes.c_int32(n_samples),
        _ptr(offsets), ctypes.c_int32(len(offsets) - 1), _ptr(rows), _ptr(bp),
        ctypes.c_double(r2), ctypes.c_int32(kb * 1000), _ptr(keep), ctypes.c_int32(threads),
    )
    return keep.astype(bool)


def spearman_many(
    drug: np.ndarray, disease: np.ndarray, mask: np.ndarray, top_n: int, n_top: int, threads: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Spearman rho, XSum and top genes for every tissue (row) and drug (column).

    ``drug`` is drugs x genes; ``disease`` and ``mask`` (genes the tissue
    has) are tissues x genes, all in one gene order. Returns ``rho``,
    ``xsum``, ``tie`` (True where the XSum cut falls among genes tied on
    absolute drug z, so the value depends on which of them is taken) and
    ``top`` (column indices, strongest first, -1 past the end).
    """
    if not 0 < n_top <= 64:
        raise ValueError(f"n_top must be between 1 and 64, got {n_top}")
    lib = load()
    drug = np.ascontiguousarray(drug, dtype=np.float64)
    disease = np.ascontiguousarray(disease, dtype=np.float64)
    mask = np.ascontiguousarray(mask, dtype=np.uint8)
    (nd, ng), nt = drug.shape, len(disease)
    rho, xsum = np.empty((nt, nd)), np.empty((nt, nd))
    tie = np.empty((nt, nd), dtype=np.uint8)
    top = np.empty((nt, nd, n_top), dtype=np.int32)
    i32 = ctypes.c_int32
    lib.spearman_many(
        _ptr(drug), i32(nd), i32(ng), _ptr(disease), _ptr(mask), i32(nt), i32(top_n), i32(n_top),
        _ptr(rho), _ptr(xsum), _ptr(tie), _ptr(top), i32(threads),
    )
    return rho, xsum, tie.astype(bool), top
