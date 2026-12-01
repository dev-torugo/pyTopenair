"""Pytest fixtures and R openair parity helpers."""

from __future__ import annotations

import io
import json
import shutil
import subprocess
from functools import lru_cache
from typing import Any

import pandas as pd
import pytest


@lru_cache(maxsize=1)
def _has_r_openair() -> bool:
    if shutil.which("Rscript") is None:
        return False
    proc = subprocess.run(
        ["Rscript", "-e", "quit(status = ifelse(requireNamespace('openair', quietly = TRUE), 0L, 1L))"],
        capture_output=True,
        text=True,
    )
    return proc.returncode == 0

_R_JSON_HELPER = r'''
.pyoa_to_json <- function(x) {
  if (is.null(x)) return("null")
  if (is.data.frame(x)) {
    cols <- vapply(names(x), function(nm) {
      paste0('"', gsub('"', '\\"', nm), '":', .pyoa_to_json(x[[nm]]))
    }, character(1))
    return(paste0("{", paste(cols, collapse = ","), "}"))
  }
  if (is.matrix(x)) {
    rows <- vapply(seq_len(nrow(x)), function(i) .pyoa_to_json(as.vector(x[i, ])), character(1))
    return(paste0("[", paste(rows, collapse = ","), "]"))
  }
  if (is.list(x)) {
    nms <- names(x)
    if (is.null(nms)) {
      vals <- vapply(x, .pyoa_to_json, character(1))
      return(paste0("[", paste(vals, collapse = ","), "]"))
    }
    items <- vapply(seq_along(x), function(i) {
      paste0('"', gsub('"', '\\"', nms[i]), '":', .pyoa_to_json(x[[i]]))
    }, character(1))
    return(paste0("{", paste(items, collapse = ","), "}"))
  }
  if (inherits(x, "POSIXt") || inherits(x, "Date")) {
    x <- format(x)
  }
  if (is.factor(x)) {
    x <- as.character(x)
  }
  if (length(x) == 0L) return("[]")
  if (is.logical(x)) {
    vals <- ifelse(is.na(x), "null", ifelse(x, "true", "false"))
  } else if (is.numeric(x)) {
    vals <- ifelse(is.na(x) | is.nan(x), "null",
                   ifelse(is.infinite(x), ifelse(x > 0, "1e308", "-1e308"),
                          formatC(x, digits = 15, format = "g")))
  } else {
    bs <- intToUtf8(92L)
    esc <- gsub(bs, paste0(bs, bs), as.character(x), fixed = TRUE)
    esc <- gsub('"', paste0(bs, '"'), esc, fixed = TRUE)
    esc <- gsub("\n", paste0(bs, "n"), esc, fixed = TRUE)
    vals <- ifelse(is.na(x), "null", paste0('"', esc, '"'))
  }
  if (length(vals) == 1L) return(vals)
  paste0("[", paste(vals, collapse = ","), "]")
}
'''


def run_r(script: str) -> str:
    """Execute an R snippet with openair loaded and return stdout."""
    if not _has_r_openair():
        pytest.skip("R with openair package is not available in this environment")
    full_script = f"suppressPackageStartupMessages(library(openair))\n{_R_JSON_HELPER}\n{script}"
    proc = subprocess.run(
        ["Rscript", "-e", full_script],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Rscript failed ({proc.returncode}):\nSTDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}")
    return proc.stdout


def r_csv_to_df(script: str) -> pd.DataFrame:
    """Run an R script that writes a CSV to stdout and parse into a DataFrame."""
    out = run_r(script)
    return pd.read_csv(io.StringIO(out), na_values=["NA", ""])


def r_json(script: str) -> Any:
    """Run an R script that prints JSON to stdout."""
    out = run_r(script)
    return json.loads(out)


@pytest.fixture(scope="session")
def sample_mydata() -> pd.DataFrame:
    from pytopenair.data import load_mydata

    df = load_mydata()
    return df.iloc[:2000].copy()
