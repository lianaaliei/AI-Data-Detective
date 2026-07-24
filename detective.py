"""
AI Data Detective
=================
An autonomous data analyst that ingests any tabular dataset (CSV) and produces:
  - Statistical summary & data quality report
  - Correlation analysis
  - Anomaly detection (Isolation Forest)
  - Unsupervised clustering (KMeans + PCA projection)
  - Auto-generated natural language insights
  - A polished self-contained HTML report with embedded charts

Usage:
    python detective.py <path_to_csv> [--target target_column]
    python detective.py --demo          # runs on a generated synthetic dataset
"""

import argparse
import base64
import io
import sys
import warnings
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
sns.set_theme(style="darkgrid", palette="viridis")

PRIMARY = "#7C3AED"
ACCENT = "#22D3EE"
DANGER = "#F43F5E"
BG = "#0B0F19"


class DataDetective:
    """Runs a full automated investigation on a pandas DataFrame."""

    def __init__(self, df: pd.DataFrame, name: str = "dataset"):
        self.df = df.copy()
        self.name = name
        self.numeric_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()
        self.cat_cols = self.df.select_dtypes(exclude=[np.number]).columns.tolist()
        self.insights = []
        self.charts = {}
        self.report_meta = {}

    # ---------- helpers ----------
    def _fig_to_base64(self, fig):
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=140, bbox_inches="tight", facecolor=BG)
        plt.close(fig)
        buf.seek(0)
        return base64.b64encode(buf.read()).decode("utf-8")

    def _log(self, msg):
        self.insights.append(msg)

    # ---------- steps ----------
    def profile(self):
        n_rows, n_cols = self.df.shape
        missing = self.df.isna().sum()
        missing_pct = (missing / n_rows * 100).round(1)
        dup = self.df.duplicated().sum()

        self.report_meta["shape"] = (n_rows, n_cols)
        self.report_meta["duplicates"] = int(dup)
        self.report_meta["missing_total"] = int(missing.sum())

        self._log(f"Dataset contains {n_rows:,} rows and {n_cols} columns "
                   f"({len(self.numeric_cols)} numeric, {len(self.cat_cols)} categorical).")

        worst_missing = missing_pct[missing_pct > 0].sort_values(ascending=False)
        if len(worst_missing) > 0:
            top = worst_missing.index[0]
            self._log(f"Column '{top}' has the most missing data at {worst_missing.iloc[0]}%.")
        else:
            self._log("No missing values detected — the dataset is fully populated.")

        if dup > 0:
            self._log(f"Found {dup} duplicate rows ({dup/n_rows*100:.1f}% of the data).")
