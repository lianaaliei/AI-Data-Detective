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
