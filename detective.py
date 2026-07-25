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

        return self

    def correlations(self):
        if len(self.numeric_cols) < 2:
            return self
        corr = self.df[self.numeric_cols].corr()
        fig, ax = plt.subplots(figsize=(7, 5.5))
        fig.patch.set_facecolor(BG)
        ax.set_facecolor(BG)
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="mako", ax=ax,
                    cbar_kws={"label": "correlation"}, linewidths=0.5, linecolor=BG)
        ax.set_title("Correlation Matrix", color="white", fontsize=13, pad=12)
        ax.tick_params(colors="white")
        ax.figure.axes[-1].tick_params(colors="white")
        self.charts["correlation"] = self._fig_to_base64(fig)

        # find strongest pair (excluding diagonal)
        c = corr.abs().where(~np.eye(len(corr), dtype=bool))
        if c.max().max() > 0:
            max_pair = c.stack().idxmax()
            max_val = corr.loc[max_pair]
            self._log(f"Strongest relationship: '{max_pair[0]}' and '{max_pair[1]}' "
                       f"(r = {max_val:.2f}).")
        return self

    def distributions(self):
        cols = self.numeric_cols[:6]
        if not cols:
            return self
        n = len(cols)
        rows = int(np.ceil(n / 3))
        fig, axes = plt.subplots(rows, min(n, 3), figsize=(4.2 * min(n, 3), 3.4 * rows))
        fig.patch.set_facecolor(BG)
        axes = np.atleast_1d(axes).flatten()
        for i, col in enumerate(cols):
            ax = axes[i]
            ax.set_facecolor(BG)
            sns.histplot(self.df[col].dropna(), kde=True, ax=ax, color=ACCENT)
            ax.set_title(col, color="white", fontsize=10)
            ax.tick_params(colors="white", labelsize=8)
            ax.xaxis.label.set_color("white")
            ax.yaxis.label.set_color("white")
        for j in range(len(cols), len(axes)):
            axes[j].axis("off")
        fig.tight_layout()
        self.charts["distributions"] = self._fig_to_base64(fig)
        return self

    def detect_anomalies(self, contamination=0.05):
        if len(self.numeric_cols) < 1:
            return self
        X = self.df[self.numeric_cols].fillna(self.df[self.numeric_cols].median())
        scaler = StandardScaler()
        Xs = scaler.fit_transform(X)
        model = IsolationForest(contamination=contamination, random_state=42, n_estimators=200)
        preds = model.fit_predict(Xs)
        scores = model.score_samples(Xs)
        self.df["_anomaly"] = preds == -1
        n_anom = int(self.df["_anomaly"].sum())
        self.report_meta["anomalies"] = n_anom

        if len(self.numeric_cols) >= 2:
            fig, ax = plt.subplots(figsize=(6.5, 5))
            fig.patch.set_facecolor(BG)
            ax.set_facecolor(BG)
            x, y = self.numeric_cols[0], self.numeric_cols[1]
            normal = self.df[~self.df["_anomaly"]]
            anom = self.df[self.df["_anomaly"]]
            ax.scatter(normal[x], normal[y], c=ACCENT, alpha=0.5, s=22, label="Normal")
            ax.scatter(anom[x], anom[y], c=DANGER, s=45, label="Anomaly", edgecolor="white", linewidth=0.4)
            ax.set_xlabel(x, color="white")
            ax.set_ylabel(y, color="white")
            ax.set_title("Anomaly Detection (Isolation Forest)", color="white", fontsize=12)
            ax.tick_params(colors="white")
            leg = ax.legend(facecolor=BG, labelcolor="white")
            self.charts["anomalies"] = self._fig_to_base64(fig)

        pct = n_anom / len(self.df) * 100
        self._log(f"Isolation Forest flagged {n_anom} anomalous records ({pct:.1f}% of the data) "
                   f"across {len(self.numeric_cols)} numeric features.")
        return self

    def cluster(self, k=None):
        if len(self.numeric_cols) < 2:
            return self
        X = self.df[self.numeric_cols].fillna(self.df[self.numeric_cols].median())
        Xs = StandardScaler().fit_transform(X)

        if k is None:
            best_k, best_score = 2, -1
            inertias = []
            for kk in range(2, min(7, len(X))):
                km = KMeans(n_clusters=kk, n_init=10, random_state=42).fit(Xs)
                inertias.append(km.inertia_)
            # simple elbow heuristic: pick k with largest second derivative drop
            if len(inertias) >= 3:
                diffs = np.diff(inertias)
                diffs2 = np.diff(diffs)
                best_k = int(np.argmax(diffs2) + 3)
            else:
                best_k = 3
            k = min(best_k, min(6, len(X) - 1))
            k = max(k, 2)

        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = km.fit_predict(Xs)
        self.df["_cluster"] = labels
        self.report_meta["clusters"] = k

        pca = PCA(n_components=2, random_state=42)
        proj = pca.fit_transform(Xs)
        fig, ax = plt.subplots(figsize=(6.5, 5))
        fig.patch.set_facecolor(BG)
        ax.set_facecolor(BG)
        palette = sns.color_palette("cool", k)
        for c in range(k):
            mask = labels == c
            ax.scatter(proj[mask, 0], proj[mask, 1], s=28, alpha=0.75,
                       color=palette[c], label=f"Cluster {c}")
        ax.set_xlabel("PCA 1", color="white")
        ax.set_ylabel("PCA 2", color="white")
        ax.set_title(f"KMeans Clustering (k={k}) — PCA Projection", color="white", fontsize=12)
        ax.tick_params(colors="white")
        ax.legend(facecolor=BG, labelcolor="white", fontsize=8)
        self.charts["clusters"] = self._fig_to_base64(fig)

        sizes = pd.Series(labels).value_counts().sort_index()
        biggest = sizes.idxmax()
        self._log(f"Data segments naturally into {k} clusters via KMeans; "
                   f"the largest group (cluster {biggest}) holds {sizes.max()} records "
                   f"({sizes.max()/len(self.df)*100:.1f}% of the data), explaining "
                   f"{pca.explained_variance_ratio_.sum()*100:.0f}% of variance in 2D.")
        return self

    def run_full_investigation(self):
        self.profile()
        self.correlations()
        self.distributions()
        self.detect_anomalies()
        self.cluster()
        return self

    # ---------- report ----------
    def build_html_report(self, out_path="report.html"):
        rows, cols = self.report_meta.get("shape", self.df.shape)
        anomalies = self.report_meta.get("anomalies", 0)
        clusters = self.report_meta.get("clusters", 0)
        dup = self.report_meta.get("duplicates", 0)

        def chart_block(key, title):
            if key not in self.charts:
                return ""
            return f"""
            <div class="card">
              <h3>{title}</h3>
              <img src="data:image/png;base64,{self.charts[key]}" />
            </div>"""

        insights_html = "".join(f"<li>{i}</li>" for i in self.insights)

        html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<title>AI Data Detective — {self.name}</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 0;
    background: radial-gradient(circle at top left, #161b2e, #0B0F19 60%);
    color: #E5E7EB;
    font-family: 'Segoe UI', system-ui, sans-serif;
  }}
  header {{
    padding: 40px 48px 24px;
    border-bottom: 1px solid #23283a;
  }}
  header h1 {{
    margin: 0; font-size: 30px;
    background: linear-gradient(90deg, {PRIMARY}, {ACCENT});
    -webkit-background-clip: text; background-clip: text; color: transparent;
  }}
  header p {{ color: #9CA3AF; margin-top: 6px; }}
  .stats {{
    display: flex; gap: 18px; padding: 24px 48px; flex-wrap: wrap;
  }}
  .stat {{
    background: #131a2b; border: 1px solid #23283a; border-radius: 14px;
    padding: 18px 24px; min-width: 150px; flex: 1;
  }}
  .stat .num {{ font-size: 28px; font-weight: 700; color: {ACCENT}; }}
  .stat .label {{ font-size: 12px; color: #9CA3AF; text-transform: uppercase; letter-spacing: .06em; }}
  .section {{ padding: 12px 48px 40px; }}
  .section h2 {{ color: #F3F4F6; border-left: 4px solid {PRIMARY}; padding-left: 12px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(380px, 1fr)); gap: 20px; }}
  .card {{
    background: #131a2b; border: 1px solid #23283a; border-radius: 14px; padding: 16px;
  }}
  .card h3 {{ margin-top: 0; color: #E5E7EB; font-size: 15px; }}
  .card img {{ width: 100%; border-radius: 8px; }}
  ul.insights {{ line-height: 1.9; padding-left: 20px; }}
  ul.insights li::marker {{ color: {ACCENT}; }}
  footer {{ text-align: center; color: #4B5563; padding: 30px; font-size: 12px; }}
</style>
</head>
<body>
<header>
  <h1>🕵️ AI Data Detective</h1>
  <p>Automated investigation of <strong>{self.name}</strong> · generated {datetime.now().strftime("%Y-%m-%d %H:%M")}</p>
</header>

<div class="stats">
  <div class="stat"><div class="num">{rows:,}</div><div class="label">Rows</div></div>
  <div class="stat"><div class="num">{cols}</div><div class="label">Columns</div></div>
  <div class="stat"><div class="num">{anomalies}</div><div class="label">Anomalies Found</div></div>
  <div class="stat"><div class="num">{clusters}</div><div class="label">Clusters Detected</div></div>
  <div class="stat"><div class="num">{dup}</div><div class="label">Duplicate Rows</div></div>
</div>

<div class="section">
  <h2>Key Insights</h2>
  <ul class="insights">{insights_html}</ul>
</div>

<div class="section">
  <h2>Visual Analysis</h2>
  <div class="grid">
    {chart_block("correlation", "Correlation Matrix")}
    {chart_block("distributions", "Feature Distributions")}
    {chart_block("anomalies", "Anomaly Detection")}
    {chart_block("clusters", "Cluster Segmentation (PCA)")}
  </div>
</div>

<footer>Generated fully autonomously by AI Data Detective · scikit-learn + seaborn</footer>
</body>
</html>"""
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(html)
        return out_path


def generate_demo_dataset(n=600, seed=42):
    """Synthetic e-commerce customer dataset with built-in clusters and anomalies."""
    rng = np.random.default_rng(seed)
    segments = rng.choice(["budget", "regular", "premium"], size=n, p=[0.4, 0.4, 0.2])
    base_spend = {"budget": 40, "regular": 120, "premium": 350}
    base_freq = {"budget": 2, "regular": 6, "premium": 14}

    spend = np.array([base_spend[s] for s in segments]) + rng.normal(0, 15, n)
    frequency = np.array([base_freq[s] for s in segments]) + rng.normal(0, 1.5, n)
    tenure_months = rng.integers(1, 60, n)
    support_tickets = rng.poisson(1.2, n)
    satisfaction = np.clip(rng.normal(7.5, 1.3, n) - 0.15 * support_tickets, 1, 10)
    age = rng.integers(18, 70, n)

    # inject anomalies
    anomaly_idx = rng.choice(n, size=int(n * 0.04), replace=False)
    spend[anomaly_idx] *= rng.uniform(5, 9, len(anomaly_idx))
    support_tickets[anomaly_idx] += rng.integers(8, 15, len(anomaly_idx))

    df = pd.DataFrame({
        "customer_id": np.arange(1, n + 1),
        "segment": segments,
        "age": age,
        "monthly_spend": spend.round(2),
        "purchase_frequency": np.clip(frequency, 0, None).round(1),
        "tenure_months": tenure_months,
        "support_tickets": support_tickets,
        "satisfaction_score": satisfaction.round(1),
    })
    # sprinkle a few missing values and duplicates for realism
    for col in ["satisfaction_score", "age"]:
        miss_idx = rng.choice(n, size=int(n * 0.02), replace=False)
        df.loc[miss_idx, col] = np.nan
    df = pd.concat([df, df.sample(5, random_state=1)], ignore_index=True)
    return df


def main():
    parser = argparse.ArgumentParser(description="AI Data Detective — autonomous dataset investigator")
    parser.add_argument("csv_path", nargs="?", help="Path to a CSV file to analyze")
    parser.add_argument("--demo", action="store_true", help="Run on a generated synthetic dataset")
    parser.add_argument("--out", default="report.html", help="Output HTML report path")
    args = parser.parse_args()

    if args.demo or not args.csv_path:
        print("No CSV provided — generating synthetic demo dataset...")
        df = generate_demo_dataset()
        name = "synthetic_customer_data (demo)"
        df.to_csv("demo_dataset.csv", index=False)
    else:
        df = pd.read_csv(args.csv_path)
        name = args.csv_path.split("/")[-1]

    print(f"Investigating '{name}' — {df.shape[0]} rows x {df.shape[1]} cols")
    detective = DataDetective(df, name=name)
    detective.run_full_investigation()
    out = detective.build_html_report(args.out)
    print(f"Report generated: {out}")
    print("\n--- KEY INSIGHTS ---")
    for i in detective.insights:
        print(f"  • {i}")


if __name__ == "__main__":
    main()
