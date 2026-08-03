# 🕵️ AI Data Detective

An autonomous data analyst, written in Python. Point it at any CSV and it investigates the data on its own — no configuration required — then hands you a polished HTML report.

## What it does
- **Profiling**: rows/columns, missing values, duplicates
- **Correlation analysis**: heatmap + strongest relationship auto-detected
- **Distribution analysis**: histograms with KDE for every numeric column
- **Anomaly detection**: Isolation Forest flags unusual records
- **Clustering**: KMeans (auto-picks k via elbow heuristic) + PCA 2D projection
- **Natural language insights**: plain-English bullet points summarizing findings
- **Self-contained HTML report**: dark, modern dashboard with embedded charts (no external files needed)

## Run it

```bash
# On your own data
python detective.py your_data.csv --out report.html

# On a generated synthetic demo dataset (customer analytics)
python detective.py --demo
```

Then open `report.html` in any browser.

## Requirements
```
pandas
numpy
scikit-learn
matplotlib
seaborn
```

## Why it's cool
Everything — the chart choices, the cluster count, the anomaly threshold, the written insights — is decided automatically by the script based on the shape of your data. Feed it a sales file, a sensor log, or survey results, and it adapts.
