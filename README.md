# Transferable Performance Models: Can ML Insights Cross Sports?

A full-scale ML analytics project that models **player value and impact** across NBA and soccer, discovering cross-sport patterns through a unified analytical framework.

## Research Questions

1. **Player Impact Modeling** — Can we build a universal "Player Impact Score" that works across NBA and soccer using normalized features?
2. **Cross-Sport Archetypes** — Do similar player roles exist across sports? (Does a "stretch-4" map to an "inverted fullback"?)
3. **Breakout Prediction** — Can the same ML pipeline predict which players are about to have a breakout season in either sport?

## Key Findings

*To be updated after model training — run the full pipeline to generate results.*

## Quick Start

```bash
# Install dependencies
make install

# Collect data (NBA + Soccer)
make data

# Train all models
make train

# Launch dashboard
make dashboard

# Run tests
make test
```

## Project Structure

```
sports-analytics/
├── src/
│   ├── data/           # Data collection (nba_api, StatsBomb, web scraping)
│   ├── features/       # Feature engineering (NBA, soccer, unified cross-sport)
│   ├── models/         # ML models (impact regression, clustering, breakout prediction)
│   ├── viz/            # Visualizations (shot charts, pitch maps, radar charts)
│   └── dashboard/      # Streamlit interactive dashboard
├── notebooks/          # Jupyter notebooks for exploration and storytelling
├── data/               # Raw, processed, and unified datasets (gitignored)
├── models/             # Saved trained models (gitignored)
├── reports/            # Figures and written analysis
└── tests/              # Unit tests
```

## Data Sources

| Source | Sport | Access |
|--------|-------|--------|
| **nba_api** | NBA | `pip install nba_api` — free, no API key |
| **StatsBomb Open Data** | Soccer | `pip install statsbombpy` — free |
| **Basketball Reference** | NBA | Web scraping — free |
| **FBref** | Soccer | Web scraping — free |

## Methodology

### Unified Feature Space

Both sports are mapped into 6 abstract dimensions using z-score normalization:

| Dimension | NBA Metrics | Soccer Metrics |
|-----------|------------|----------------|
| Scoring Efficiency | TS%, eFG% | xG/shot, goal conversion rate |
| Scoring Volume | PTS/36, USG% | shots/90, xG/90 |
| Playmaking | AST%, AST:TOV | assists/90, key passes/90 |
| Defensive Impact | STL+BLK/36, DFG% | pressures+tackles+interceptions/90 |
| Progression | Drive rate, transition freq | Progressive passes+carries/90 |
| Overall Impact | BPM, VORP | Goal contributions + defensive actions |

### ML Models

1. **Impact Model** (Regression) — Ridge, Random Forest, XGBoost, LightGBM with 5-fold CV
2. **Player Archetypes** (Clustering) — K-Means, GMM, DBSCAN with UMAP visualization
3. **Breakout Predictor** (Classification) — Logistic Regression, Random Forest, XGBoost

All models include **SHAP explainability** for every prediction.

## Tech Stack

Python 3.10+ | pandas | scikit-learn | XGBoost | LightGBM | SHAP | UMAP | matplotlib | mplsoccer | plotly | Streamlit

## Dashboard

The Streamlit dashboard provides 4 interactive pages:
- **NBA Explorer** — Player search, radar charts, shot charts, stat trends
- **Soccer Explorer** — Player search, per-90 stats, pass networks
- **Cross-Sport Comparison** — Side-by-side player comparisons across sports
- **Model Insights** — SHAP plots, model performance, breakout predictions

## License

MIT
