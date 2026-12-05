#!/usr/bin/env bash
set -e

# Precompute confidence (~2 min), 20-factory benchmark (~1.5 min), and scalability (~1.5 min)
python confidence.py
python benchmark.py
python scalability.py

# Start the dashboard
streamlit run app.py
