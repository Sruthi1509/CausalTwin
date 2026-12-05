#!/usr/bin/env bash
set -e

python confidence.py
streamlit run app.py

