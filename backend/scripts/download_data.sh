#!/usr/bin/env bash
# Telco Customer Churn (IBM sample data, 7,043 customers). Needs the Kaggle CLI + API token.
set -euo pipefail
mkdir -p data/raw
kaggle datasets download -d blastchar/telco-customer-churn -p data/raw --unzip
mv data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv data/raw/telco_churn.csv
echo "Saved data/raw/telco_churn.csv"
