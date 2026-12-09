# -*- coding: utf-8 -*-
"""Merkezi proje dizinleri, sabitler ve tekrarlanabilirlik ayarları."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
RAW_GDSC_DIR = DATA_DIR / "raw" / "gdsc"
RAW_TCGA_DIR = DATA_DIR / "raw" / "tcga"
PROCESSED_DIR = DATA_DIR / "processed"

MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
LOGS_DIR = BASE_DIR / "logs"
FIGURES_DIR = BASE_DIR / "figures"
DOCS_DIR = BASE_DIR / "docs"
THESIS_DIR = BASE_DIR / "thesis"

for _d in [
    RAW_GDSC_DIR, RAW_TCGA_DIR, PROCESSED_DIR,
    MODELS_DIR, RESULTS_DIR, LOGS_DIR, FIGURES_DIR, DOCS_DIR, THESIS_DIR,
]:
    _d.mkdir(parents=True, exist_ok=True)

# Ham veri dosya yolları
GDSC_IC50_RAW = RAW_GDSC_DIR / "GDSC2_fitted_dose_response_27Oct23.xlsx"
GDSC_COMPOUNDS_RAW = RAW_GDSC_DIR / "screened_compounds_rel_8.5_inchi.csv"
GDSC_RNASEQ_ZIP = RAW_GDSC_DIR / "rnaseq_merged_20260323.zip"
GDSC_RNASEQ_CSV = RAW_GDSC_DIR / "rnaseq_merged_20260323.csv"
GDSC_GENE_ID_RAW = RAW_GDSC_DIR / "gene_identifiers_latest.csv.gz"
GDSC_MODEL_LIST_RAW = RAW_GDSC_DIR / "model_list_latest.csv.gz"

TCGA_TPM_RAW = RAW_TCGA_DIR / "TCGA-LUAD.star_tpm.tsv.gz"
TCGA_PROBEMAP_RAW = RAW_TCGA_DIR / "gencode.v36.annotation.gtf.gene.probemap"
TCGA_CLIN_XENA_RAW = RAW_TCGA_DIR / "TCGA-LUAD.clinical.tsv.gz"
TCGA_GDC_JSON = RAW_TCGA_DIR / "tcga_luad_gdc_cases.json"
TCGA_GDC_TREATMENTS_TSV = RAW_TCGA_DIR / "tcga_luad_gdc_treatments.tsv"

# İşlenmiş çıktı yolları
OUT_GDSC_LOG2 = PROCESSED_DIR / "gdsc_exp_log2_tpm.csv.gz"
OUT_TCGA_LOG2 = PROCESSED_DIR / "tcga_exp_log2_tpm.csv.gz"
OUT_TCGA_LABELS = PROCESSED_DIR / "tcga_clinical_labels.csv"
OUT_DRUG_FP = PROCESSED_DIR / "drug_fingerprints_1024.csv.gz"
OUT_DRUG_META = PROCESSED_DIR / "gdsc2_verified_drugs.csv"
OUT_COMMON_GENES = PROCESSED_DIR / "common_genes.txt"

# Tekrarlanabilirlik ve model sabitleri
RANDOM_SEED = 42
SEEDS = [42, 123, 456, 789, 2026]
BOOTSTRAP_N = 1000
