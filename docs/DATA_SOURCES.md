# DATA_SOURCES.md — Doğrulanmış Ham Veri Kaynakları

**Oluşturma / Doğrulama Zamanı:** 2026-12-02 21:02:32 UTC

| Dosya | Kaynak | URL | Boyut (MB) | SHA256 (ilk 16 hane) |
|---|---|---|---:|---|
| `GDSC2_fitted_dose_response_27Oct23.xlsx` | Wellcome Sanger Institute / Cell Model Passports | https://cmp.cog.sanger.ac.uk/download/GDSC2_fitted_dose_response_27Oct23.xlsx | 21.09 | `0e99120a14a003dc` |
| `screened_compounds_rel_8.5_inchi.csv` | Wellcome Sanger Institute / Cell Model Passports | https://cog.sanger.ac.uk/cmp/download/screened_compounds_rel_8.5_inchi.csv | 0.06 | `16fb779bf55a0171` |
| `gene_identifiers_latest.csv.gz` | Wellcome Sanger Institute / Cell Model Passports | https://cog.sanger.ac.uk/cmp/download/gene_identifiers_latest.csv.gz | 0.88 | `14b6c26a7fbb5d60` |
| `model_list_latest.csv.gz` | Wellcome Sanger Institute / Cell Model Passports | https://cog.sanger.ac.uk/cmp/download/model_list_latest.csv.gz | 0.14 | `333affaa690c9f7e` |
| `TCGA-LUAD.star_tpm.tsv.gz` | UCSC Xena GDC Hub (TCGA-LUAD) | https://gdc.xenahubs.net/download/TCGA-LUAD.star_tpm.tsv.gz | 160.66 | `460dab5f84d8fa7d` |
| `gencode.v36.annotation.gtf.gene.probemap` | UCSC Xena GDC Hub | https://gdc.xenahubs.net/download/gencode.v36.annotation.gtf.gene.probemap | 3.06 | `f027752d663b1da7` |
| `TCGA-LUAD.clinical.tsv.gz` | UCSC Xena GDC Hub (TCGA-LUAD) | https://gdc.xenahubs.net/download/TCGA-LUAD.clinical.tsv.gz | 0.14 | `3361a8054624f912` |
| `rnaseq_merged_20260323.zip` | Wellcome Sanger Institute / Cell Model Passports | https://cog.sanger.ac.uk/cmp/download/rnaseq_merged_20260323.zip | 1231.93 | `d2a6acd70647cc40` |
| `rnaseq_merged_20260323.csv` | Wellcome Sanger Institute / Cell Model Passports | extracted from rnaseq_merged_20260323.zip | 5047.68 | `8b1926311131425e` |

## GDC REST API Çekimi (TCGA-LUAD Klinik & Tedavi)
- **Endpoint:** `https://api.gdc.cancer.gov/cases` (filtre: `project.project_id = TCGA-LUAD`)
- **Çekilen Vaka Sayısı:** 585
- **Çekilen Tedavi Satırı:** 2376
- **Ham JSON:** `tcga_luad_gdc_cases.json` (`SHA256: e69622f7e067ab59`)
- **Tablo Çıktısı:** `tcga_luad_gdc_treatments.tsv` (`SHA256: 465da6f2c291353e`)
