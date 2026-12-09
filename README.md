# Predicting Drug Resistance in TCGA-LUAD Patients Using a GDSC2-Trained Domain Adversarial Neural Network Model

**GDSC2 Verilerinden Eğitilmiş Domain Adversarial Neural Network Modeli ile TCGA-LUAD Akciğer Adenokarsinoma Hastalarında İlaç Direnci Tahmini**

- **Yazar / Author:** Kemal YILDIZ  
- **Kurum / Institution:** Gaziantep Üniversitesi, Sağlık Bilimleri Enstitüsü, Biyoenformatik ve Bilişimsel Biyoloji Anabilim Dalı (Yüksek Lisans Tezi, 2026)  
- **Danışmanlar / Advisors:** Doç. Dr. Hatice Gamze SOĞUKÖMEROĞULLARI, Dr. Öğr. Üyesi İlkay Sibel KERVANCI  

---

## 1. Genel Bakış / Overview

Bu depo, yüksek lisans tez çalışmasının uçtan uca tekrarlanabilir deneysel biyoinformatik boru hattını (`src/`), doğrulanmış ham veri kaynağı envanterini (`docs/DATA_SOURCES.md`), model çıktı tablolarını (`results/`), çalışma günlüklerini (`logs/`) ve bulgu grafiklerini (`figures/`) içerir.

Büyük ham ve işlenmiş veri setleri (~`6,75 GB` yerel boyut; örn. `rnaseq_merged_20260323.csv` `5,05 GB` ve `TCGA-LUAD.star_tpm.tsv.gz` `160,66 MB`) GitHub tek dosya limitleri ve üçüncü taraf veri dağıtım ilkeleri nedeniyle doğrudan depoya dahil edilmemiştir. Bunun yerine `src/00_veri_indirme.py` ve `src/00b_smiles_cozumleme.py` betikleri tüm resmî kaynakları doğrulanmış URL ve `SHA256` özetleriyle otomatik olarak indirip işler.

---

## 2. Depo Yapısı / Repository Structure

```text
.
├── docs/
│   └── DATA_SOURCES.md                  # Ham veri kaynakları, URL'ler ve SHA256 doğrulama özetleri
├── figures/                             # Step 6 tarafından üretilen 300 DPI tez bulgu şekilleri (6 PNG)
├── logs/                                # 11 ardışık pipeline adımının yürütüm günlükleri (.log)
├── results/                             # Doğrulanmış tüm nicel özet, metrik ve istatistik tabloları (25 dosya)
├── src/
│   ├── run_all.py                       # Tüm pipeline adımlarını sırayla çalıştıran ana orkestratör
│   ├── config.py                        # Göreli dizinler, sabitler ve tohumlar ([42, 123, 456, 789, 2026])
│   ├── models.py                        # GradReverse katmanı ve DynamicDANN mimarisi
│   ├── utils.py                         # Ortak yardımcı fonksiyonlar, ilaç eşleştirme ve MMD/CV metrikleri
│   ├── 00_veri_indirme.py               # Adım 1: Sanger/CMP, UCSC Xena ve GDC REST API veri indirme
│   ├── 00b_smiles_cozumleme.py          # Adım 2: PubChem PUG-REST ve ChEMBL API ile SMILES çözümü
│   ├── 01_ham_veri_onisleme.py          # Adım 3: Gen hizalama (19.360 ortak gen) ve klinik etiketleme
│   ├── 02_veri_hazirlama_ve_bolunme.py  # Adım 4: Hücre hattı-kör bölünme ve z-skoru standardizasyonu (13.007 gen)
│   ├── 03a_alpha_secimi.py              # Adım 5: Validation kümesinde alpha ∈ {0, 1, 3, 5} taraması
│   ├── 03_model_egitimi.py              # Adım 6: 5 tohumlu DANN ve Source-Only model eğitimi
│   ├── 04_tcga_klinik_dogrulama.py     # Adım 7: TCGA-LUAD haricî klinik doğrulama (N=85, 124 çift)
│   ├── 05_biyolojik_cikarim_ve_rank_shift.py  # Adım 8: Gradyan önem sıralaması, Rank Shift ve SLFN11 analizi
│   ├── 07_normalizasyon_duyarlilik.py   # Adım 9: Çıkarım zamanı normalizasyon duyarlılık ablasyonları
│   ├── 07b_yeniden_egitimli_norm.py     # Adım 10: Yeniden eğitimli iç kohort Z-skoru kontrolü
│   └── 06_tez_grafikleri_ve_ozet.py     # Adım 11: Bulgular şekilleri ve final_thesis_summary.csv üretimi
├── CITATION.cff
├── LICENSE
├── README.md
└── requirements.txt
```

---

## 3. Sistem Gereksinimleri ve Kurulum / Requirements & Installation

- **Python:** `3.10.20` (Python `>=3.10`)
- **Boş Disk Alanı:** Ham + işlenmiş matrisler için en az **`7–8 GB`**
- **Bellek (RAM):** `5,05 GB` RNA-seq matrisinin işlenmesi için önerilen **`16+ GB` RAM**
- **Ağ Erişimi:** İlk çalıştırmada Sanger Cell Model Passports, UCSC Xena, NCI GDC API, PubChem ve ChEMBL sunucularına erişim gerekir.

### Kurulum (Conda + pip önerilir)

```bash
conda create -n tcga-dann python=3.10 -y
conda activate tcga-dann
pip install -r requirements.txt
```

*(Windows veya Linux ortamında `rdkit` tekerleği sorun çıkarırsa önce `conda install -c conda-forge rdkit -y`, ardından `pip install -r requirements.txt` çalıştırabilirsiniz.)*

---

## 4. Pipeline'ı Çalıştırma / Running the Pipeline

Proje kök dizinindeyken tek komutla tüm boru hattını sıfırdan çalıştırabilirsiniz:

```bash
python src/run_all.py
```

`run_all.py` aşağıdaki sırayı izler ve herhangi bir adımda sıfır dışı çıkış kodu oluşursa durur:

1. `00_veri_indirme.py` → Resmî ham verileri `data/raw/` altına indirir ve `docs/DATA_SOURCES.md` dosyasını doğrular.
2. `00b_smiles_cozumleme.py` → GDSC2 ilaçları için PubChem ve ChEMBL API üzerinden RDKit-doğrulanmış `canonical_smiles` üretir.
3. `01_ham_veri_onisleme.py` → Gen sembollerini hizalar (`19.360` ortak protein kodlayan gen) ve TCGA klinik yanıt etiketlerini hazırlar.
4. `02_veri_hazirlama_ve_bolunme.py` → Sızıntısız hücre hattı-kör bölünme ve ifade filtrelemesi (`13.007` gen) yapar.
5. `03a_alpha_secimi.py` → Validation kümesinde `alpha ∈ {0, 1, 3, 5}` parametre taramasını yürütür.
6. `03_model_egitimi.py` → `SEEDS = [42, 123, 456, 789, 2026]` ile DANN ve Source-Only modellerini eğitip `models/` altına kaydeder.
7. `04_tcga_klinik_dogrulama.py` → Haricî TCGA-LUAD kohortunda hasta düzeyi bootstrap ROC-AUC ve karıştırıcı kontrollerini hesaplar.
8. `05_biyolojik_cikarim_ve_rank_shift.py` → Gradyan tabanlı gen önem kararlılığı, `Rank Shift` ve `SLFN11` analizlerini üretir.
9. `07_normalizasyon_duyarlilik.py` → Çıkarım zamanı iç Z-skoru ve ortalama kayma duyarlılık analizlerini yapar.
10. `07b_yeniden_egitimli_norm.py` → İç kohort Z-skoru altında yeniden eğitimli (`seed=42`) kontrol deneyini yürütür.
11. `06_tez_grafikleri_ve_ozet.py` → `figures/` içindeki `6` ana şekli (`300 DPI`) ve `results/final_thesis_summary.csv` özetini üretir.

---

## 5. Model Mimarisi (`src/models.py`)

`DynamicDANN`, gen ifadesi ve ilaç parmak izini birleştiren çok dallı bir ağdır:
- **Özellik Çıkarıcı (`feature_extractor`):** `Linear(gene_dim, 256) → BatchNorm1d(256) → ReLU → Dropout(0.3) → Linear(256, 128) → BatchNorm1d(128) → ReLU`
- **Görev Tahmincisi (`task_predictor`):** `cat(feat [128], Morgan FP [1024]) → Linear(1152, 128) → ReLU → Dropout(0.3) → Linear(128, 64) → ReLU → Linear(64, 1)`
- **Alan Ayırt Edicisi (`domain_classifier`):** `GradReverse(feat, lambda_) → Linear(128, 64) → ReLU → Linear(64, 1)`

---

## 6. Doğrulanmış Temel Sonuç Özeti (`results/final_thesis_summary.csv`)

| Metrik | DANN (5 Tohum) | Source-Only (5 Tohum) | Referans / Bazal |
|---|---:|---:|---:|
| Ortak protein kodlayan gen (`Adım 1`) | — | — | `19.360` |
| İfade filtreli gen sayısı (`Adım 2`) | — | — | `13.007` |
| *In vitro* Global Pearson $r$ | `0.8836 ± 0.0015` | `0.8879 ± 0.0012` | Drug-mean bazal: `0.8368` |
| *In vitro* İlaç-İçi Pearson $r$ | `0.5194 ± 0.0042` | `0.5366 ± 0.0048` | — |
| *In vitro* RMSE | `1.3473` | `1.3164` | Bazal: `1.5574` |
| Alan CV Dengeli Doğruluk (TCGA vs GDSC) | `1.0000 ± 0.0000` | `0.9927 ± 0.0029` | Ham: `0.9921` |
| Alan MMD² (Örtük Uzay / Ham) | `0.6770` | `0.2651` | Ham: `0.4162` |
| TCGA-LUAD Hasta ROC-AUC (`N=85`, `124` çift) | `0.6429 [0.5172–0.7556]` | `0.6533 [0.5159–0.7618]` | $\Delta\text{AUC} = -0.0105$ |
| TCGA İlaç-İçi Merkezli Hasta AUC | `0.5326` | `0.5819` | — |
| İlaç-İçi Ortalama Klinik AUC | `0.5102` | `0.4928` | — |
| Strict Hasta AUC | `0.6593` | `0.6445` | — |
| Alternatif Docetaxel ID AUC | `0.4680` | `0.5289` | — |
| `SLFN11` Filtreli Önem Sırası | `1` | `1` | `1` |
| Gradyan Kararlılığı Spearman $\rho$ / Top-100 Örtüşme | `0.9068` / `%74.7` | `0.8895` / `%69.5` | — |

Yeniden eğitimli iç kohort Z-skoru kontrolünde (`src/07b_yeniden_egitimli_norm.py`, `seed=42`; `results/step7b_retrained_internalz.csv`): `test_global_r = 0.8878`, `test_drug_r = 0.5390`, `test_tcga_cv_bacc = 0.8549`, `test_tcga_mmd2 = 0.0182`, `clinical_patient_auc = 0.5844`, `clinical_tcga_drug_ctr_auc = 0.5437`.

*(Not: Farklı işletim sistemi, CPU/GPU veya kütüphane sürümlerinde kayan nokta yuvarlamaları metriklerde binde birlik farklar yaratabilir; tezdeki kesin deney çıktıları için `results/` klasöründeki dosyalar referans alınabilir.)*

---

## 7. Veri Kaynakları ve Lisans / Data Attribution & License

- **Kod Lisansı:** Bu depodaki özgün yazılım betikleri [MIT Lisansı](LICENSE) ile paylaşılmaktadır.
- **Üçüncü Taraf Veri Setleri:** Ham veriler kendi özgün veri sağlayıcılarının kullanım koşullarına tabidir ve `00_veri_indirme.py` / `00b_smiles_cozumleme.py` tarafından şu resmî kaynaklardan çekilir ([DATA_SOURCES.md](docs/DATA_SOURCES.md)):
  - **GDSC2 & Cell Model Passports:** Wellcome Sanger Institute (`cmp.cog.sanger.ac.uk`, `cog.sanger.ac.uk`)
  - **TCGA-LUAD Ekspresyon & Klinik:** UCSC Xena GDC Hub (`gdc.xenahubs.net`) ve NCI Genomic Data Commons REST API (`api.gdc.cancer.gov`)
  - **Bileşik Yapı Çözümleme:** PubChem PUG-REST (`pubchem.ncbi.nlm.nih.gov`) ve ChEMBL REST API (`ebi.ac.uk/chembl/api`)
