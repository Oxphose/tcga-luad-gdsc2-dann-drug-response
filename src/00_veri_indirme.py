# -*- coding: utf-8 -*-
"""
ADIM 0: RESMİ VERİ KAYNAKLARININ İNDİRİLMESİ, DOĞRULANMASI VE BELGELENMESİ
- GDSC2 doz-yanıt, bileşik InChI/yolak metaverisi ve Cell Model Passports RNA-seq (TPM)
- TCGA-LUAD STAR TPM (UCSC Xena GDC Hub) ve resmi GDC REST API tedavi/klinik kayıtları
- Her dosya için SHA256, boyut, erişim tarihi ve URL docs/DATA_SOURCES.md dosyasına işlenir.
"""

import hashlib
import json
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg


DOWNLOAD_SPECS = [
    {
        "name": "GDSC2 Fitted Dose Response (v8.5 / 27Oct23)",
        "url": "https://cmp.cog.sanger.ac.uk/download/GDSC2_fitted_dose_response_27Oct23.xlsx",
        "dest": cfg.GDSC_IC50_RAW,
        "source": "Wellcome Sanger Institute / Cell Model Passports",
    },
    {
        "name": "GDSC Screened Compounds + InChI + Target Pathway (rel 8.5)",
        "url": "https://cog.sanger.ac.uk/cmp/download/screened_compounds_rel_8.5_inchi.csv",
        "dest": cfg.GDSC_COMPOUNDS_RAW,
        "source": "Wellcome Sanger Institute / Cell Model Passports",
    },
    {
        "name": "Cell Model Passports Gene Identifiers",
        "url": "https://cog.sanger.ac.uk/cmp/download/gene_identifiers_latest.csv.gz",
        "dest": cfg.GDSC_GENE_ID_RAW,
        "source": "Wellcome Sanger Institute / Cell Model Passports",
    },
    {
        "name": "Cell Model Passports Model List",
        "url": "https://cog.sanger.ac.uk/cmp/download/model_list_latest.csv.gz",
        "dest": cfg.GDSC_MODEL_LIST_RAW,
        "source": "Wellcome Sanger Institute / Cell Model Passports",
    },
    {
        "name": "TCGA-LUAD STAR TPM (log2(TPM+1))",
        "url": "https://gdc.xenahubs.net/download/TCGA-LUAD.star_tpm.tsv.gz",
        "dest": cfg.TCGA_TPM_RAW,
        "source": "UCSC Xena GDC Hub (TCGA-LUAD)",
    },
    {
        "name": "GENCODE v36 Gene ProbeMap",
        "url": "https://gdc.xenahubs.net/download/gencode.v36.annotation.gtf.gene.probemap",
        "dest": cfg.TCGA_PROBEMAP_RAW,
        "source": "UCSC Xena GDC Hub",
    },
    {
        "name": "TCGA-LUAD Clinical Phenotype (Xena)",
        "url": "https://gdc.xenahubs.net/download/TCGA-LUAD.clinical.tsv.gz",
        "dest": cfg.TCGA_CLIN_XENA_RAW,
        "source": "UCSC Xena GDC Hub (TCGA-LUAD)",
    },
    {
        "name": "Cell Model Passports Merged RNA-seq (20260323)",
        "url": "https://cog.sanger.ac.uk/cmp/download/rnaseq_merged_20260323.zip",
        "dest": cfg.GDSC_RNASEQ_ZIP,
        "source": "Wellcome Sanger Institute / Cell Model Passports",
    },
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(session: requests.Session, url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[MEVCUT] {dest.name} ({dest.stat().st_size / (1024**2):.2f} MB) -> atlandı")
        return

    tmp_dest = dest.with_suffix(dest.suffix + ".part")
    print(f"[İNDİRİLİYOR] {url} -> {dest.name}")
    with session.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("Content-Length") or 0)
        downloaded = 0
        last_pct = -10
        with open(tmp_dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=4 * 1024 * 1024):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total > 0:
                        pct = int(downloaded * 100 / total)
                        if pct >= last_pct + 10:
                            print(f"  ... %{pct} ({downloaded / (1024**2):.1f} / {total / (1024**2):.1f} MB)", flush=True)
                            last_pct = pct
    tmp_dest.replace(dest)
    print(f"[TAMAM] {dest.name} ({dest.stat().st_size / (1024**2):.2f} MB)")


def fetch_gdc_treatments(session: requests.Session) -> dict:
    print("\n[GDC API] TCGA-LUAD vaka ve tedavi kayıtları çekiliyor...")
    url = "https://api.gdc.cancer.gov/cases"
    fields = [
        "submitter_id",
        "demographic.gender",
        "demographic.race",
        "demographic.vital_status",
        "diagnoses.ajcc_pathologic_stage",
        "diagnoses.primary_diagnosis",
        "diagnoses.treatments.treatment_id",
        "diagnoses.treatments.submitter_id",
        "diagnoses.treatments.therapeutic_agents",
        "diagnoses.treatments.treatment_outcome",
        "diagnoses.treatments.treatment_type",
        "diagnoses.treatments.treatment_intent_type",
        "diagnoses.treatments.treatment_or_therapy",
    ]
    all_hits = []
    start = 0
    page_size = 200
    while True:
        params = {
            "filters": json.dumps({"op": "=", "content": {"field": "project.project_id", "value": "TCGA-LUAD"}}),
            "fields": ",".join(fields),
            "size": str(page_size),
            "from": str(start),
        }
        r = session.get(url, params=params, timeout=30)
        r.raise_for_status()
        payload = r.json()["data"]
        hits = payload["hits"]
        all_hits.extend(hits)
        total = payload["pagination"]["total"]
        if len(all_hits) >= total or not hits:
            break
        start += page_size

    with open(cfg.TCGA_GDC_JSON, "w", encoding="utf-8") as f:
        json.dump(all_hits, f, ensure_ascii=False, indent=2)

    rows = []
    for case in all_hits:
        pid = case.get("submitter_id")
        demo = case.get("demographic") or {}
        for diag in (case.get("diagnoses") or []):
            stage = diag.get("ajcc_pathologic_stage")
            pdiag = diag.get("primary_diagnosis")
            for tr in (diag.get("treatments") or []):
                rows.append({
                    "patient_barcode": pid,
                    "gender": demo.get("gender"),
                    "ajcc_pathologic_stage": stage,
                    "primary_diagnosis": pdiag,
                    "treatment_id": tr.get("treatment_id"),
                    "treatment_submitter_id": tr.get("submitter_id"),
                    "treatment_type": tr.get("treatment_type"),
                    "treatment_intent_type": tr.get("treatment_intent_type"),
                    "treatment_or_therapy": tr.get("treatment_or_therapy"),
                    "therapeutic_agents": tr.get("therapeutic_agents"),
                    "treatment_outcome": tr.get("treatment_outcome"),
                })

    df_tr = pd.DataFrame(rows)
    df_tr.to_csv(cfg.TCGA_GDC_TREATMENTS_TSV, sep="\t", index=False)
    print(f"[GDC API] {len(all_hits)} vaka, {len(df_tr)} tedavi satırı kaydedildi -> {cfg.TCGA_GDC_TREATMENTS_TSV.name}")
    return {"n_cases": len(all_hits), "n_treatment_rows": len(df_tr)}


def extract_rnaseq_zip() -> None:
    if cfg.GDSC_RNASEQ_CSV.exists() and cfg.GDSC_RNASEQ_CSV.stat().st_size > 0:
        print(f"[MEVCUT] {cfg.GDSC_RNASEQ_CSV.name} zaten açılmış -> atlandı")
        return
    print(f"[AÇILIYOR] {cfg.GDSC_RNASEQ_ZIP.name} ...")
    with zipfile.ZipFile(cfg.GDSC_RNASEQ_ZIP, "r") as zf:
        csv_members = [m for m in zf.namelist() if m.lower().endswith(".csv")]
        if not csv_members:
            raise RuntimeError(f"Zip içinde CSV bulunamadı: {zf.namelist()}")
        target_member = csv_members[0]
        zf.extract(target_member, cfg.RAW_GDSC_DIR)
        extracted_path = cfg.RAW_GDSC_DIR / target_member
        if extracted_path.resolve() != cfg.GDSC_RNASEQ_CSV.resolve():
            extracted_path.replace(cfg.GDSC_RNASEQ_CSV)
    print(f"[TAMAM] Açıldı -> {cfg.GDSC_RNASEQ_CSV.name} ({cfg.GDSC_RNASEQ_CSV.stat().st_size / (1024**3):.2f} GB)")


def write_data_sources_md(records: list, gdc_info: dict) -> None:
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines = [
        "# DATA_SOURCES.md — Doğrulanmış Ham Veri Kaynakları",
        "",
        f"**Oluşturma / Doğrulama Zamanı:** {now_str}",
        "",
        "| Dosya | Kaynak | URL | Boyut (MB) | SHA256 (ilk 16 hane) |",
        "|---|---|---|---:|---|",
    ]
    for rec in records:
        p = rec["path"]
        mb = p.stat().st_size / (1024 ** 2)
        lines.append(
            f"| `{p.name}` | {rec['source']} | {rec['url']} | {mb:.2f} | `{rec['sha256'][:16]}` |"
        )

    lines.extend([
        "",
        "## GDC REST API Çekimi (TCGA-LUAD Klinik & Tedavi)",
        "- **Endpoint:** `https://api.gdc.cancer.gov/cases` (filtre: `project.project_id = TCGA-LUAD`)",
        f"- **Çekilen Vaka Sayısı:** {gdc_info['n_cases']}",
        f"- **Çekilen Tedavi Satırı:** {gdc_info['n_treatment_rows']}",
        f"- **Ham JSON:** `{cfg.TCGA_GDC_JSON.name}` (`SHA256: {sha256_file(cfg.TCGA_GDC_JSON)[:16]}`)",
        f"- **Tablo Çıktısı:** `{cfg.TCGA_GDC_TREATMENTS_TSV.name}` (`SHA256: {sha256_file(cfg.TCGA_GDC_TREATMENTS_TSV)[:16]}`)",
    ])

    doc_path = cfg.DOCS_DIR / "DATA_SOURCES.md"
    doc_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n[+] Kaynak dökümanı yazıldı: {doc_path}")


def main() -> None:
    session = requests.Session()
    session.headers.update({"User-Agent": "Mozilla/5.0 (Bioinformatics-Thesis-Pipeline/2.0)"})

    records = []
    for spec in DOWNLOAD_SPECS:
        download_file(session, spec["url"], spec["dest"])

    extract_rnaseq_zip()

    for spec in DOWNLOAD_SPECS:
        records.append({
            "path": spec["dest"],
            "url": spec["url"],
            "source": spec["source"],
            "sha256": sha256_file(spec["dest"]),
        })
    records.append({
        "path": cfg.GDSC_RNASEQ_CSV,
        "url": "extracted from rnaseq_merged_20260323.zip",
        "source": "Wellcome Sanger Institute / Cell Model Passports",
        "sha256": sha256_file(cfg.GDSC_RNASEQ_CSV),
    })

    gdc_info = fetch_gdc_treatments(session)
    write_data_sources_md(records, gdc_info)
    print("\n[TAMAMLANDI] Adım 0: Tüm ham veri kaynakları indirildi ve SHA256 ile belgelendi.")


if __name__ == "__main__":
    main()
