# -*- coding: utf-8 -*-
"""Tüm v2 biyoinformatik pipeline adımlarını sırayla çalıştıran ana betik."""

import subprocess
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
STEPS = [
    "00_veri_indirme.py",
    "00b_smiles_cozumleme.py",
    "01_ham_veri_onisleme.py",
    "02_veri_hazirlama_ve_bolunme.py",
    "03a_alpha_secimi.py",
    "03_model_egitimi.py",
    "04_tcga_klinik_dogrulama.py",
    "05_biyolojik_cikarim_ve_rank_shift.py",
    "07_normalizasyon_duyarlilik.py",
    "07b_yeniden_egitimli_norm.py",
    "06_tez_grafikleri_ve_ozet.py",
]


def main() -> None:
    for script in STEPS:
        path = SRC_DIR / script
        print(f"\n{'=' * 70}\n[ÇALIŞTIRILIYOR] {script}\n{'=' * 70}", flush=True)
        res = subprocess.run([sys.executable, "-u", str(path)], check=False)
        if res.returncode != 0:
            raise SystemExit(f"HATA: {script} çıkış kodu {res.returncode} ile durdu.")
    print("\n[TAMAMLANDI] Tüm pipeline adımları başarıyla tamamlandı.")


if __name__ == "__main__":
    main()
