import re
import json
import numpy as np
#fungsi fuzzy ditambahkan disini

def trimf(x, a, b, c):
    """Triangular Membership Function."""
    x = np.asarray(x, dtype=float)
    kiri = (x - a) / (b - a) if b != a else np.zeros_like(x)
    kanan = (c - x) / (c - b) if c != b else np.zeros_like(x)
    return np.clip(np.minimum(kiri, kanan), 0, 1)
    
def trapmf(x, a, b, c, d):
    """Trapezoidal Membership Function."""
    x = np.asarray(x, dtype=float)

    kiri = (x - a) / (b - a) if b != a else np.ones_like(x)
    kanan = (d - x) / (d - c) if d != c else np.ones_like(x)

    return np.clip(np.minimum(np.minimum(kiri, 1), kanan), 0, 1)

def centroid_defuzzification(x, membership):
    """Menghitung nilai akhir menggunakan metode Centroid."""
    x = np.asarray(x, dtype=float)
    membership = np.asarray(membership, dtype=float)

    total = np.sum(membership)

    if total == 0:
        return 0.0

    return float(np.sum(x * membership) / total)

def load_rules(config_path="rules_config.json"):
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)

def evaluate_applicant(row, cfg, scenario="baseline"):
    skor = 0
    gagal_mutlak = False
    alasan_gugur = []
    detail = {}
     
    bk = cfg["bobot_khusus"]
    bu = cfg["bobot_prioritas_umum"]
    
    # 1. Aktif DTSEN (+100)
    t_dtsen = str(row.get("Aktif DTSEN", "")).lower().strip()
    if "aktif" in t_dtsen and "tidak" not in t_dtsen:
        skor += bk["aktif_dtsen"]
        detail["Aktif DTSEN"] = bk["aktif_dtsen"]
    else:
        detail["Aktif DTSEN"] = 0

    # 2. Desil DTSEN (1=150, 2=100, 3=70, 4=30, 5-10=Gugur Mutlak)
    match = re.search(r"\d+", str(row.get("Desil DTSEN", "")))
    if match:
        d = int(match.group())
        if str(d) in bk["desil"]:
            skor += bk["desil"][str(d)]
            detail["Desil DTSEN"] = bk["desil"][str(d)]
        elif d >= 5:
            gagal_mutlak = True
            alasan_gugur.append(f"Terdeteksi pada Desil {d} (Aturan: Desil 5-10 Tidak Memenuhi Syarat)")
            detail["Desil DTSEN"] = 0
    else:
        detail["Desil DTSEN"] = 0

    # 3. No. KIP (+100)
    t_kip = str(row.get("No. KIP", "")).strip()
    if t_kip not in ["-", "", "0", "nan", "None", "Tidak Diketahui", "Tidak Ada"]:
        skor += bk["no_kip"]
        detail["No. KIP"] = bk["no_kip"]
    else:
        detail["No. KIP"] = 0

    # 4. No. KKS (+100)
    t_kks = str(row.get("No. KKS", "")).strip()
    if t_kks not in ["-", "", "0", "nan", "None", "Tidak Diketahui", "Tidak Ada"]:
        skor += bk["no_kks"]
        detail["No. KKS"] = bk["no_kks"]
    else:
        detail["No. KKS"] = 0

    # 5. Pekerjaan Ayah & Ibu
    def kasta_pekerjaan(teks, is_ibu=False):
        t = str(teks).lower().strip()
        if any(k in t for k in ["belum", "tidak bekerja"]):
            return bu["P1"]
        if is_ibu and "ibu rumah tangga" in t:
            return bu["P1"]
        if any(k in t for k in ["buruh", "harian lepas", "pembantu"]):
            return bu["P2"]
        if any(k in t for k in [
            "tukang", "tabib", "paraji", "mekanik", "sopir", "pandai besi",
            "penata", "seniman", "ustadz", "mubaligh"
        ]):
            return bu["P3"]
        if any(k in t for k in [
            "perdagangan", "pedagang", "petani", "pekebun", "peternak",
            "nelayan", "perikanan", "industri", "konstruksi", "transportasi"
        ]):
            return bu["P4"]
        if any(k in t for k in [
            "guru", "perawat", "bidan", "karyawan", "swasta", "honorer",
            "tata usaha", "operator", "wartawan", "pensiunan"
        ]):
            return bu["P5"]
        return bu["P6"]

    p_ayah = kasta_pekerjaan(row.get("Pekerjaan Ayah", ""), False)
    p_ibu = kasta_pekerjaan(row.get("Pekerjaan Ibu", ""), True)
    skor += (p_ayah + p_ibu)
    detail["Pekerjaan Ortu"] = p_ayah + p_ibu

    # 6. Tingkat Penghasilan Ayah & Ibu
    def kasta_penghasilan(teks):
        t = str(teks).lower().strip()
        if "tidak berpenghasilan" in t:
            return bu["P1"]
        elif "<" in t or "kurang" in t or ("1.000.000" in t and "–" not in t and "-" not in t):
            return bu["P2"]
        elif "1.000.000" in t and "2.500.000" in t:
            return bu["P3"]
        elif "2.500.001" in t:
            return bu["P4"]
        elif ">" in t or "4.000.000" in t:
            return bu["P5"]
        return bu["P5"]

    g_ayah = kasta_penghasilan(row.get("Penghasilan Ayah", ""))
    g_ibu = kasta_penghasilan(row.get("Penghasilan Ibu", ""))
    skor += (g_ayah + g_ibu)
    detail["Penghasilan Ortu"] = g_ayah + g_ibu

    # 7. Kepemilikan Rumah
    t_rumah = str(row.get("Kepemilikan Rumah", "")).lower()
    if "bebas sewa" in t_rumah or "menumpang" in t_rumah: p_rumah = bu["P1"]
    elif "kontrak" in t_rumah or "sewa" in t_rumah: p_rumah = bu["P2"]
    elif "milik sendiri" in t_rumah: p_rumah = bu["P3"]
    else: p_rumah = bu["P4"]
    skor += p_rumah

    # 8. Sumber Listrik
    t_listrik = str(row.get("Sumber Listrik", "")).lower()
    if "tidak ada" in t_listrik: p_listrik = bu["P1"]
    elif "menumpang" in t_listrik: p_listrik = bu["P2"]
    elif "genset" in t_listrik or "mandiri" in t_listrik: p_listrik = bu["P3"]
    else: p_listrik = bu["P4"]
    skor += p_listrik

    # 9. Luas Tanah
    t_tanah = str(row.get("Luas Tanah", "")).lower()
    if "tidak memiliki" in t_tanah or "0 m2" in t_tanah: p_tanah = bu["P1"]
    elif "< 50" in t_tanah or "sempit" in t_tanah: p_tanah = bu["P2"]
    elif "50-100" in t_tanah or "sederhana" in t_tanah: p_tanah = bu["P3"]
    elif "101-200" in t_tanah or "menengah" in t_tanah: p_tanah = bu["P4"]
    else: p_tanah = bu["P5"]
    skor += p_tanah

    # 10. Luas / Sumber Bangunan
    col_b = "Luas Bangunan" if "Luas Bangunan" in row else "Sumber Bangunan"
    t_bangunan = str(row.get(col_b, "")).lower()
    if "< 21" in t_bangunan or "sangat sempit" in t_bangunan or "darurat" in t_bangunan: p_bangunan = bu["P1"]
    elif "21 - 36" in t_bangunan or "21-36" in t_bangunan or "kecil" in t_bangunan: p_bangunan = bu["P2"]
    elif "37-60" in t_bangunan or "sederhana" in t_bangunan: p_bangunan = bu["P3"]
    elif "61-100" in t_bangunan or "menengah" in t_bangunan: p_bangunan = bu["P4"]
    else: p_bangunan = bu["P5"]
    skor += p_bangunan

    # 11. Sumber Air
    t_air = str(row.get("Sumber Air", "")).lower()
    if any(w in t_air for w in ["mata air", "sungai", "danau", "waduk", "hujan"]): p_air = bu["P1"]
    elif "sumur gali" in t_air or "terlindung" in t_air: p_air = bu["P2"]
    elif "bor" in t_air or "pompa" in t_air or "isi ulang" in t_air: p_air = bu["P3"]
    else: p_air = bu["P4"]
    skor += p_air

    # 12. MCK
    t_mck = str(row.get("MCK", "")).lower()
    if "berbagi" in t_mck: p_mck = bu["P1"]
    elif "diluar" in t_mck: p_mck = bu["P2"]
    else: p_mck = bu["P3"]
    skor += p_mck

    detail["Rumah & Sanitasi"] = p_rumah + p_listrik + p_tanah + p_bangunan + p_air + p_mck

    # 13. Prestasi Siswa
    t_prestasi = str(row.get("Prestasi Siswa", "")).lower()
    if "nasional" in t_prestasi: p_prestasi = bu["P1"]
    elif "provinsi" in t_prestasi or "provensi" in t_prestasi: p_prestasi = bu["P2"]
    elif "kabupaten" in t_prestasi or "kota" in t_prestasi: p_prestasi = bu["P3"]
    elif "sekolah" in t_prestasi: p_prestasi = bu["P4"]
    else: p_prestasi = bu["P5"]
    skor += p_prestasi

    # 14. Jumlah Tanggungan
    t_tanggungan = str(row.get("Jumlah Tanggungan", "")).lower().strip()
    if ">6" in t_tanggungan or "6" in t_tanggungan: p_tanggungan = bu["P1"]
    elif "5" in t_tanggungan: p_tanggungan = bu["P2"]
    elif "4" in t_tanggungan: p_tanggungan = bu["P3"]
    elif "3" in t_tanggungan: p_tanggungan = bu["P4"]
    elif "2" in t_tanggungan: p_tanggungan = bu["P5"]
    else: p_tanggungan = bu["P6"]
    skor += p_tanggungan

    detail["Prestasi & Tanggungan"] = p_prestasi + p_tanggungan
        # 15. Jarak Pusat Kota (KM)
    try:
        jarak = float(row.get("Jarak Pusat Kota (KM)", 0))
    except (ValueError, TypeError):
        jarak = 0

    if jarak > 30:
        p_jarak = bu["P1"]
    elif jarak >= 21:
        p_jarak = bu["P2"]
    elif jarak >= 11:
        p_jarak = bu["P3"]
    elif jarak >= 5:
        p_jarak = bu["P4"]
    elif jarak > 0:
        p_jarak = bu["P5"]
    else:
        p_jarak = 0

    skor += p_jarak
    detail["Jarak Pusat Kota"] = p_jarak

    # ANALISIS SENSITIVITAS FDSS
    if scenario == "ekonomi":
        for kunci, faktor in [
            ("Pekerjaan Ortu", 1.50),
            ("Penghasilan Ortu", 1.50),
            ("No. KIP", 0.70),
            ("No. KKS", 0.70)
        ]:
            nilai_lama = detail[kunci]
            detail[kunci] = nilai_lama * faktor
            skor += detail[kunci] - nilai_lama

    elif scenario == "wilayah":
        nilai_lama = detail["Jarak Pusat Kota"]
        detail["Jarak Pusat Kota"] = nilai_lama * 2.00
        skor += detail["Jarak Pusat Kota"] - nilai_lama   
    
    # ANALISIS SENSITIVITAS FDSS
    if scenario == "ekonomi":
        for kunci, faktor in [
            ("Pekerjaan Ortu", 1.50),
            ("Penghasilan Ortu", 1.50),
            ("No. KIP", 0.70),
            ("No. KKS", 0.70)
        ]:
            nilai_lama = detail[kunci]
            detail[kunci] = nilai_lama * faktor
            skor += detail[kunci] - nilai_lama

    elif scenario == "wilayah":
        nilai_lama = detail["Jarak Pusat Kota"]
        detail["Jarak Pusat Kota"] = nilai_lama * 2.00
        skor += detail["Jarak Pusat Kota"] - nilai_lama

    if gagal_mutlak:
        indeks_fuzzy = 0.0
        kategori_fdss = "TIDAK MEMENUHI SYARAT"
    else:
        # Empat dimensi penilaian
        dimensi = np.array([
            detail["Aktif DTSEN"] + detail["Desil DTSEN"] +
            detail["No. KIP"] + detail["No. KKS"],

            detail["Pekerjaan Ortu"] +
            detail["Penghasilan Ortu"],

            detail["Rumah & Sanitasi"],

            detail["Prestasi & Tanggungan"] +
            detail["Jarak Pusat Kota"]
        ], dtype=float)

        # Normalisasi masing-masing dimensi
        batas_maks = np.array([450, 120, 85, 90], dtype=float)
        nilai = np.clip(dimensi / batas_maks, 0, 1)

        # Fungsi keanggotaan fuzzy
        x = np.linspace(0, 1, 101)

        sangat_layak = trapmf(x, 0.65, 0.80, 1.0, 1.0)
        layak = trimf(x, 0.35, 0.60, 0.85)
        dipertimbangkan = trimf(x, 0.15, 0.35, 0.60)
        kurang_layak = trapmf(x, 0.0, 0.0, 0.20, 0.40)

        # Agregasi empat dimensi
        rata_rata = float(np.mean(nilai))

        derajat = np.array([
            np.interp(rata_rata, x, kurang_layak),
            np.interp(rata_rata, x, dipertimbangkan),
            np.interp(rata_rata, x, layak),
            np.interp(rata_rata, x, sangat_layak)
        ])

         # Agregasi fuzzy menggunakan metode Mamdani
        output_fuzzy = np.maximum(
            np.maximum(
                derajat[0] * kurang_layak,
                derajat[1] * dipertimbangkan
            ),
            np.maximum(
                derajat[2] * layak,
                derajat[3] * sangat_layak
            )
        )

        # Defuzzifikasi menggunakan metode Centroid
        indeks_fuzzy = centroid_defuzzification(x, output_fuzzy)
        indeks_fuzzy = float(np.clip(indeks_fuzzy, 0, 1))

        if indeks_fuzzy >= 0.75:
            kategori_fdss = "SANGAT LAYAK"
        elif indeks_fuzzy >= 0.55:
            kategori_fdss = "LAYAK"
        elif indeks_fuzzy >= 0.40:
            kategori_fdss = "DIPERTIMBANGKAN"
        else:
            kategori_fdss = "KURANG LAYAK"
    return {
        "Skor_Pakar": skor,
        "Indeks_Fuzzy": round(indeks_fuzzy, 4),
        "Kategori_Keputusan": kategori_fdss,
        "Flag_Gugur": gagal_mutlak,
        "Keterangan": "; ".join(alasan_gugur) if alasan_gugur else "Memenuhi Syarat Administratif",
        "Detail_Poin": detail
    }
