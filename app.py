import os
import io
import json
import time
import sqlite3
import hashlib
from datetime import datetime
import pandas as pd
import numpy as np
from scipy.stats import spearmanr
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from fdss_engine import load_rules, evaluate_applicant

# ==============================================================================
# KONFIGURASI HALAMAN & GAYA ANTARMUKA PROFESIONAL
# ==============================================================================
st.set_page_config(
    page_title="SPK KIP Kuliah - Universitas Lembah Dempo",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --green: #087F5B;
    --dark-green: #064E3B;
    --gold: #D6A84F;
    --background: #F3F8F5;
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: var(--background);
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #064E3B, #087F5B);
}

[data-testid="stSidebar"] * {
    color: #FFFFFF;
}

/* Judul halaman */
h1, h2, h3 {
    color: #064E3B;
    font-weight: 800;
}

/* Header utama */
.hero-header {
    background: linear-gradient(120deg, #064E3B, #10A37F);
    padding: 32px;
    border-radius: 20px;
    color: white;
    margin-bottom: 25px;
    border-bottom: 5px solid #D6A84F;
    box-shadow: 0 10px 25px rgba(6,78,59,0.15);
}

.hero-header h1 {
    color: white;
    font-size: 29px;
    font-weight: 800;
}

.hero-header p {
    color: #D1FAE5;
}

/* Kartu statistik */
.kpi-card {
    background: white;
    padding: 24px;
    border-radius: 18px;
    border: 1px solid #DDEBE3;
    border-top: 4px solid #087F5B;
    box-shadow: 0 5px 15px rgba(6,78,59,0.06);
    text-align: left;
}

.kpi-card span {
    color: #64748B;
    font-size: 13px;
    font-weight: 700;
}

.kpi-card h2 {
    color: #087F5B;
    font-size: 32px;
    font-weight: 800;
    margin-top: 8px;
}

/* Tombol */
.stButton > button {
    background: #087F5B;
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: 700;
    padding: 10px 18px;
}

.stButton > button:hover {
    background: #064E3B;
    color: white;
}

/* Tabel */
[data-testid="stDataFrame"],
[data-testid="stTable"] {
    border-radius: 14px;
    border: 1px solid #DDEBE3;
    overflow: hidden;
}

/* Input */
input, textarea {
    border-radius: 10px !important;
}

/* Garis pemisah */
hr {
    border-color: #DDEBE3;
}
/* Memperjelas tulisan halaman utama */
.stApp,
.stApp p,
.stApp label,
.stApp [data-testid="stMarkdownContainer"] p {
    color: #263238;
}

.stApp h1,
.stApp h2,
.stApp h3 {
    color: #064E3B;
}

/* Tulisan pada kartu */
.kpi-card span {
    color: #64748B;
}

.kpi-card h2 {
    color: #087F5B;
}
[data-testid="stSidebar"] * {
    color: #FFFFFF !important;
}

[data-testid="stSidebar"] label,
[data-testid="stSidebar"] p {
    color: #E2F5EC !important;
}

</style>
""", unsafe_allow_html=True)

# ==============================================================================
# DATABASE RELASIONAL REAL-TIME (5 TABEL + WAL MODE)
# ==============================================================================
DB_FILE = "data_kip_persisten.db"

def hash_pwd(pwd):
    return hashlib.sha256(pwd.encode("utf-8")).hexdigest()

def get_db_connection():
    conn = sqlite3.connect(DB_FILE, timeout=30, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    return conn

def backup_database():
    import os
    import io
    import sqlite3

    if not os.path.exists(DB_FILE):
        st.error("File database tidak ditemukan.")
        return

    conn_backup = sqlite3.connect(":memory:")
    conn_asli = get_db_connection()

    conn_asli.backup(conn_backup)
    conn_asli.close()

    hasil = io.BytesIO()
    conn_backup.serialize()
    hasil.write(conn_backup.serialize())
    conn_backup.close()

    hasil.seek(0)

    st.download_button(
        label="Unduh Cadangan Database",
        data=hasil,
        file_name="backup_database_kip.db",
        mime="application/octet-stream"
    )

def init_database():
    conn = get_db_connection()
    c = conn.cursor()

    c.execute("""
        CREATE TABLE IF NOT EXISTS users (
            user_id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            nama_lengkap TEXT NOT NULL,
            role TEXT NOT NULL CHECK(role IN ('admin', 'operator', 'pendaftar')),
            no_pendaftaran TEXT,
            created_at TEXT
        )
    """)
    c.execute("""
        CREATE TABLE IF NOT EXISTS calon_pendaftar (
            no_pendaftaran TEXT PRIMARY KEY,
            nik TEXT,
            nama_siswa TEXT NOT NULL,
            asal_sekolah TEXT,
            prodi TEXT,
            aktif_dtsen TEXT,
            desil_dtsen TEXT,
            no_kip TEXT,
            no_kks TEXT,
            pekerjaan_ayah TEXT,
            pekerjaan_ibu TEXT,
            penghasilan_ayah TEXT,
            penghasilan_ibu TEXT,
            kepemilikan_rumah TEXT,
            sumber_listrik TEXT,
            luas_tanah TEXT,
            luas_bangunan TEXT,
            sumber_air TEXT,
            mck TEXT,
            prestasi_siswa TEXT,
            jumlah_tanggungan TEXT,
            status_verifikasi TEXT DEFAULT 'Menunggu Verifikasi',
            catatan_operator TEXT DEFAULT '',
            updated_at TEXT
        )
    """)
    c.execute("""
        CREATE TABLE IF NOT EXISTS hasil_evaluasi_fdss (
            eval_id INTEGER PRIMARY KEY AUTOINCREMENT,
            no_pendaftaran TEXT UNIQUE,
            skor_pakar REAL,
            indeks_fuzzy REAL,
            kategori_keputusan TEXT,
            flag_gugur INTEGER,
            keterangan TEXT,
            rincian_json TEXT,
            evaluated_at TEXT
        )
    """)
    c.execute("""
        CREATE TABLE IF NOT EXISTS calon_penerima (
            nominasi_id INTEGER PRIMARY KEY AUTOINCREMENT,
            no_pendaftaran TEXT UNIQUE,
            nama_siswa TEXT,
            prodi TEXT,
            indeks_fuzzy REAL,
            peringkat_prodi INTEGER,
            diverifikasi_oleh TEXT,
            tanggal_nominasi TEXT,
            status_rekomendasi TEXT DEFAULT 'Direkomendasikan'
        )
    """)
    c.execute("""
        CREATE TABLE IF NOT EXISTS penetapan_final (
            sk_id INTEGER PRIMARY KEY AUTOINCREMENT,
            nomor_sk TEXT,
            no_pendaftaran TEXT UNIQUE,
            nama_siswa TEXT,
            asal_sekolah TEXT,
            prodi TEXT,
            indeks_fuzzy REAL,
            status_penetapan TEXT DEFAULT 'DITETAPKAN SEBAGAI PENERIMA KIP KULIAH',
            ditetapkan_oleh TEXT,
            tanggal_penetapan TEXT
        )
    """)

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    c.execute("INSERT OR IGNORE INTO users (username, password_hash, nama_lengkap, role, no_pendaftaran, created_at) VALUES (?, ?, ?, 'admin', NULL, ?)",
              ("admin", hash_pwd("adminunived2026"), "Administrator Utama SPK Unived", now_str))
    c.execute("INSERT OR IGNORE INTO users (username, password_hash, nama_lengkap, role, no_pendaftaran, created_at) VALUES (?, ?, ?, 'operator', NULL, ?)",
              ("operator", hash_pwd("unived2026"), "Operator Seleksi Kemahasiswaan", now_str))

    conn.commit()
    conn.close()

init_database()
cfg = load_rules("rules_config.json")

# Session State Login & Real-Time Sync
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
    st.session_state.user_role = "publik"
    st.session_state.username = ""
    st.session_state.nama_lengkap = "Pengunjung Publik"
    st.session_state.no_pendaftaran = None
if "last_sync" not in st.session_state:
    st.session_state.last_sync = datetime.now().strftime("%H:%M:%S")

# ==============================================================================
# BANNER UTAMA DENGAN INDIKATOR REAL-TIME
# ==============================================================================
st.markdown(f"""
<div class="hero-header">
    <div class="realtime-pill">🟢 REAL-TIME DATABASE SYNC • Terakhir Sinkron: {datetime.now().strftime('%d %b %Y %H:%M:%S')} WIB</div>
    <h1>🎓 Sistem Pendukung Keputusan Seleksi KIP Kuliah</h1>
    <p><b>Universitas Lembah Dempo</b> • Metode <i>Fuzzy Decision Support System (FDSS)</i> & Sistem Pakar Terstruktur</p>
</div>
""", unsafe_allow_html=True)

# ==============================================================================
# SIDEBAR: NAVIGASI & KONTROL REAL-TIME
# ==============================================================================
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3135/3135715.png", width=68)
    if st.session_state.logged_in:
        role_color = {"admin": "#DC2626", "operator": "#2563EB", "pendaftar": "#059669"}.get(st.session_state.user_role, "#475569")
        st.markdown(f"<span class='role-badge' style='background:{role_color}; color:white;'>AKSES: {st.session_state.user_role.upper()}</span>", unsafe_allow_html=True)
        st.markdown(f"**{st.session_state.nama_lengkap}**")
        if st.button("🚪 Keluar (Logout)", use_container_width=True):
            st.session_state.logged_in = False
            st.session_state.user_role = "publik"
            st.session_state.username = ""
            st.session_state.nama_lengkap = "Pengunjung Publik"
            st.session_state.no_pendaftaran = None
            st.rerun()
    else:
        st.markdown("<span class='role-badge' style='background:#475569; color:white;'>AKSES: PUBLIKASI UMUM</span>", unsafe_allow_html=True)
        st.caption("Silakan login untuk mengakses portal Calon Pendaftar, Operator, atau Admin.")

    st.divider()
    nav_options = ["🌐 Publikasi Umum & Analitik Data"]
    if not st.session_state.logged_in:
        nav_options.append("🔐 Login / Registrasi Akun")
    elif st.session_state.user_role == "pendaftar":
        nav_options.append("🎓 Portal Calon Pendaftar KIP")
    elif st.session_state.user_role == "operator":
        nav_options.append("📋 Portal Operator Seleksi")
    elif st.session_state.user_role == "admin":
        nav_options.extend(["🛡️ Portal Administrator", "📋 Portal Operator Seleksi"])

    selected_portal = st.radio("Navigasi Antarmuka:", nav_options)

    st.divider()
    st.markdown("**⚡ Kontrol Sinkronisasi Real-Time**")
    live_auto_refresh = st.toggle("Aktifkan Auto-Refresh (Setiap 10 Detik)", value=False)
    if st.button("🔄 Sinkronkan Data Sekarang", use_container_width=True):
        st.session_state.last_sync = datetime.now().strftime("%H:%M:%S")
        st.rerun()
    st.caption(f"Engine: FDSS `v{cfg['version']}` | SQLite WAL Active")


# ==============================================================================
# PORTAL 1: PUBLIKASI UMUM & ANALITIK VISUAL MENDALAM
# ==============================================================================
if selected_portal == "🌐 Publikasi Umum & Analitik Data":
    conn = get_db_connection()
    df_pendaftar_pub = pd.read_sql_query("SELECT * FROM calon_pendaftar", conn)
    df_final_pub = pd.read_sql_query("SELECT * FROM penetapan_final ORDER BY indeks_fuzzy DESC", conn)
    conn.close()

   
    # =====================================================
    # PORTAL INFORMASI DAN TRANSPARANSI KIP KULIAH
    # =====================================================

    
    # =====================================================
    # PORTAL INFORMASI DAN TRANSPARANSI KIP KULIAH
    # =====================================================

    st.subheader("📢 Portal Informasi & Transparansi Seleksi KIP Kuliah")

    k1, k2, k3, k4 = st.columns(4)

    with k1:
        st.markdown(
            f"<div class='kpi-card'><span>Total Pendaftar Masuk</span><h2>{len(df_pendaftar_pub)}</h2></div>",
            unsafe_allow_html=True
        )

    with k2:
        terverif = (
            len(df_pendaftar_pub[
                df_pendaftar_pub["status_verifikasi"] == "Terverifikasi"
            ])
            if not df_pendaftar_pub.empty else 0
        )
        st.markdown(
            f"<div class='kpi-card'><span>Berkas Terverifikasi</span><h2 style='color:#2563EB;'>{terverif}</h2></div>",
            unsafe_allow_html=True
        )

    with k3:
        ditetapkan = len(df_final_pub)
        st.markdown(
            f"<div class='kpi-card'><span>Penerima Ditetapkan SK</span><h2 style='color:#059669;'>{ditetapkan}</h2></div>",
            unsafe_allow_html=True
        )

    with k4:
        prodi_count = (
            df_pendaftar_pub["prodi"].nunique()
            if not df_pendaftar_pub.empty else 0
        )
        st.markdown(
            f"<div class='kpi-card'><span>Program Studi Terlibat</span><h2 style='color:#D97706;'>{prodi_count}</h2></div>",
            unsafe_allow_html=True
        )

    st.markdown("<br>", unsafe_allow_html=True)

    tab_sk, tab_grafik, tab_cek = st.tabs([
        "🏆 Pengumuman Hasil Penetapan Final (SK)",
        "📊 Visualisasi & Penjelasan Detail Analisis Data",
        "🔎 Cek Status Kelulusan Cepat"
    ])

    # =====================================================
    # TAB 1: PENGUMUMAN SK
    # =====================================================

    with tab_sk:

        st.markdown(
            "#### Daftar Resmi Penerima Bantuan Pendidikan KIP Kuliah Universitas Lembah Dempo"
        )

        if df_final_pub.empty:

            st.info(
                "Pengumuman penetapan final SK Rektor belum dipublikasikan oleh Administrator."
            )

        else:

            kolom_sk = [
                "nomor_sk",
                "no_pendaftaran",
                "nama_siswa",
                "asal_sekolah",
                "prodi",
                "indeks_fuzzy",
                "status_penetapan",
                "tanggal_penetapan"
            ]

            df_tampil_sk = df_final_pub[kolom_sk].copy()

            df_tampil_sk.insert(
                0,
                "No",
                range(1, len(df_tampil_sk) + 1)
            )

            st.dataframe(
                df_tampil_sk,
                use_container_width=True,
                hide_index=True
            )

    # =====================================================
    # TAB 2: VISUALISASI DAN ANALISIS
    # =====================================================

    with tab_grafik:

        if not df_pendaftar_pub.empty:

            conn_viz = get_db_connection()

            df_viz_full = pd.read_sql_query("""
                SELECT
                    p.no_pendaftaran,
                    p.nama_siswa,
                    p.prodi,
                    p.desil_dtsen,
                    p.aktif_dtsen,
                    e.skor_pakar,
                    e.indeks_fuzzy,
                    e.kategori_keputusan,
                    e.keterangan
                FROM calon_pendaftar p
                LEFT JOIN hasil_evaluasi_fdss e
                    ON p.no_pendaftaran = e.no_pendaftaran
            """, conn_viz)

            conn_viz.close()
            
            if not df_viz_full.empty:

                st.markdown(
                    "#### 📈 Analitik Visual & Penjelasan Akademik Mendalam Metode FDSS"
                )

                st.info(
                    "Grafik menampilkan ringkasan hasil analisis data pendaftar KIP Kuliah."
                )

                total_n = len(df_viz_full)

                prodi_counts = df_viz_full["prodi"].value_counts()
                desil_counts = df_viz_full["desil_dtsen"].value_counts()

                mean_fuzzy = df_viz_full["indeks_fuzzy"].mean()
                median_fuzzy = df_viz_full["indeks_fuzzy"].median()

                std_fuzzy = (
                    df_viz_full["indeks_fuzzy"].std()
                    if total_n > 1 else 0.0
                )

                layak_total = len(
                    df_viz_full[
                        df_viz_full["kategori_keputusan"].isin(
                            ["SANGAT LAYAK", "LAYAK"]
                        )
                    ]
                )

                layak_pct = round(
                    layak_total / total_n * 100, 1
                )

                st.markdown("### Ringkasan Statistik")

                m1, m2, m3, m4 = st.columns(4)

                m1.metric("Total Pendaftar", total_n)
                m2.metric("Rata-rata Indeks FDSS", f"{mean_fuzzy:.4f}")
                m3.metric("Median Indeks FDSS", f"{median_fuzzy:.4f}")
                m4.metric("Persentase Layak", f"{layak_pct}%")

                st.write(
                    f"Standar deviasi indeks fuzzy: {std_fuzzy:.4f}"
                )

                st.markdown("### Sebaran Program Studi")
                st.bar_chart(prodi_counts)

                st.markdown("### Sebaran Desil DTSEN")
                st.bar_chart(desil_counts)

                st.markdown("### Distribusi Kategori Keputusan FDSS")

                kategori_counts = (
                    df_viz_full["kategori_keputusan"].value_counts()
                )

                st.bar_chart(kategori_counts)

                st.markdown("### Hubungan Skor Pakar dan Indeks Fuzzy")

                df_scatter = df_viz_full.dropna(
                    subset=["skor_pakar", "indeks_fuzzy"]
                )

                if not df_scatter.empty:

                    fig_scatter = px.scatter(
                        df_scatter,
                        x="skor_pakar",
                        y="indeks_fuzzy",
                        color="kategori_keputusan",
                        hover_data=[
                            "nama_siswa",
                            "prodi",
                            "desil_dtsen"
                        ],
                        title="Korelasi Skor Pakar vs Indeks Defuzzifikasi"
                    )

                    st.plotly_chart(
                        fig_scatter,
                        use_container_width=True
                    )

                else:

                    st.info("Data skor FDSS belum tersedia.")

            else:

                st.warning("Data analisis belum tersedia.")

        else:

            st.warning("Data pendaftar masih kosong.")

    # =====================================================
    # TAB 3: CEK STATUS PENDAFTAR
    # =====================================================

    with tab_cek:

        cari_no = st.text_input(
            "Masukkan Nomor Pendaftaran KIP Anda:",
            placeholder="Contoh: KIP2026-0001"
        )

        if st.button("🔍 Periksa Status Seleksi"):

            if not cari_no.strip():

                st.warning(
                    "Silakan masukkan nomor pendaftaran terlebih dahulu."
                )

            else:

                conn = get_db_connection()

                df_cek = pd.read_sql_query("""
                    SELECT
                        p.no_pendaftaran,
                        p.nama_siswa,
                        p.prodi,
                        p.status_verifikasi,
                        e.skor_pakar,
                        e.indeks_fuzzy,
                        e.kategori_keputusan,
                        f.status_penetapan,
                        f.nomor_sk
                    FROM calon_pendaftar p
                    LEFT JOIN hasil_evaluasi_fdss e
                        ON p.no_pendaftaran = e.no_pendaftaran
                    LEFT JOIN penetapan_final f
                        ON p.no_pendaftaran = f.no_pendaftaran
                    WHERE p.no_pendaftaran = ?
                """, conn, params=(cari_no.strip(),))

                conn.close()

                if df_cek.empty:

                    st.error(
                        "Nomor pendaftaran tidak ditemukan dalam database."
                    )

                else:

                    r = df_cek.iloc[0]

                    st.success(
                        f"Ditemukan: {r['nama_siswa']} ({r['prodi']})"
                    )

                    c_s1, c_s2, c_s3 = st.columns(3)

                    c_s1.metric(
                        "Status Verifikasi Berkas",
                        str(r["status_verifikasi"])
                    )

                    indeks = (
                        f"{r['indeks_fuzzy']:.4f}"
                        if pd.notna(r["indeks_fuzzy"])
                        else "Belum dievaluasi"
                    )

                    kategori = (
                        str(r["kategori_keputusan"])
                        if pd.notna(r["kategori_keputusan"])
                        else "Belum dievaluasi"
                    )

                    c_s2.metric(
                        "Indeks Kelayakan FDSS",
                        indeks
                    )

                    status_sk = (
                        str(r["status_penetapan"])
                        if pd.notna(r["status_penetapan"])
                        else "Dalam Proses Seleksi"
                    )

                    c_s3.metric(
                        "Status Penetapan Final",
                        status_sk
                    )

                    if pd.notna(r["nomor_sk"]):

                        st.info(
                            f"Nomor SK Penetapan: {r['nomor_sk']}"
                        )

                    st.write("Kategori Keputusan:", kategori)


# ==============================================================================
# PORTAL 2: LOGIN & REGISTRASI AKUN
# ==============================================================================
elif selected_portal == "🔐 Login / Registrasi Akun":
    col_l1, col_l2 = st.columns(2)
    with col_l1:
        st.subheader("🔑 Masuk ke Sistem")
        with st.form("form_login_sistem"):
            in_user = st.text_input("Username / Nomor Pendaftaran")
            in_pass = st.text_input("Password", type="password")
            btn_login = st.form_submit_button("Masuk Sekarang", use_container_width=True)

        if btn_login:
            conn = get_db_connection()
            cur = conn.cursor()
            cur.execute("SELECT username, nama_lengkap, role, no_pendaftaran FROM users WHERE username = ? AND password_hash = ?",
                        (in_user.strip(), hash_pwd(in_pass)))
            user_row = cur.fetchone()
            conn.close()

            if user_row:
                st.session_state.logged_in = True
                st.session_state.username = user_row[0]
                st.session_state.nama_lengkap = user_row[1]
                st.session_state.user_role = user_row[2]
                st.session_state.no_pendaftaran = user_row[3]
                st.rerun()
            else:
                st.error("Username atau password salah.")

    with col_l2:
        st.subheader("📝 Buat Akun Calon Pendaftar Baru")
        with st.form("form_registrasi_pendaftar"):
            reg_nama = st.text_input("Nama Lengkap Sesuai Ijazah/KTP")
            reg_nik = st.text_input("NIK (16 Digit)")
            reg_pass = st.text_input("Buat Password Akun", type="password")
            btn_reg = st.form_submit_button("Daftar & Dapatkan Nomor Pendaftaran", use_container_width=True)

        if btn_reg:
            if not reg_nama.strip() or not reg_pass.strip():
                st.error("Nama lengkap dan password wajib diisi.")
            else:
                conn = get_db_connection()
                cur = conn.cursor()
                cur.execute("SELECT COUNT(*) FROM calon_pendaftar")
                urut = cur.fetchone()[0] + 1
                no_pend_baru = f"KIP2026-{str(urut).zfill(4)}"
                now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

                cur.execute("""
                    INSERT INTO users (username, password_hash, nama_lengkap, role, no_pendaftaran, created_at)
                    VALUES (?, ?, ?, 'pendaftar', ?, ?)
                """, (no_pend_baru, hash_pwd(reg_pass), reg_nama.strip(), no_pend_baru, now_str))

                cur.execute("""
                    INSERT INTO calon_pendaftar (no_pendaftaran, nik, nama_siswa, status_verifikasi, updated_at)
                    VALUES (?, ?, ?, 'Belum Melengkapi Biodata', ?)
                """, (no_pend_baru, reg_nik.strip(), reg_nama.strip(), now_str))

                conn.commit()
                conn.close()
                st.success(f"Registrasi berhasil! Nomor Pendaftaran (Username) Anda: **{no_pend_baru}**. Silakan login di panel sebelah kiri.")


# ==============================================================================
# PORTAL 3: KHUSUS CALON PENDAFTAR KIP KULIAH
# ==============================================================================
elif selected_portal == "🎓 Portal Calon Pendaftar KIP":
    no_pend = st.session_state.no_pendaftaran
    st.subheader(f"🎓 Portal Mahasiswa Calon Penerima KIP Kuliah • ID: `{no_pend}`")

    conn = get_db_connection()
    df_me = pd.read_sql_query("SELECT * FROM calon_pendaftar WHERE no_pendaftaran = ?", conn, params=(no_pend,))
    df_eval_me = pd.read_sql_query("SELECT * FROM hasil_evaluasi_fdss WHERE no_pendaftaran = ?", conn, params=(no_pend,))
    df_sk_me = pd.read_sql_query("SELECT * FROM penetapan_final WHERE no_pendaftaran = ?", conn, params=(no_pend,))
    conn.close()

    me = df_me.iloc[0] if not df_me.empty else {}

    tab_biodata, tab_hasil_saya = st.tabs(["📝 Lengkapi / Perbarui Formulir KIP Kuliah", "📊 Hasil Evaluasi FDSS & Status SK Saya"])

    with tab_biodata:
        with st.form("form_lengkapi_kip"):
            c1, c2, c3 = st.columns(3)
            with c1:
                nama_s = st.text_input("Nama Lengkap", value=me.get("nama_siswa", st.session_state.nama_lengkap))
                nik_s = st.text_input("NIK", value=str(me.get("nik") or ""))
                sekolah_s = st.text_input("Asal Sekolah", value=str(me.get("asal_sekolah") or ""))
                prodi_s = st.selectbox("Pilihan Program Studi", ["Informatika", "Sistem Informasi", "Manajemen", "Akuntansi", "Bisnis Digital"])
                dtsen_s = st.selectbox("Status Aktif DTSEN", ["Aktif", "Tidak Aktif"])
                desil_s = st.selectbox("Desil DTSEN", ["Desil 1", "Desil 2", "Desil 3", "Desil 4", "Desil 5", "Desil 6", "Desil 7", "Desil 8", "Desil 9", "Desil 10", "Tidak Terdaftar"])
                kip_s = st.text_input("No. KIP (Isi '-' jika tidak ada)", value=str(me.get("no_kip") or "-"))
                kks_s = st.text_input("No. KKS (Isi '-' jika tidak ada)", value=str(me.get("no_kks") or "-"))

            with c2:
                pk_list = [
                    "Belum / Tidak Bekerja", "Ibu Rumah Tangga", "Buruh Harian Lepas", "Buruh Tani / Perkebunan",
                    "Buruh Nelayan / Perikanan", "Buruh Peternakan", "Pembantu Rumah Tangga",
                    "Tukang Gigi", "Tabib", "Paraji", "Mekanik", "Sopir", "Tukang Listrik", "Tukang Batu",
                    "Tukang Kayu", "Tukang Las / Pandai Besi", "Tukang Sol Sepatu", "Tukang Jahit",
                    "Tukang Cukur", "Penata Rambut", "Penata Rias", "Penata Busana", "Seniman",
                    "Ustadz / Mubaligh", "Perdagangan", "Pedagang", "Petani / Pekebun", "Peternak",
                    "Nelayan / Perikanan", "Industri", "Konstruksi", "Transportasi", "Guru", "Perawat",
                    "Bidan", "Karyawan Swasta", "Karyawan Honorer", "Tenaga Tata Usaha", "Operator",
                    "Wartawan", "Pensiunan"
                ]
                pk_ayah = st.selectbox("Pekerjaan Ayah", [p for p in pk_list if p != "Ibu Rumah Tangga"])
                pk_ibu = st.selectbox("Pekerjaan Ibu", pk_list)
                ph_opts = [
                    "Tidak Berpenghasilan", "< Rp 1.000.000 / bulan",
                    "Rp 1.000.000 – Rp 2.500.000 / bulan", "Rp 2.500.001 – Rp 4.000.000 / bulan",
                    "> Rp 4.000.000 / bulan"
                ]
                ph_ayah = st.selectbox("Tingkat Penghasilan Ayah", ph_opts)
                ph_ibu = st.selectbox("Tingkat Penghasilan Ibu", ph_opts)
                tanggungan_s = st.selectbox("Jumlah Tanggungan", [">6", "5", "4", "3", "2", "1"])
            
                prestasi_s = st.selectbox("Prestasi Siswa", ["Tingkat Nasional", "Tingkat Provinsi", "Tingkat Kabupaten/Kota", "Tingkat Sekolah", "Tidak Ada Prestasi"])

            with c3:
                rumah_s = st.selectbox("Kepemilikan Rumah", ["Bebas Sewa / Menumpang", "Kontrak / Sewa", "Milik Sendiri", "Rumah Dinas"])
                listrik_s = st.selectbox("Sumber Listrik", ["Tidak Ada Listrik", "Menumpang (Sambungan dari pihak lain)", "Genset / Mandiri", "PLN"])
                tanah_s = st.selectbox("Luas Tanah", ["Tidak Memiliki Tanah (0 M2)", "Sangat Sempit / Padat (< 50 M2)", "Sederhana / Standar Subsidi (50-100 M2)", "Menengah Luas (101-200 M2)", "Sangat Luas (> 200 M2)"])
                bangunan_s = st.selectbox("Sumber / Luas Bangunan", ["Sangat Sempit / Hunian Darurat (< 21 M2)", "Kecil / Standar MBR (21 - 36 M2)", "Sederhana Menengah (37-60 M2)", "Menengah Luas (61-100 M2)", "Besar (> 100 M2)"])
                air_s = st.selectbox("Sumber Air", ["Mata Air", "Sungai / Danau / Waduk", "Air Hujan", "Sumur Gali Terlindung", "Sumur Gali Tidak Terlindung", "Sumur Bor / Pompa Listrik", "Air Isi Ulang (Depot)", "Air Kemasan Bermerek", "Leding / PDAM"])
                mck_s = st.selectbox("MCK", ["Berbagi Pakai", "Kepemilikan Sendiri Diluar", "Kepemilikan Sendiri Didalam"])

            btn_simpan_mhs = st.form_submit_button("💾 Simpan Data & Hitung Kelayakan FDSS Secara Real-Time", use_container_width=True)

        if btn_simpan_mhs:
            payload = {
                "Aktif DTSEN": dtsen_s, "Desil DTSEN": desil_s, "No. KIP": kip_s, "No. KKS": kks_s,
                "Pekerjaan Ayah": pk_ayah, "Pekerjaan Ibu": pk_ibu,
                "Penghasilan Ayah": ph_ayah, "Penghasilan Ibu": ph_ibu,
                "Kepemilikan Rumah": rumah_s, "Sumber Listrik": listrik_s,
                "Luas Tanah": tanah_s, "Luas Bangunan": bangunan_s,
                "Sumber Air": air_s, "MCK": mck_s,
                "Prestasi Siswa": prestasi_s, "Jumlah Tanggungan": tanggungan_s
            }
            res = evaluate_applicant(payload, cfg)
            now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            conn = get_db_connection()
            conn.execute("""
                INSERT OR REPLACE INTO calon_pendaftar (
                    no_pendaftaran, nik, nama_siswa, asal_sekolah, prodi, aktif_dtsen, desil_dtsen,
                    no_kip, no_kks, pekerjaan_ayah, pekerjaan_ibu, penghasilan_ayah, penghasilan_ibu,
                    kepemilikan_rumah, sumber_listrik, luas_tanah, luas_bangunan, sumber_air, mck,
                    prestasi_siswa, jumlah_tanggungan, status_verifikasi, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'Menunggu Verifikasi', ?)
            """, (
                no_pend, nik_s, nama_s, sekolah_s, prodi_s, dtsen_s, desil_s, kip_s, kks_s,
                pk_ayah, pk_ibu, ph_ayah, ph_ibu, rumah_s, listrik_s, tanah_s, bangunan_s,
                air_s, mck_s, prestasi_s, tanggungan_s, now_str
            ))
            conn.execute("""
                INSERT OR REPLACE INTO hasil_evaluasi_fdss (
                    no_pendaftaran, skor_pakar, indeks_fuzzy, kategori_keputusan,
                    flag_gugur, keterangan, rincian_json, evaluated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                no_pend, res["Skor_Pakar"], res["Indeks_Fuzzy"], res["Kategori_Keputusan"],
                1 if res["Flag_Gugur"] else 0, res["Keterangan"], json.dumps(res["Detail_Poin"]), now_str
            ))
            conn.commit()
            conn.close()
            st.success("Data pendaftaran Anda telah tersimpan secara real-time di database dan dievaluasi oleh mesin FDSS!")
            st.rerun()

    with tab_hasil_saya:
        if df_eval_me.empty:
            st.info("Anda belum melengkapi biodata pengajuan KIP Kuliah.")
        else:
            ev = df_eval_me.iloc[0]
            col_m1, col_m2 = st.columns([1, 1.3])
            with col_m1:
                fig_gauge = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=float(ev["indeks_fuzzy"]),
                    domain={"x": [0, 1], "y": [0, 1]},
                    title={"text": f"Indeks Fuzzy ({ev['kategori_keputusan']})"},
                    gauge={
                        "axis": {"range": [0, 1]},
                        "bar": {"color": "#1E3E62"},
                        "steps": [
                            {"range": [0, 0.40], "color": "#FEE2E2"},
                            {"range": [0.40, 0.55], "color": "#FEF3C7"},
                            {"range": [0.55, 0.75], "color": "#DBEAFE"},
                            {"range": [0.75, 1.0], "color": "#D1FAE5"}
                        ]
                    }
                ))
                fig_gauge.update_layout(height=300, margin=dict(t=40, b=10))
                st.plotly_chart(fig_gauge, use_container_width=True)
                st.metric("Skor Pakar Total", f"{ev['skor_pakar']} Poin")
                st.info(f"**Status Verifikasi Operator:** {me.get('status_verifikasi', '-')}")

            with col_m2:
                rincian = json.loads(ev["rincian_json"])
                df_rad = pd.DataFrame({"Kriteria": list(rincian.keys()), "Poin": list(rincian.values())})
                fig_rad = px.line_polar(df_rad, r="Poin", theta="Kriteria", line_close=True, title="Profil Kontribusi Kriteria Anda")
                fig_rad.update_traces(fill="toself", line_color="#059669")
                fig_rad.update_layout(height=320)
                st.plotly_chart(fig_rad, use_container_width=True)

                dim_tertinggi = max(rincian, key=rincian.get) if rincian else "-"
                st.info(f"💡 **Diagnosis Otomatis Profil Anda:** Kontribusi bobot terbesar pada evaluasi Anda berasal dari dimensi **{dim_tertinggi}** ({rincian.get(dim_tertinggi, 0)} poin). Status validasi akhir: *{ev['keterangan']}*.")

            if not df_sk_me.empty:
                st.success(f"🎉 SELAMAT! Anda telah ditetapkan dalam SK Final Nomor **{df_sk_me.iloc[0]['nomor_sk']}** sebagai Penerima KIP Kuliah Universitas Lembah Dempo.")


# ==============================================================================
# PORTAL 4: KHUSUS OPERATOR SELEKSI
# ==============================================================================
elif selected_portal == "📋 Portal Operator Seleksi":
    st.subheader("📋 Portal Operator Verifikasi & Seleksi KIP Kuliah")
    tab_op1, tab_op2, tab_op3 = st.tabs([
        "✅ Verifikasi Berkas & Nominasi Calon Penerima",
        "📂 Import Massal Data Pendaftar (Excel)",
        "🏅 Daftar Calon Penerima Terverifikasi"
    ])

    with tab_op1:
        conn = get_db_connection()
        df_all_op = pd.read_sql_query("""
            SELECT p.no_pendaftaran, p.nama_siswa, p.asal_sekolah, p.prodi, p.desil_dtsen,
                   p.status_verifikasi, e.skor_pakar, e.indeks_fuzzy, e.kategori_keputusan, e.flag_gugur
            FROM calon_pendaftar p
            LEFT JOIN hasil_evaluasi_fdss e ON p.no_pendaftaran = e.no_pendaftaran
            ORDER BY e.flag_gugur ASC, e.indeks_fuzzy DESC
        """, conn)
        conn.close()

        st.write("PEMERIKSAAN STATUS PENDAFTAR")
        st.dataframe(
            df_all_op[
                ["no_pendaftaran", "nama_siswa",
                 "status_verifikasi", "flag_gugur"]
            ],
            use_container_width=True
        )
        st.dataframe(df_all_op, use_container_width=True, hide_index=True)

        if not df_all_op.empty:
            st.markdown("#### Form Verifikasi & Nominasi Kandidat")
            c_op1, c_op2, c_op3 = st.columns([1.2, 1, 1.5])
            with c_op1:
                pilih_id = st.selectbox("Pilih Nomor Pendaftaran:", df_all_op["no_pendaftaran"].tolist())
            with c_op2:
                status_v = st.selectbox("Keputusan Verifikasi:", ["Terverifikasi", "Berkas Tidak Valid", "Menunggu Verifikasi"])
            with c_op3:
                catatan_v = st.text_input("Catatan Verifikasi Lapangan/Berkas:", value="Dokumen fisik & DTSEN sesuai")
            if st.button("💾 Simpan Verifikasi & Masukkan ke Calon Penerima", use_container_width=True):
                row_sel = df_all_op[
                    df_all_op["no_pendaftaran"] == pilih_id
                ].iloc[0]

                now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                conn = get_db_connection()

                conn.execute("""
                    UPDATE calon_pendaftar
                    SET status_verifikasi = ?,
                        catatan_operator = ?,
                        updated_at = ?
                    WHERE no_pendaftaran = ?
                """, (status_v, catatan_v, now_str, pilih_id))

                # Hapus pendaftar yang tidak memenuhi syarat
                if status_v != "Terverifikasi" or int(row_sel["flag_gugur"]) != 0:
                    conn.execute(
                        "DELETE FROM calon_penerima WHERE no_pendaftaran = ?",
                        (pilih_id,)
                    )

                # Sinkronisasi seluruh pendaftar terverifikasi
                for _, kandidat in df_all_op.iterrows():

                    status_db = conn.execute(
                        """
                        SELECT status_verifikasi
                        FROM calon_pendaftar
                        WHERE no_pendaftaran = ?
                        """,
                        (kandidat["no_pendaftaran"],)
                    ).fetchone()

                    if (
                        status_db
                        and status_db[0] == "Terverifikasi"
                        and int(kandidat["flag_gugur"]) == 0
                    ):
                        conn.execute("""
                            INSERT OR REPLACE INTO calon_penerima (
                                no_pendaftaran, nama_siswa, prodi,
                                indeks_fuzzy, peringkat_prodi,
                                diverifikasi_oleh, tanggal_nominasi,
                                status_rekomendasi
                            ) VALUES (?, ?, ?, ?, 1, ?, ?, 'Direkomendasikan')
                        """, (
                            kandidat["no_pendaftaran"],
                            kandidat["nama_siswa"],
                            kandidat["prodi"],
                            float(kandidat["indeks_fuzzy"]),
                            st.session_state.username,
                            now_str
                        ))

                conn.commit()
                conn.close()

                st.success(
                    f"Status verifikasi untuk {pilih_id} berhasil diperbarui!"
                )
                st.rerun()
   
    with tab_op2:   
        st.subheader("💾 Cadangan Database")
        st.warning("Unduh cadangan sebelum melakukan perbaikan data.")

        if st.button("Buat Cadangan Database"):
           backup_database()
    
        conn = get_db_connection()

        # Menghitung jumlah data yang sudah tersimpan
        jumlah_data = pd.read_sql_query(
            "SELECT COUNT(*) AS total FROM calon_pendaftar",
            conn
        )

        jumlah_nomor = pd.read_sql_query(
            "SELECT COUNT(DISTINCT no_pendaftaran) AS total_unik FROM calon_pendaftar",
            conn
        )

        conn.close()

        st.info(
            f"Total data dalam database: {jumlah_data.iloc[0]['total']}"
        )

        st.info(
            f"Nomor pendaftaran unik: {jumlah_nomor.iloc[0]['total_unik']}"
        )

        # Satu tempat untuk mengunggah file Excel
        up_file = st.file_uploader(
            "Unggah File Excel Pendaftar (.xlsx)",
            type=["xlsx"],
            key="upload_excel_pendaftar"
        )

        
        if up_file is not None:
            if st.button("🚀 Proses & Simpan Massal ke Database"):

                df_u = pd.read_excel(up_file)
               
                df_u.columns = df_u.columns.astype(str).str.strip()

                st.write("Nama kolom Excel:", df_u.columns.tolist())
                st.write("Jumlah data Excel:", len(df_u))


                st.write("Jumlah data Excel:", len(df_u))
                st.write(
                    "Jumlah nomor pendaftaran unik:",
                    df_u["No_Pendaftaran"].nunique()
                )

                now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

                conn = get_db_connection()
                cur = conn.cursor()

                jumlah_awal = cur.execute(
                    "SELECT COUNT(*) FROM calon_pendaftar"
                ).fetchone()[0]

                for i, r in df_u.iterrows():

                    no_p = str(
                        r.get(
                            "No_Pendaftaran",
                            f"KIP2026-{str(jumlah_awal + i + 1).zfill(4)}"
                        )
                    )

                    res = evaluate_applicant(r, cfg)

                    col_b = (
                        "Luas Bangunan"
                        if "Luas Bangunan" in r
                        else "Sumber Bangunan"
                    )

                    cur.execute("""
                        INSERT OR REPLACE INTO calon_pendaftar (
                            no_pendaftaran, nik, nama_siswa, asal_sekolah,
                            prodi, aktif_dtsen, desil_dtsen,
                            no_kip, no_kks, pekerjaan_ayah, pekerjaan_ibu,
                            penghasilan_ayah, penghasilan_ibu,
                            kepemilikan_rumah, sumber_listrik,
                            luas_tanah, luas_bangunan, sumber_air, mck,
                            prestasi_siswa, jumlah_tanggungan,
                            status_verifikasi, updated_at
                        )
                        VALUES (
                            ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                            ?, ?, ?, ?, ?, ?, ?, ?, ?,
                            'Menunggu Verifikasi', ?
                        )
                    """, (
                        no_p,
                        str(r.get("NIK", "-")),
                        str(r.get("Nama Siswa", "-")),
                        str(r.get("Asal Sekolah", "-")),
                        str(r.get("Pilihan Prodi 1", "-")),
                        str(r.get("Aktif DTSEN", "-")),
                        str(r.get("Desil DTSEN", "-")),
                        str(r.get("No. KIP", "-")),
                        str(r.get("No. KKS", "-")),
                        str(r.get("Pekerjaan Ayah", "-")),
                        str(r.get("Pekerjaan Ibu", "-")),
                        str(r.get("Penghasilan Ayah", "-")),
                        str(r.get("Penghasilan Ibu", "-")),
                        str(r.get("Kepemilikan Rumah", "-")),
                        str(r.get("Sumber Listrik", "-")),
                        str(r.get("Luas Tanah", "-")),
                        str(r.get(col_b, "-")),
                        str(r.get("Sumber Air", "-")),
                        str(r.get("MCK", "-")),
                        str(r.get("Prestasi Siswa", "-")),
                        str(r.get("Jumlah Tanggungan", "-")),
                        now_str
                    ))

                    cur.execute("""
                        INSERT OR REPLACE INTO hasil_evaluasi_fdss (
                            no_pendaftaran, skor_pakar, indeks_fuzzy,
                            kategori_keputusan, flag_gugur,
                            keterangan, rincian_json, evaluated_at
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """, (
                        no_p,
                        res["Skor_Pakar"],
                        res["Indeks_Fuzzy"],
                        res["Kategori_Keputusan"],
                        1 if res["Flag_Gugur"] else 0,
                        res["Keterangan"],
                        json.dumps(res["Detail_Poin"]),
                        now_str
                    ))

                conn.commit()
                conn.close()

                st.success(
                    f"Berhasil memproses {len(df_u)} baris data Excel."
                )
                st.rerun()


    with tab_op3:
        conn = get_db_connection()
        df_nom = pd.read_sql_query("SELECT * FROM calon_penerima ORDER BY indeks_fuzzy DESC", conn)
        conn.close()
        st.dataframe(df_nom, use_container_width=True, hide_index=True)

        if not df_nom.empty:
            fig_rank = px.bar(
                df_nom.head(20), x="indeks_fuzzy", y="nama_siswa", color="prodi", orientation="h",
                title="Top 20 Peringkat Kandidat Terverifikasi Berdasarkan Indeks Fuzzy",
                labels={"indeks_fuzzy": "Indeks Kelayakan Fuzzy", "nama_siswa": "Nama Kandidat"}
            )
            fig_rank.update_layout(yaxis=dict(autorange="reversed"), height=480)
            st.plotly_chart(fig_rank, use_container_width=True)


# ==============================================================================
# PORTAL 5: KHUSUS ADMINISTRATOR SISTEM
# ==============================================================================
elif selected_portal == "🛡️ Portal Administrator":
    st.subheader("🛡️ Portal Administrator Utama & Penetapan Final SK")
    tab_adm1, tab_adm2, tab_adm3, tab_adm4 = st.tabs([
        "📜 Penetapan Final Seleksi (SK Penerima)",
        "👥 Manajemen Akun (Admin/Operator/Mahasiswa)",
        "⚙️ Kalibrasi Bobot Pakar & Fuzzy",
        "🛡️ Safe-Update & Backup Database"
    ])

    with tab_adm1:
        st.markdown("#### Penetapan Resmi Penerima KIP Kuliah Berdasarkan Kuota")
        conn = get_db_connection()
        df_kandidat_siap = pd.read_sql_query("""
            SELECT c.no_pendaftaran, c.nama_siswa, p.asal_sekolah, c.prodi, c.indeks_fuzzy
            FROM calon_penerima c
            JOIN calon_pendaftar p ON c.no_pendaftaran = p.no_pendaftaran
            ORDER BY c.indeks_fuzzy DESC
        """, conn)
        conn.close()

        c_sk1, c_sk2 = st.columns(2)
        with c_sk1:
            nomor_sk_input = st.text_input("Nomor Surat Keputusan (SK) Rektor:", value="SK/042/UNIVED-KIP/2026")
        with c_sk2:
            kuota_input = st.number_input(
    "Jumlah Kuota Penerima Ditetapkan:",
    min_value=1,
    max_value=500,
    value=18,
    step=1,
    key="kuota_penerima"
)
        if st.button("🏅 Tetapkan & Publikasikan Hasil Final ke Portal Umum", use_container_width=True):
            if df_kandidat_siap.empty:
                st.warning("Belum ada calon penerima yang diverifikasi oleh Operator.")
            else:
                terpilih = df_kandidat_siap.head(int(kuota_input))
                now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                conn = get_db_connection()
                conn.execute("DELETE FROM penetapan_final")
                for _, r in terpilih.iterrows():
                    conn.execute("""
                        INSERT INTO penetapan_final (
                            nomor_sk, no_pendaftaran, nama_siswa, asal_sekolah, prodi,
                            indeks_fuzzy, status_penetapan, ditetapkan_oleh, tanggal_penetapan
                        ) VALUES (?, ?, ?, ?, ?, ?, 'DITETAPKAN SEBAGAI PENERIMA KIP KULIAH', ?, ?)
                    """, (nomor_sk_input, r["no_pendaftaran"], r["nama_siswa"], r["asal_sekolah"], r["prodi"], float(r["indeks_fuzzy"]), st.session_state.username, now_str))
                conn.commit()
                conn.close()
                st.success(f"Sebanyak {len(terpilih)} mahasiswa resmi ditetapkan dalam {nomor_sk_input} secara real-time!")
                st.rerun()

    with tab_adm2:
        conn = get_db_connection()
        df_users = pd.read_sql_query("SELECT user_id, username, nama_lengkap, role, no_pendaftaran, created_at FROM users", conn)
        conn.close()
        st.dataframe(df_users, use_container_width=True, hide_index=True)

        with st.form("tambah_staf_form"):
            st.markdown("**Tambah Akun Operator / Admin Baru**")
            u_new = st.text_input("Username Baru")
            n_new = st.text_input("Nama Lengkap")
            r_new = st.selectbox("Peran (Role)", ["operator", "admin"])
            p_new = st.text_input("Password", type="password")
            if st.form_submit_button("Tambah Pengguna"):
                if u_new and p_new:
                    conn = get_db_connection()
                    conn.execute("INSERT OR IGNORE INTO users (username, password_hash, nama_lengkap, role, created_at) VALUES (?, ?, ?, ?, ?)",
                                 (u_new.strip(), hash_pwd(p_new), n_new.strip(), r_new, datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
                    conn.commit()
                    conn.close()
                    st.success("Akun staf berhasil ditambahkan!")
                    st.rerun()

    with tab_adm3:
        st.markdown("#### Parameter Bobot Pakar & Fungsi Keanggotaan Fuzzy")
        c_cfg1, c_cfg2 = st.columns(2)
        with c_cfg1:
            b_dtsen = st.number_input("Bobot Aktif DTSEN", value=int(cfg["bobot_khusus"]["aktif_dtsen"]))
            b_kip = st.number_input("Bobot No. KIP", value=int(cfg["bobot_khusus"]["no_kip"]))
            b_kks = st.number_input("Bobot No. KKS", value=int(cfg["bobot_khusus"]["no_kks"]))
            d1 = st.number_input("Bobot Desil 1", value=int(cfg["bobot_khusus"]["desil"]["1"]))
            d2 = st.number_input("Bobot Desil 2", value=int(cfg["bobot_khusus"]["desil"]["2"]))
            d3 = st.number_input("Bobot Desil 3", value=int(cfg["bobot_khusus"]["desil"]["3"]))
            d4 = st.number_input("Bobot Desil 4", value=int(cfg["bobot_khusus"]["desil"]["4"]))
        with c_cfg2:
            f_sl = st.slider("Batas Minimum Sangat Layak", 0.50, 0.95, float(cfg["fuzzy_membership"]["sangat_layak_min"]))
            f_l = st.slider("Batas Minimum Layak", 0.30, 0.80, float(cfg["fuzzy_membership"]["layak_min"]))
            f_d = st.slider("Batas Minimum Dipertimbangkan", 0.10, 0.60, float(cfg["fuzzy_membership"]["dipertimbangkan_min"]))

        if st.button("🔄 Simpan Aturan & Hitung Ulang Seluruh Data (Tanpa Menghapus Data)", use_container_width=True):
            cfg["bobot_khusus"]["aktif_dtsen"] = b_dtsen
            cfg["bobot_khusus"]["no_kip"] = b_kip
            cfg["bobot_khusus"]["no_kks"] = b_kks
            cfg["bobot_khusus"]["desil"] = {"1": d1, "2": d2, "3": d3, "4": d4}
            cfg["fuzzy_membership"] = {"sangat_layak_min": f_sl, "layak_min": f_l, "dipertimbangkan_min": f_d}
            cfg["last_updated"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            with open("rules_config.json", "w", encoding="utf-8") as f:
                json.dump(cfg, f, indent=4)

            conn = get_db_connection()
            df_re = pd.read_sql_query("SELECT * FROM calon_pendaftar", conn)
            for _, r in df_re.iterrows():
                mapped = {
                    "Aktif DTSEN": r["aktif_dtsen"], "Desil DTSEN": r["desil_dtsen"],
                    "No. KIP": r["no_kip"], "No. KKS": r["no_kks"],
                    "Pekerjaan Ayah": r["pekerjaan_ayah"], "Pekerjaan Ibu": r["pekerjaan_ibu"],
                    "Penghasilan Ayah": r["penghasilan_ayah"], "Penghasilan Ibu": r["penghasilan_ibu"],
                    "Kepemilikan Rumah": r["kepemilikan_rumah"], "Sumber Listrik": r["sumber_listrik"],
                    "Luas Tanah": r["luas_tanah"], "Luas Bangunan": r["luas_bangunan"],
                    "Sumber Air": r["sumber_air"], "MCK": r["mck"],
                    "Prestasi Siswa": r["prestasi_siswa"], "Jumlah Tanggungan": r["jumlah_tanggungan"]
                }
                res = evaluate_applicant(mapped, cfg)
                conn.execute("""
                    UPDATE hasil_evaluasi_fdss
                    SET skor_pakar = ?, indeks_fuzzy = ?, kategori_keputusan = ?, flag_gugur = ?, keterangan = ?, rincian_json = ?, evaluated_at = ?
                    WHERE no_pendaftaran = ?
                """, (res["Skor_Pakar"], res["Indeks_Fuzzy"], res["Kategori_Keputusan"], 1 if res["Flag_Gugur"] else 0, res["Keterangan"], json.dumps(res["Detail_Poin"]), cfg["last_updated"], r["no_pendaftaran"]))
            conn.commit()
            conn.close()
            st.success("Seluruh data pendaftar yang sudah masuk berhasil dievaluasi ulang secara real-time!")
            st.rerun()

    with tab_adm4:
        if os.path.exists(DB_FILE):
            with open(DB_FILE, "rb") as f_db:
                st.download_button("🛡️ Unduh Cadangan Penuh Database (.db)", data=f_db.read(), file_name=f"Backup_KIP_Unived_{datetime.now().strftime('%Y%m%d_%H%M')}.db", use_container_width=True)

        conn = get_db_connection()
        df_exp = pd.read_sql_query("""
            SELECT p.*, e.skor_pakar, e.indeks_fuzzy, e.kategori_keputusan, f.nomor_sk, f.status_penetapan
            FROM calon_pendaftar p
            LEFT JOIN hasil_evaluasi_fdss e ON p.no_pendaftaran = e.no_pendaftaran
            LEFT JOIN penetapan_final f ON p.no_pendaftaran = f.no_pendaftaran
        """, conn)
        conn.close()

        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as writer:
            df_exp.to_excel(writer, index=False, sheet_name="Database_Lengkap_KIP")
        st.download_button("📥 Ekspor Laporan Lengkap ke Excel (.xlsx)", data=buf.getvalue(), file_name=f"Laporan_Final_KIP_Unived_{datetime.now().strftime('%Y%m%d')}.xlsx", use_container_width=True)

# ==============================================================================
# AUTO-POLLING REAL-TIME LOOP (JIKA DIAKTIFKAN PENGGUNA)
# ==============================================================================
if live_auto_refresh:
    time.sleep(10)
    st.rerun()
