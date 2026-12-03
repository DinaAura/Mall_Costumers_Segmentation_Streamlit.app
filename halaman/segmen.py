import pandas as pd
import streamlit as st
from utils import fitur, load_data, model_final
import charts
import model as M

df, r = load_data(), model_final()
prof = r["profil"].sort_values("K")                     # urut K = 1 ... 6
prof_k = prof.assign(Segmen=prof["Label"])              # nama dengan nomor, untuk grafik dan tabel
st.title("Profil Segmen")
st.caption("Siapa saja pelanggan di tiap segmen (K = 1 sampai 6), dan apa strategi yang cocok?")

c1, c2, c3 = st.columns(3)
c1.metric("Jumlah segmen", len(prof))
terbesar = prof.sort_values("Jumlah", ascending=False).iloc[0]
c2.metric("Segmen terbesar", f"K = {int(terbesar['K'])}", f"{terbesar['Segmen']} · {int(terbesar['Jumlah'])} pelanggan ({terbesar['Persen']:.1f}%)", delta_color="off")
prio = prof.sort_values("Prioritas", ascending=False).iloc[0]
c3.metric("Segmen Pelanggan Prioritas", f"K = {int(prio['K'])}", f"{prio['Segmen']} · {int(prio['Prioritas'])} dari {int(prof['Prioritas'].sum())}", delta_color="off")

t1, t2, t3, t4 = st.tabs(["Peta Segmen", "Deklarasi K = 1-6", "Tabel Profil", "Kartu Strategi"])
with t1:
    tampil_pusat = st.toggle("Tandai pusat klaster (centroid)", value=True)
    charts.tampil(charts.scatter_segmen(df, r["labels"], r["nama_k"], r["pusat"] if tampil_pusat else None))
    st.caption("K5 (Paruh Baya Menengah) dan K6 (Muda Menengah) tampak bertumpuk di bidang ini karena keduanya dibedakan oleh usia, bukan oleh Income atau Spending.")
    charts.tampil(charts.bar_profil(prof_k))

with t2:
    st.write("Setiap segmen diberi nomor **K = 1 sampai 6** dan ditentukan oleh tiga fitur: **usia, pendapatan tahunan, dan skor belanja**. "
             "Tingkat (rendah / menengah / tinggi) ditentukan dari rata-rata fitur di pusat klaster, dengan batas berikut:")
    b = M.BATAS
    st.markdown(f"- **Pendapatan:** rendah < {b['income_rendah']}k$, menengah {b['income_rendah']}-{b['income_tinggi']}k$, tinggi > {b['income_tinggi']}k$\n"
                f"- **Skor belanja:** rendah < {b['belanja_rendah']}, menengah {b['belanja_rendah']}-{b['belanja_tinggi']}, tinggi > {b['belanja_tinggi']}\n"
                f"- **Usia:** muda < {b['usia_muda']} tahun, paruh baya ≥ {b['usia_muda']} tahun")
    for _, row in prof.iterrows():
        with st.container(border=True):
            st.markdown(f'**K = {int(row["K"])} · {row["Segmen"]}**')
            st.write(f"{row['Ketentuan']}.")
            st.caption(f"Rata-rata: usia {row['Usia']:.0f} tahun ({row['Usia min']:.0f}-{row['Usia maks']:.0f}) · "
                       f"pendapatan {row['Pendapatan']:.0f}k$ ({row['Pendapatan min']:.0f}-{row['Pendapatan maks']:.0f}) · "
                       f"skor belanja {row['Belanja']:.0f} ({row['Belanja min']:.0f}-{row['Belanja maks']:.0f}) · {int(row['Jumlah'])} pelanggan")
    dek = prof[["K", "Segmen", "Ketentuan"]].set_index("K")
    st.download_button("Download deklarasi segmen (CSV)", dek.to_csv().encode("utf-8"), file_name="deklarasi_segmen.csv", mime="text/csv")
    st.caption("Angka dalam kurung adalah rentang nilai anggota segmen. Ketentuan dihitung dari rata-rata, jadi pelanggan di perbatasan bisa "
               "tampak berbeda dari ketentuannya; segmen sebenarnya ditentukan oleh centroid terdekat pada data yang sudah di-Yeo-Johnson. "
               "Nomor K dibuat tetap menurut jenis segmen, bukan nomor label internal K-Means yang bisa berubah antar-versi.")

with t3:
    tb = prof_k[["Segmen", "Jumlah", "Persen", "Usia", "Pendapatan", "Belanja", "Perempuan", "Prioritas"]].set_index("Segmen")
    tb.columns = ["Jumlah", "Persen (%)", "Usia", "Income (k$)", "Spending", "Perempuan (%)", "Pelanggan Prioritas"]
    st.dataframe(tb)
    st.download_button("Download profil segmen (CSV)", tb.to_csv().encode("utf-8"), file_name="profil_segmen.csv", mime="text/csv")
    st.caption("Persentase perempuan berkisar sempit antar segmen dengan N kecil per segmen, sehingga gender bukan dasar segmentasi yang kuat.")
    pilih = st.multiselect("Bandingkan dengan radar", list(prof_k["Segmen"]), default=list(prof_k["Segmen"])[:2])
    if pilih:
        charts.tampil(charts.radar(prof_k.reset_index(), fitur(), pilih))

with t4:
    for _, row in prof.iterrows():
        with st.container(border=True):
            a, b = st.columns([1, 2])
            a.markdown(f"**K = {int(row['K'])} · {row['Segmen']}**")
            a.caption(f"{int(row['Jumlah'])} pelanggan ({row['Persen']:.1f}%)")
            b.write(f"Usia rata-rata {row['Usia']:.0f} tahun, income {row['Pendapatan']:.0f}k$, spending {row['Belanja']:.0f}.")
            b.write(f"**Strategi:** {row['Strategi']}")
st.caption("Nama dan strategi segmen dibuat otomatis dari rata-rata tiap klaster; tinjau bersama tim pemasaran sebelum dipakai.")
