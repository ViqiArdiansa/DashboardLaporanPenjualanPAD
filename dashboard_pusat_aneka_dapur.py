import io
import numpy as np, pandas as pd, streamlit as st
import plotly.express as px, plotly.graph_objects as go
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fpdf import FPDF
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.holtwinters import ExponentialSmoothing

RED, GREEN, INK = "#C62F2F", "#1F6F54", "#1D2A30"
st.set_page_config("Dashboard Pusat Aneka Dapur", "🍳", layout="wide")
st.markdown(f"""<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@400;700;800&display=swap');
h1,h2,h3,.struk,.hero{{font-family:'Bricolage Grotesque',sans-serif}}
.hero{{background:{INK};color:#fff;padding:28px;border-radius:4px;border-bottom:10px solid {RED}}}
.hero b{{font-size:2.4rem;display:block}}
.struk{{background:#fff;color:{INK};padding:16px 20px 24px;margin-bottom:14px;border-top:6px solid;
 box-shadow:0 3px 10px #0002;clip-path:polygon(0 0,100% 0,100% 100%,95% 96%,90% 100%,85% 96%,80% 100%,75% 96%,70% 100%,65% 96%,60% 100%,55% 96%,50% 100%,45% 96%,40% 100%,35% 96%,30% 100%,25% 96%,20% 100%,15% 96%,10% 100%,5% 96%,0 100%)}}
</style>""", unsafe_allow_html=True)
rp = lambda v: ("-" if v < 0 else "") + "Rp" + f"{abs(v):,.0f}".replace(",", ".")

COORD = {"Aceh":(4.7,96.7),"Sumatera Utara":(2.1,99.5),"Sumatera Barat":(-.7,100.8),"Riau":(.3,101.7),"Kepulauan Riau":(.9,104.5),
"Jambi":(-1.6,102.6),"Sumatera Selatan":(-3.3,104),"Bangka Belitung":(-2.7,106.4),"Bengkulu":(-3.6,102.3),"Lampung":(-4.6,105.4),
"DKI Jakarta":(-6.2,106.85),"Jawa Barat":(-6.9,107.6),"Banten":(-6.4,106.1),"Jawa Tengah":(-7.15,110.1),"DI Yogyakarta":(-7.8,110.4),
"Jawa Timur":(-7.6,112.7),"Bali":(-8.4,115.2),"Nusa Tenggara Barat":(-8.65,117.4),"Nusa Tenggara Timur":(-8.7,121),
"Kalimantan Barat":(0,110.5),"Kalimantan Tengah":(-1.7,113.4),"Kalimantan Selatan":(-3,115.4),"Kalimantan Timur":(.5,116.4),
"Kalimantan Utara":(3,116),"Sulawesi Utara":(.9,124.4),"Gorontalo":(.7,122.4),"Sulawesi Tengah":(-1.4,121.4),"Sulawesi Barat":(-2.8,119.2),
"Sulawesi Selatan":(-3.7,120),"Sulawesi Tenggara":(-4.1,122.2),"Maluku":(-3.2,130.1),"Maluku Utara":(1.6,127.8),"Papua":(-4.3,138.1),"Papua Barat":(-1.3,133.2)}
ALIAS = {"East Java":"Jawa Timur","West Java":"Jawa Barat","Central Java":"Jawa Tengah","South Sumatra":"Sumatera Selatan",
"Jakarta":"DKI Jakarta","Daerah Khusus Ibukota Jakarta":"DKI Jakarta","Yogyakarta":"DI Yogyakarta",
"D.I. Yogyakarta":"DI Yogyakarta","Daerah Istimewa Yogyakarta":"DI Yogyakarta"}

def num(s):
    a = pd.to_numeric(s, errors="coerce")
    b = pd.to_numeric(s.astype(str).str.replace(r"[^\d\-]", "", regex=True), errors="coerce")
    return a.fillna(b).fillna(0)

@st.cache_data
def load(files):
    orders, incomes = [], []
    for name, raw in files:
        if name.lower().endswith(".csv"):
            sheets = [pd.read_csv(io.BytesIO(raw), dtype=str, sep=None, engine="python", encoding="utf-8-sig")]
        else:
            sheets = pd.read_excel(io.BytesIO(raw), sheet_name=None, dtype=str).values()
        for d in sheets:
            d.columns = d.columns.astype(str).str.strip()
            d = d.apply(lambda s: s.str.strip())
            if {"Order ID","Product Name","Quantity","Created Time"} <= set(d.columns): orders.append(d)
            elif {"ID Pesanan/Penyesuaian","Total Pendapatan"} <= set(d.columns): incomes.append(d)
    o = i = pd.DataFrame(); log = []
    if orders:
        o = pd.concat(orders, ignore_index=True); n = len(o)
        o = o.drop_duplicates([c for c in ["Order ID","SKU ID","Variation"] if c in o])
        log.append(f"Pesanan: {n-len(o)} baris duplikat dibuang")
        for c in ["Quantity","Order Amount","SKU Subtotal After Discount","SKU Subtotal Before Discount","Sku Quantity of return"]:
            o[c] = num(o[c]) if c in o else 0
        o["Tanggal"] = pd.to_datetime(o["Created Time"], dayfirst=True, errors="coerce").dt.normalize()
        n = len(o); o = o[o.Tanggal.notna() & (o.Quantity > 0)].copy()
        log.append(f"Pesanan: {n-len(o)} baris tidak valid dibuang, {len(o)} baris bersih")
        p = o.get("Province", pd.Series(index=o.index, dtype=str)).fillna("Tidak diketahui")
        o["Provinsi"] = p.replace(ALIAS)
        o["Produk"] = o["Product Name"].str.replace(r"\s+", " ", regex=True)
    if incomes:
        i = pd.concat(incomes, ignore_index=True); n = len(i); i = i.drop_duplicates()
        log.append(f"Income: {n-len(i)} duplikat dibuang, {len(i)} baris bersih")
        for c in i.columns:
            if c.startswith(("Jumlah","Total","Subtotal","Biaya","Komisi")): i[c] = num(i[c])
    return o, i, log

def forecast(y, h=7):
    def mean(t, h): return np.repeat(t[-7:].mean(), h)
    def holt(t, h): return np.asarray(ExponentialSmoothing(t, trend="add", damped_trend=True).fit().forecast(h))
    def forest(t, h):
        t = list(t); n = len(t); lag = lambda k: [t[k-1], t[k-2], t[k-7], np.mean(t[k-7:k]), k % 7]
        m = RandomForestRegressor(200, min_samples_leaf=2, random_state=1).fit([lag(k) for k in range(7,n)], t[7:])
        for _ in range(h): t.append(m.predict([lag(len(t))])[0])
        return np.array(t[n:])
    models = {"Rata-rata 7 hari": mean, "Holt damped": holt, "Random Forest": forest}
    mae = {k: np.abs(f(y[:-5], 5) - y[-5:]).mean() for k, f in models.items()}
    best = min(mae, key=mae.get)
    return np.clip(models[best](y, h), 0, None), best, mae

def cluster(o):
    g = o.groupby("Produk").agg(Qty=("Quantity","sum"), Omzet=("SKU Subtotal After Discount","sum"),
        Kotor=("SKU Subtotal Before Discount","sum"), Retur=("Sku Quantity of return","sum"))
    g["Harga"] = g.Omzet / g.Qty; g["Diskon%"] = (1 - g.Omzet / g.Kotor.replace(0, np.nan)).fillna(0) * 100
    g["Segmen"] = "Semua"
    if len(g) >= 4:
        X = StandardScaler().fit_transform(np.log1p(g[["Qty","Omzet","Harga","Diskon%"]].clip(lower=0)))
        fits = [KMeans(k, n_init=10, random_state=1).fit_predict(X) for k in range(2, min(5, len(g)))]
        g["C"] = max(fits, key=lambda l: silhouette_score(X, l))
        order = g.groupby("C").Omzet.mean().sort_values(ascending=False).index
        names = ["Andalan","Potensial","Perlu dorongan","Lambat"] if len(order) > 2 else ["Andalan","Perlu dorongan"]
        g["Segmen"] = g.pop("C").map(dict(zip(order, names)))
    return g.sort_values("Omzet", ascending=False)

def make_pdf(kpi, advice, prod, prov, daily):
    pdf = FPDF(); pdf.set_auto_page_break(True, 15); pdf.add_page()
    def text(s, size=10, style=""):
        pdf.set_font("Helvetica", style, size)
        pdf.multi_cell(0, size*.55, str(s).encode("latin-1","replace").decode("latin-1"), new_x="LMARGIN", new_y="NEXT")
    text("Laporan Pusat Aneka Dapur", 18, "B")
    for k, v in kpi.items(): text(f"{k}: {v}", 11)
    if daily is not None:
        fig, ax = plt.subplots(figsize=(8,3)); ax.plot(daily.index, daily.values, color=RED)
        ax.set_title("Unit terjual per hari"); fig.autofmt_xdate()
        b = io.BytesIO(); fig.savefig(b, dpi=150, bbox_inches="tight"); plt.close(fig); pdf.image(b, w=185)
    text("Problem, saran, dan rekomendasi", 14, "B")
    for p, s, r in advice: text(f"Problem: {p}", 10, "B"); text(f"Saran: {s}"); text(f"Rekomendasi: {r}"); pdf.ln(2)
    if prod is not None:
        text("10 produk teratas", 14, "B")
        for n, x in prod.head(10).iterrows(): text(f"- {n[:65]} | {x.Qty:.0f} unit | {rp(x.Omzet)} | {x.Segmen}", 9)
        text("5 provinsi teratas", 14, "B")
        for n, v in prov.head(5).items(): text(f"- {n}: {v:.0f} unit")
    return bytes(pdf.output())

st.markdown('<div class="hero"><b>Pusat Aneka Dapur</b>Dari pesanan masuk sampai uang cair, plus apa yang perlu dibenahi.</div>', unsafe_allow_html=True)
ups = st.sidebar.file_uploader("Unggah file pesanan (CSV/XLSX) dan income (XLSX). Boleh banyak, nama bebas.", ["csv","xlsx"], accept_multiple_files=True)
if not ups: st.info("Unggah file di panel kiri untuk memulai."); st.stop()
o, inc, log = load(tuple((u.name, u.getvalue()) for u in ups))
if o.empty and inc.empty: st.error("Kolom tidak dikenali. Gunakan ekspor pesanan atau income dengan format asli."); st.stop()
with st.sidebar.expander("Hasil cleaning"): st.write(log)

kpi, advice, prod, prov, daily = {}, [], None, None, None
tabs = st.tabs(["Ringkasan","Produk","Peta","Prediksi","Uang cair","Saran dan PDF"])
if not o.empty:
    lo, hi = o.Tanggal.min().date(), o.Tanggal.max().date()
    r = st.sidebar.date_input("Rentang tanggal pesanan", (lo, hi), lo, hi)
    if len(r) == 2: o = o[o.Tanggal.between(pd.Timestamp(r[0]), pd.Timestamp(r[1]))]
    if o.empty: st.warning("Tidak ada pesanan pada rentang ini."); st.stop()
    orders = o.drop_duplicates("Order ID")
    daily = o.groupby("Tanggal").Quantity.sum().asfreq("D", fill_value=0)
    prod = cluster(o); prov = o.groupby("Provinsi").Quantity.sum().sort_values(ascending=False)
    kpi = {"Pesanan": f"{len(orders):,}", "Unit terjual": f"{o.Quantity.sum():,.0f}",
           "Omzet produk": rp(o["SKU Subtotal After Discount"].sum()), "Dibayar pembeli": rp(orders["Order Amount"].sum())}
    with tabs[0]:
        for c, (k, v) in zip(st.columns(4), kpi.items()): c.metric(k, v)
        st.plotly_chart(px.area(daily.reset_index(), x="Tanggal", y="Quantity", color_discrete_sequence=[RED]))
        heat = o.assign(Jam=pd.to_datetime(o["Created Time"], dayfirst=True).dt.hour, Hari=o.Tanggal.dt.dayofweek)
        h = heat.pivot_table(index="Hari", columns="Jam", values="Quantity", aggfunc="sum", fill_value=0)
        h.index = [["Sen","Sel","Rab","Kam","Jum","Sab","Min"][x] for x in h.index]
        st.subheader("Jam ramai dapur"); st.plotly_chart(px.imshow(h, aspect="auto", color_continuous_scale="YlOrRd"))
    with tabs[1]:
        st.plotly_chart(px.scatter(prod.reset_index(), x="Qty", y="Omzet", size="Harga", color="Segmen", hover_name="Produk"))
        st.dataframe(prod.drop(columns="Kotor"))
        share = prod.Omzet.iloc[0] / max(prod.Omzet.sum(), 1)
        if share > .3: advice.append((f"Satu produk menyumbang {share:.0%} omzet.", "Kurangi ketergantungan pada satu produk.", f"Jaga stok '{prod.index[0][:60]}' dan buat bundling dengan produk segmen lain."))
        slow = prod[prod.Segmen.isin(["Perlu dorongan","Lambat"])]
        if len(slow): advice.append((f"{len(slow)} produk tertinggal menurut K-Means.", "Uji foto, judul, dan konten video sebelum menambah diskon.", "Mulai dari: " + "; ".join(x[:40] for x in slow.index[:3])))
        ret = o["Sku Quantity of return"].sum() / o.Quantity.sum()
        if ret > 0: advice.append((f"Retur {ret:.1%} dari unit terjual.", "Catat alasan retur per produk.", "Perkuat packing dan cek kualitas pada: " + prod.Retur.idxmax()[:60]))
    with tabs[2]:
        m = pd.DataFrame([(p, v, *COORD[p]) for p, v in prov.items() if p in COORD], columns=["Provinsi","Unit","lat","lon"])
        if len(m): st.plotly_chart(px.scatter_map(m, lat="lat", lon="lon", size="Unit", color="Unit", hover_name="Provinsi", zoom=3.7, height=480, size_max=45, color_continuous_scale="YlOrRd", map_style="open-street-map"))
        st.dataframe(prov)
        top3 = prov.head(3).sum() / prov.sum()
        advice.append((f"{top3:.0%} unit terkonsentrasi di {', '.join(prov.head(3).index)}.", "Pertahankan wilayah utama sambil menguji wilayah baru.", "Jalankan promo ongkir atau iklan uji untuk: " + ", ".join(prov.index[3:6])))
    with tabs[3]:
        low = daily.values < .6 * daily.median()
        auto = int(np.argmin(low[::-1])) if not low.all() else 0
        cut = st.slider("Abaikan hari terakhir (pesanannya belum banyak berstatus selesai)", 0, max(14, auto), auto)
        y = daily.iloc[:len(daily)-cut]
        if len(y) < 14: st.info("Butuh minimal 14 hari data untuk prediksi.")
        else:
            fc, best, mae = forecast(y.values.astype(float))
            idx = pd.date_range(y.index[-1] + pd.Timedelta(days=1), periods=7)
            st.write(f"Prediksi berlaku untuk {idx[0]:%d/%m} sampai {idx[-1]:%d/%m}.")
            fig = go.Figure([go.Scatter(x=y.index, y=y, name="Aktual"), go.Scatter(x=idx, y=fc, name="Prediksi", line=dict(dash="dash", color=RED))])
            st.plotly_chart(fig)
            st.caption(f"Model terpilih: {best}. Galat rata-rata (MAE) uji 5 hari: " + ", ".join(f"{k} {v:.1f}" for k, v in mae.items()) + ". Data pendek, jadi anggap sebagai perkiraan kasar.")
            change = fc.mean() / max(y.tail(7).mean(), 1) - 1
            advice.append((f"Perkiraan {idx[0]:%d/%m} sampai {idx[-1]:%d/%m}: {fc.sum():.0f} unit ({change:+.0%} dibanding rata-rata terakhir).", "Siapkan stok sesuai perkiraan dan beri cadangan.", f"Sediakan sekitar {fc.sum() + mae[best]*7**.5:.0f} unit, lalu evaluasi mingguan."))

if not inc.empty:
    total = lambda c: inc[c].sum() if c in inc else 0
    rev, fee, net = total("Total Pendapatan"), total("Total Biaya"), total("Jumlah penyelesaian pembayaran")
    cols = [c for c in inc if c.startswith(("Biaya","Komisi"))]
    fees = inc[cols].sum().sort_values(); fees = fees[fees < 0]
    top = fees.head(6)
    labels = ["Total pendapatan", *top.index, "Biaya lain", "Penyesuaian", "Cair"]
    vals = [rev, *top.values, fee - top.sum(), net - rev - fee, net]
    kpi.update({"Uang cair (seluruh file income)": rp(net), "Total biaya platform": rp(fee)})
    with tabs[4]:
        st.plotly_chart(go.Figure(go.Waterfall(x=labels, y=vals, measure=["absolute"] + ["relative"]*(len(vals)-2) + ["total"], decreasing={"marker":{"color":RED}}, totals={"marker":{"color":GREEN}})).update_layout(height=520))
        st.caption("Mengikuti seluruh isi file income, tidak terpengaruh filter tanggal.")
        if rev > 0 and len(top):
            advice.append((f"Biaya memotong {-fee/rev:.1%} dari pendapatan.", "Masukkan potongan ini ke perhitungan harga jual.", f"Tinjau dulu '{top.index[0]}' ({rp(-top.iloc[0])}), biaya terbesar."))
        x = inc[inc["Total Pendapatan"] > 0].copy()
        if len(x) >= 30:
            x["Rasio biaya"] = -x["Total Biaya"] / x["Total Pendapatan"]
            x["Anomali"] = IsolationForest(contamination=.03, random_state=1).fit_predict(x[["Total Pendapatan","Rasio biaya"]].fillna(0)) == -1
            odd = x[x.Anomali & (x["Rasio biaya"] > x["Rasio biaya"].median())]
            st.subheader("Transaksi dengan potongan tidak biasa")
            st.dataframe(odd[["ID Pesanan/Penyesuaian","Total Pendapatan","Total Biaya","Rasio biaya"]])
            if len(odd): advice.append((f"{len(odd)} transaksi terdeteksi berpotongan tidak wajar (Isolation Forest).", "Cek rincian biayanya di Seller Center.", "Ajukan banding bila ada potongan yang tidak sesuai."))

with tabs[5]:
    for k, (p, s, r_) in enumerate(advice):
        st.markdown(f'<div class="struk" style="border-color:{RED if k%2==0 else GREEN}"><h3 style="color:{INK}">{p}</h3><b>Saran:</b> {s}<br><b>Rekomendasi:</b> {r_}</div>', unsafe_allow_html=True)
    st.download_button("Unduh laporan PDF", make_pdf(kpi, advice, prod, prov, daily), "laporan_pusat_aneka_dapur.pdf", "application/pdf")
