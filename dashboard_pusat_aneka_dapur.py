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

def affiliates(o, inc):
    if o.empty or "Creator Handle" not in o or o["Creator Handle"].dropna().eq("").all(): return pd.DataFrame()
    x = o.assign(Kreator=o["Creator Handle"].replace("", np.nan))
    a = x.dropna(subset=["Kreator"]).groupby("Kreator").agg(Pesanan=("Order ID","nunique"), Unit=("Quantity","sum"), Omzet=("SKU Subtotal After Discount","sum"))
    a["Kontribusi omzet"] = a.Omzet / o["SKU Subtotal After Discount"].sum()
    if not inc.empty and "Komisi Afiliasi" in inc:
        k = (-num(inc["Komisi Afiliasi"])).groupby(inc["ID Pesanan/Penyesuaian"]).sum()
        u = x.drop_duplicates("Order ID").dropna(subset=["Kreator"])
        a["Komisi tercatat"] = u["Order ID"].map(k).fillna(0).groupby(u.Kreator).sum()
    return a.sort_values("Omzet", ascending=False)

def figures(o, inc):
    out = []
    def add(title, s, kind="barh", money=False, note=None):
        s = s[s != 0]
        if s.empty: return
        fmt = rp if money else (lambda v: f"{v:,.0f}")
        fig, ax = plt.subplots(figsize=(8, max(3, .38*len(s)) if kind == "barh" else 3.2))
        names = [str(i)[:42] for i in s.index]
        if kind == "barh":
            bars = ax.barh(names, s.values, color=GREEN); ax.invert_yaxis()
            ax.bar_label(bars, [fmt(v) for v in s.values], fontsize=7, padding=2); ax.margins(x=.18)
        elif kind == "pie":
            _, _, pct = ax.pie(s.values, autopct="%1.1f%%", pctdistance=.8, wedgeprops={"width":.4}, textprops={"fontsize":8})
            ax.legend(names, loc="center left", bbox_to_anchor=(1, .5), fontsize=8)
        else:
            x = np.arange(len(s)); (ax.plot if kind == "line" else ax.bar)(x, s.values, color=RED)
            step = max(1, len(s)//12); ax.set_xticks(x[::step], names[::step], rotation=45, fontsize=8)
        ax.set_title(title, fontsize=11, fontweight="bold"); ax.spines[["top","right"]].set_visible(False)
        fig.tight_layout()
        out.append((title, fig, note or f"Tertinggi: {str(s.idxmax())[:70]} ({fmt(s.max())}). Terendah: {str(s.idxmin())[:70]} ({fmt(s.min())})."))
    if not o.empty:
        g = lambda c, v="Quantity": o.groupby(c)[v].sum().sort_values(ascending=False)
        add("Unit per produk", g("Produk"))
        add("Omzet per produk", g("Produk", "SKU Subtotal After Discount"), money=True)
        day = o.groupby("Tanggal")["SKU Subtotal After Discount"].sum().asfreq("D", fill_value=0)
        day.index = day.index.strftime("%d/%m/%y")
        add("Omzet harian", day, "line", True)
        t = pd.to_datetime(o["Created Time"], dayfirst=True)
        hour = o.groupby(t.dt.hour).Quantity.sum(); hour.index = [f"{h:02d}.00" for h in hour.index]
        add("Unit per jam pemesanan", hour, "bar")
        dow = o.groupby(t.dt.dayofweek).Quantity.sum(); dow.index = [["Sen","Sel","Rab","Kam","Jum","Sab","Min"][i] for i in dow.index]
        add("Unit per hari dalam seminggu", dow, "bar", note="Total per nama hari; jumlah hari yang sama dalam periode bisa berbeda.")
        add("Unit per provinsi", g("Provinsi").head(15))
        for col, title in [("Payment Method","Metode pembayaran"), ("Order Channel","Sumber pesanan"), ("Purchase Channel","Kanal pembelian"),
                           ("Product Category","Kategori produk"), ("Shipping Provider Name","Jasa kirim")]:
            if col in o:
                s = o.drop_duplicates(["Order ID"] if col != "Product Category" else ["Order ID", col])[col].fillna("Tidak diketahui").value_counts()
                if len(s) > 6: s = pd.concat([s.head(5), pd.Series({"Lainnya": s.iloc[5:].sum()})])
                add(title + " (jumlah pesanan)", s, "pie")
    a = affiliates(o, inc)
    if not a.empty:
        add("10 kreator dengan omzet terbesar", a.Omzet.head(10), money=True)
        add("10 kreator dengan unit terbanyak", a.Unit.sort_values(ascending=False).head(10))
        via = a.Omzet.sum()
        add("Omzet lewat kreator vs tanpa kreator", pd.Series({"Lewat kreator": via, "Tanpa kreator": o["SKU Subtotal After Discount"].sum() - via}), "pie",
            note="Kreator diambil dari kolom Creator Handle. Akun milik toko sendiri, jika ada, ikut terhitung.")
    if not inc.empty:
        S = lambda c: num(inc[c]).sum() if c in inc else 0
        fees = pd.Series({c: -S(c) for c in inc if c.startswith(("Biaya","Komisi","PPh")) or c == "Ongkir"}, dtype=float)
        lg = "Biaya layanan logistik"  # bisa sudah termasuk di Ongkir
        if lg in fees and abs(-S("Total Biaya") - fees.sum() + fees[lg]) < 1: fees = fees.drop(lg)
        add("Rincian biaya platform", fees[fees > 0].sort_values(ascending=False), money=True)
        add("Dari penjualan ke uang cair", pd.Series({"Subtotal penjualan": S("Subtotal setelah diskon penjual"),
            "Pengembalian dana": -S("Total pengembalian dana setelah diskon"), "Total biaya": -S("Total Biaya"),
            "Uang cair": S("Jumlah penyelesaian pembayaran")}), money=True, note="Perbandingan nilai; pengembalian dana dan biaya adalah pengurang.")
    return out

def diagnose(o, inc, daily):
    D = []
    add = lambda *a: D.append(a)  # judul, temuan, kenapa, saran, rekomendasi
    pct = lambda a, b: a / b - 1 if b else 0
    if daily is not None:
        low = daily.values < .6 * daily.median()
        d = daily.iloc[:len(daily) - (int(np.argmin(low[::-1])) if not low.all() else 0)]
        if len(d) >= 8:
            h = len(d) // 2
            A = o[o.Tanggal.isin(d.index[:h])]; B = o[o.Tanggal.isin(d.index[-h:])]
            oa, ob = A["SKU Subtotal After Discount"].sum(), B["SKU Subtotal After Discount"].sum()
            qa, qb = A.Quantity.sum(), B.Quantity.sum()
            dq, dp = pct(qb, qa), pct(ob / max(qb, 1), oa / max(qa, 1))
            delta = (B.groupby("Produk")["SKU Subtotal After Discount"].sum()).sub(A.groupby("Produk")["SKU Subtotal After Discount"].sum(), fill_value=0).sort_values()
            down = ob < oa
            mover = delta.index[0] if down else delta.index[-1]
            add("Omzet " + ("relatif stabil" if abs(pct(ob, oa)) < .03 else "turun" if down else "naik"),
                f"{h} hari terakhir {rp(ob)} vs {h} hari awal {rp(oa)} ({pct(ob, oa):+.1%}).",
                f"Unit terjual {dq:+.1%} dan harga rata-rata per unit {dp:+.1%}, jadi faktor utamanya {'jumlah unit' if abs(dq) >= abs(dp) else 'harga/bauran produk'}. Perubahan terbesar: {mover[:70]} ({rp(delta[mover])}). Data tidak memuat trafik atau iklan, sehingga pemicu di baliknya perlu dicek.",
                "Bandingkan jadwal live, konten, affiliate, stok, dan harga produk tersebut pada kedua periode." if down else "Catat promo dan konten yang berjalan agar bisa diulang.",
                "Uji satu perubahan per minggu pada produk tersebut, lalu ukur unit per hari." if down else "Amankan stok produk pendorong dan ulangi pola promonya.")
            add("Penjualan harian belum stabil",
                f"Rentang {d.min():.0f} sampai {d.max():.0f} unit per hari, rata-rata {d.mean():.1f}.",
                f"Hari puncak {d.idxmax():%d/%m} dan tersepi {d.idxmin():%d/%m}; variasi {d.std()/d.mean():.0%} dari rata-rata.",
                "Telusuri aktivitas pada hari puncak (promo, live, affiliate).", "Jadwalkan aktivitas yang sama pada hari yang biasanya sepi dan bandingkan hasilnya.")
        share = o.groupby("Produk").Quantity.sum().sort_values(ascending=False) / o.Quantity.sum()
        add("Ketergantungan pada sedikit produk", f"Tiga produk teratas menyumbang {share.head(3).sum():.1%} unit.",
            f"{share.index[0][:70]} sendiri {share.iloc[0]:.1%}; {(share < .03).sum()} dari {len(share)} produk di bawah 3%.",
            "Dorong produk menengah agar risiko tidak menumpuk.", "Bundling produk terlaris dengan satu produk menengah dan beri komisi affiliate khusus.")
    if not inc.empty:
        S = lambda c: num(inc[c]).sum() if c in inc else 0
        rev, fee, gross, ref = S("Total Pendapatan"), -S("Total Biaya"), S("Subtotal setelah diskon penjual"), -S("Total pengembalian dana setelah diskon")
        if gross > 0 and ref > 0:
            n = (num(inc["Total pengembalian dana setelah diskon"]) < 0).sum()
            add("Pengembalian dana", f"{rp(ref)} atau {ref/gross:.1%} dari subtotal penjualan, pada {n} transaksi.",
                "File income tidak mencatat alasan. Kemungkinan yang perlu diperiksa: batal/gagal kirim COD, barang rusak, atau tidak sesuai deskripsi.",
                "Rekap alasan tiap transaksi refund di Seller Center.", "Perbaiki sesuai alasan terbanyak: packing, foto dan ukuran produk, atau konfirmasi pesanan COD.")
        if rev > 0:
            f = inc[[c for c in inc if c.startswith(("Biaya","Komisi"))]].apply(num).sum().sort_values().head(3)
            add("Biaya platform besar", f"{rp(fee)} atau {fee/rev:.1%} dari total pendapatan.",
                "Komponen terbesar: " + ", ".join(f"{k} ({rp(-v)})" for k, v in f.items()) + ".",
                "Hitung ulang harga jual dengan memasukkan persentase potongan ini.", "Evaluasi program berbiaya opsional: hentikan sementara pada satu produk dan bandingkan laba per unit.")
    return D

def make_pdf(o, inc, daily, prod, prov, D, kpi):
    clean = lambda s: str(s).encode("latin-1", "replace").decode("latin-1")
    pdf = FPDF(); pdf.set_margins(18, 16); pdf.set_auto_page_break(True, 18); pdf.add_page()
    def text(s, size=10, style="", color=(29,42,48)):
        pdf.set_font("Helvetica", style, size); pdf.set_text_color(*color)
        pdf.multi_cell(0, size*.52, clean(s), new_x="LMARGIN", new_y="NEXT")
    def head(s):
        if pdf.get_y() > 225: pdf.add_page()
        pdf.ln(5); text(s, 14, "B", (198,47,47))
        pdf.set_draw_color(198,47,47); pdf.line(18, pdf.get_y()+1, 192, pdf.get_y()+1); pdf.ln(4)
    def table(rows, widths, align="LEFT"):
        pdf.set_font("Helvetica", "", 9); pdf.set_text_color(29,42,48); pdf.set_draw_color(205,210,214)
        with pdf.table(col_widths=widths, text_align=align, line_height=5, padding=1.5) as t:
            for r in rows: t.row([clean(c) for c in r])
    def chart(series):
        fig, ax = plt.subplots(figsize=(8,2.8))
        for label, s in series: ax.plot(s.index, s.values, marker="o", ms=3, label=label)
        ax.grid(alpha=.3); ax.legend(); fig.autofmt_xdate()
        b = io.BytesIO(); fig.savefig(b, dpi=160, bbox_inches="tight"); plt.close(fig)
        if pdf.get_y() > 210: pdf.add_page()
        pdf.image(b, w=174)
    text("Laporan Penjualan", 22, "B")
    if daily is not None: text(f"Periode pesanan {daily.index[0]:%d/%m/%Y} sampai {daily.index[-1]:%d/%m/%Y}", 11)
    head("Ringkasan"); table([["Indikator","Nilai"], *kpi.items()], (1,1))
    if prod is not None:
        head("Peringkat penjualan produk")
        total = prod.Qty.sum()
        table([["No","Produk","Unit","Kontribusi","Segmen"]] + [[k, n[:80], f"{x.Qty:.0f}", f"{x.Qty/total:.1%}", x.Segmen] for k, (n, x) in enumerate(prod.sort_values("Qty", ascending=False).iterrows(), 1)] + [["","Total",f"{total:.0f}","100%",""]], (8,55,10,15,17))
    if not inc.empty:
        S = lambda c: num(inc[c]).sum() if c in inc else 0
        rev, fee, net = S("Total Pendapatan"), S("Total Biaya"), S("Jumlah penyelesaian pembayaran")
        parts = {c: S(c) for c in inc if c.startswith(("Biaya","Komisi","PPh")) or c == "Ongkir"}
        parts = {k: v for k, v in parts.items() if v}
        lg = "Biaya layanan logistik"  # pada sebagian ekspor sudah termasuk di Ongkir
        if lg in parts and abs(fee - sum(parts.values()) + parts[lg]) < 1: parts.pop(lg)
        rows = [["Komponen","Jumlah"], ["TOTAL PENDAPATAN", rp(rev)]]
        rows += [["   " + c, rp(S(c))] for c in ["Subtotal setelah diskon penjual","Total pengembalian dana setelah diskon"]]
        rows += [["TOTAL BIAYA", rp(fee)]] + [["   " + k, rp(v)] for k, v in sorted(parts.items(), key=lambda x: x[1])]
        other = fee - sum(parts.values())
        rows += ([["   Lainnya", rp(other)]] if abs(other) >= 1 else []) + [["TOTAL PENYESUAIAN", rp(net - rev - fee)], ["JUMLAH PENYELESAIAN PEMBAYARAN", rp(net)]]
        head("Detail penyelesaian pembayaran"); table(rows, (2,1), ("LEFT","RIGHT"))
    if daily is not None:
        low = daily.values < .6 * daily.median()
        y = daily.iloc[:len(daily) - (int(np.argmin(low[::-1])) if not low.all() else 0)]
        head("Penjualan harian")
        table([["","Tanggal","Unit"], ["Tertinggi", f"{y.idxmax():%d/%m}", f"{y.max():.0f}"], ["Terendah", f"{y.idxmin():%d/%m}", f"{y.min():.0f}"]], (2,1,1))
        text(f"Data dianalisis sampai {y.index[-1]:%d/%m}. Hari sesudahnya dikecualikan karena pesanannya belum banyak berstatus selesai.", 8)
        chart([("Unit terjual", y)])
        if len(y) >= 14:
            fc, best, mae = forecast(y.values.astype(float))
            idx = pd.date_range(y.index[-1] + pd.Timedelta(days=1), periods=7)
            head("Forecast 7 hari"); text(f"Metode terbaik: {best} (MAE {mae[best]:.1f} unit). Total perkiraan {fc.sum():.0f} unit.")
            chart([("Aktual", y), ("Prediksi", pd.Series(fc, index=idx))])
        head("Lima wilayah teratas")
        table([["Provinsi","Unit","Kontribusi"]] + [[n, f"{v:.0f}", f"{v/prov.sum():.1%}"] for n, v in prov.head(5).items()], (3,1,1))
    a = affiliates(o, inc)
    if not a.empty:
        head("Kontribusi afiliator")
        komisi = "Komisi tercatat" in a
        table([["Kreator","Pesanan","Unit","Omzet","Kontribusi"] + (["Komisi"] if komisi else [])] +
              [[n, f"{r.Pesanan:.0f}", f"{r.Unit:.0f}", rp(r.Omzet), f"{r['Kontribusi omzet']:.1%}"] + ([rp(r["Komisi tercatat"])] if komisi else []) for n, r in a.head(10).iterrows()],
              (30,12,10,20,14) + ((17,) if komisi else ()))
        if komisi: text("Komisi hanya mencakup pesanan yang ID-nya sudah ada di file income.", 8)
    head("Diagram rinci")
    for _, fig, note in figures(o, inc):
        b = io.BytesIO(); fig.savefig(b, format="png", dpi=150, bbox_inches="tight")
        w, h = fig.get_size_inches(); plt.close(fig)
        width = min(174, 230*w/h)
        if pdf.get_y() + width*h/w + 18 > 275: pdf.add_page()
        pdf.image(b, w=width); text(note, 9); pdf.ln(4)
    head("Problem, penyebab, saran, dan rekomendasi")
    for k, (judul, temuan, kenapa, saran, rek) in enumerate(D, 1):
        if pdf.get_y() > 220: pdf.add_page()
        text(f"{k}. {judul}", 11, "B"); pdf.ln(1)
        table([["Aspek","Penjelasan"], ["Temuan", temuan], ["Kenapa", kenapa], ["Saran", saran], ["Rekomendasi", rek]], (1,4)); pdf.ln(4)
    return bytes(pdf.output())

st.markdown('<div class="hero"><b>Pusat Aneka Dapur</b>Dari pesanan masuk sampai uang cair, plus apa yang perlu dibenahi.</div>', unsafe_allow_html=True)
ups = st.sidebar.file_uploader("Unggah file pesanan (CSV/XLSX) dan income (XLSX). Boleh banyak, nama bebas.", ["csv","xlsx"], accept_multiple_files=True)
if not ups: st.info("Unggah file di panel kiri untuk memulai."); st.stop()
o, inc, log = load(tuple((u.name, u.getvalue()) for u in ups))
if o.empty and inc.empty: st.error("Kolom tidak dikenali. Gunakan ekspor pesanan atau income dengan format asli."); st.stop()
with st.sidebar.expander("Hasil cleaning"): st.write(log)

kpi, advice, prod, prov, daily = {}, [], None, None, None
tabs = st.tabs(["Ringkasan","Produk","Peta","Prediksi","Uang cair","Saran dan PDF","Diagram"])
tgl_inc = pd.to_datetime(inc["Waktu pemesanan"], errors="coerce") if "Waktu pemesanan" in inc else pd.Series(dtype="datetime64[ns]")
semua = pd.concat([o["Tanggal"] if not o.empty else tgl_inc.iloc[:0], tgl_inc]).dropna()
if len(semua):
    lo, hi = semua.min().date(), semua.max().date()
    r = st.sidebar.date_input("Periode (tanggal pesanan)", (lo, hi), pd.Timestamp("2000-01-01").date(), pd.Timestamp("2100-12-31").date(), format="DD/MM/YYYY")
    if len(r) != 2: st.info("Pilih juga tanggal akhir."); st.stop()
    if tuple(r) != (lo, hi):
        a_, b_ = pd.Timestamp(r[0]), pd.Timestamp(r[1]) + pd.Timedelta(days=1)
        if not o.empty: o = o[(o.Tanggal >= a_) & (o.Tanggal < b_)]
        if len(tgl_inc): inc = inc[(tgl_inc >= a_) & (tgl_inc < b_)]
    if o.empty and inc.empty:
        st.warning(f"Tidak ada data pada periode ini. Data yang diunggah mencakup {lo:%d/%m/%Y} sampai {hi:%d/%m/%Y}."); st.stop()
if not o.empty:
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
    kpi.update({"Uang cair": rp(net), "Total biaya platform": rp(fee)})
    with tabs[4]:
        st.plotly_chart(go.Figure(go.Waterfall(x=labels, y=vals, measure=["absolute"] + ["relative"]*(len(vals)-2) + ["total"], decreasing={"marker":{"color":RED}}, totals={"marker":{"color":GREEN}})).update_layout(height=520))
        st.caption("Mengikuti periode yang dipilih, berdasarkan tanggal pesanan.")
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
    D = diagnose(o, inc, daily)
    for k, (j, t, w, sr, rk) in enumerate(D):
        st.markdown(f'<div class="struk" style="border-color:{RED if k%2==0 else GREEN}"><h3 style="color:{INK}">{j}</h3><b>Temuan:</b> {t}<br><b>Kenapa:</b> {w}<br><b>Saran:</b> {sr}<br><b>Rekomendasi:</b> {rk}</div>', unsafe_allow_html=True)
    st.download_button("Unduh laporan PDF", make_pdf(o, inc, daily, prod, prov, D, kpi), "laporan_penjualan.pdf", "application/pdf")
with tabs[6]:
    a = affiliates(o, inc)
    if not a.empty:
        st.subheader("Kontribusi afiliator"); st.dataframe(a)
    for _, fig, note in figures(o, inc):
        st.pyplot(fig); plt.close(fig); st.caption(note)
