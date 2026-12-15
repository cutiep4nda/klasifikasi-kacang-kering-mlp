"""
persiapan_data.py — Bagian Anggota B (pengumpulan/persiapan data & representasi input)
Proyek Akhir KOM1327 — Topik 7: Klasifikasi Dry Bean dengan MLP

Jalankan dari root repo:
    python persiapan_data.py

Hasil:
    data/dry_bean_raw.csv        salinan lokal dataset asli (agar tidak bergantung internet)
    data/train.csv, val.csv, test.csv   pembagian 70:15:15 (stratified, seed 42)
    data/audit_data.txt          ringkasan audit untuk laporan
"""
import os
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
DATA_DIR = "data"
RAW_PATH = os.path.join(DATA_DIR, "dry_bean_raw.csv")
HAPUS_DUPLIKAT = True


def muat_data():
    """Ambil dari salinan lokal jika ada; jika belum, unduh dari UCI lalu simpan."""
    if os.path.exists(RAW_PATH):
        return pd.read_csv(RAW_PATH)
    from ucimlrepo import fetch_ucirepo
    ds = fetch_ucirepo(id=602)
    df = pd.concat([ds.data.features, ds.data.targets], axis=1)
    os.makedirs(DATA_DIR, exist_ok=True)
    df.to_csv(RAW_PATH, index=False)
    return df


def audit(df, log):
    fitur = df.drop(columns="Class")
    log.append(f"Dimensi: {df.shape} | fitur numerik: {fitur.shape[1]} | kelas: {df['Class'].nunique()}")
    log.append(f"Missing value total: {int(df.isnull().sum().sum())}")
    log.append(f"Tipe non-numerik di fitur: {list(fitur.select_dtypes(exclude='number').columns)}")
    log.append(f"Nilai <= 0 pada fitur: {int((fitur <= 0).sum().sum())}")

    dup = df.duplicated(keep=False)
    log.append(f"Baris duplikat (kemunculan ke-2 dst): {int(df.duplicated().sum())}")
    log.append("Kelas pada baris duplikat:\n" + df[dup]["Class"].value_counts().to_string())
    # duplikat fitur identik tapi label berbeda = label ambigu
    konflik = df[fitur.duplicated(keep=False)].groupby(list(fitur.columns))["Class"].nunique()
    log.append(f"Kelompok fitur identik dengan label BERBEDA: {int((konflik > 1).sum())}")

    log.append("Distribusi kelas (%):\n" + (df["Class"].value_counts(normalize=True) * 100).round(2).to_string())

    korelasi = fitur.corr().abs()
    pasangan = [(a, b, round(korelasi.loc[a, b], 3))
                for i, a in enumerate(korelasi.columns) for b in korelasi.columns[i + 1:]
                if korelasi.loc[a, b] > 0.95]
    log.append("Pasangan fitur |r| > 0.95 (redundan):\n" + "\n".join(f"  {a} ~ {b}: {r}" for a, b, r in pasangan))


def bagi_data(df):
    X = df.drop(columns="Class"); y = df["Class"]
    X_train, X_tmp, y_train, y_tmp = train_test_split(X, y, test_size=0.30, random_state=SEED, stratify=y)
    X_val, X_test, y_val, y_test = train_test_split(X_tmp, y_tmp, test_size=0.50, random_state=SEED, stratify=y_tmp)
    return X_train, X_val, X_test, y_train, y_val, y_test


def cek_kebocoran(Xtr, Xv, Xte):
    tr = set(map(tuple, Xtr.values))
    return (sum(tuple(r) in tr for r in Xv.values),
            sum(tuple(r) in tr for r in Xte.values))


def main():
    log = []
    df = muat_data()
    audit(df, log)

    X_train, X_val, X_test, *_ = bagi_data(df)
    v_bocor, t_bocor = cek_kebocoran(X_train, X_val, X_test)
    log.append(f"[Tanpa hapus duplikat] baris val identik dgn train: {v_bocor}, test identik dgn train: {t_bocor}")

    if HAPUS_DUPLIKAT:
        n0 = len(df)
        df = df.drop_duplicates().reset_index(drop=True)
        log.append(f"Duplikat dihapus SEBELUM split: {n0} -> {len(df)} baris")

    X_train, X_val, X_test, y_train, y_val, y_test = bagi_data(df)
    v_bocor, t_bocor = cek_kebocoran(X_train, X_val, X_test)
    log.append(f"Ukuran split: train {len(X_train)}, val {len(X_val)}, test {len(X_test)}")
    log.append(f"[Setelah persiapan] val identik dgn train: {v_bocor}, test identik dgn train: {t_bocor}")

    for nama, Xs, ys in [("train", X_train, y_train), ("val", X_val, y_val), ("test", X_test, y_test)]:
        Xs.assign(Class=ys).to_csv(os.path.join(DATA_DIR, f"{nama}.csv"), index=False)

    teks = "\n\n".join(log)
    with open(os.path.join(DATA_DIR, "audit_data.txt"), "w", encoding="utf-8") as f:
        f.write(teks)
    print(teks)


if __name__ == "__main__":
    main()
