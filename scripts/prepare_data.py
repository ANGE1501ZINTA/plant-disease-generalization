"""Audit de PlantVillage / PlantDoc et découpage sans fuite. data/raw n'est jamais modifié.

Usage (depuis la racine du projet) :
    python scripts/prepare_data.py --download      # clone les dépôts puis prépare tout
    python scripts/prepare_data.py                 # data/raw déjà rempli
Dépendances : pip install -r requirements.txt   (git >= 2.27 requis pour --download)
"""
import argparse
import hashlib
import json
import random
import re
import shutil
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import imagehash
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
SPLITS = PROC / "splits"

SEED = 42
RATIOS = {"train": 0.70, "validation": 0.15, "test": 0.15}
EXCLUDED_CLASSES = {"Tomato___Spider_mites_Two-spotted_spider_mite"}  # 2 images PlantDoc, 0 en test
NEAR_HAMMING = 6      # candidats quasi-doublons (pHash 64 bits)
NEAR_CORR = 0.95      # confirmation par corrélation des miniatures
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".jfif", ".tif", ".tiff"}

REPOS = {
    "PlantVillage": ("https://github.com/spMohanty/PlantVillage-Dataset",
                     "7f7ecc7e1eaca78107e3affe7cb5abd9427e139a"),
    "PlantDoc": ("https://github.com/pratikkayal/PlantDoc-Dataset",
                 "5467f6012d78d1c446145d5f582da6096f852ae8"),
}

# classe PlantDoc -> (classe PlantVillage, fiabilité de la correspondance)
MAPPING = {
    "Apple Scab Leaf": ("Apple___Apple_scab", "directe"),
    "Apple leaf": ("Apple___healthy", "directe (saine)"),
    "Apple rust leaf": ("Apple___Cedar_apple_rust", "à valider"),
    "Bell_pepper leaf spot": ("Pepper,_bell___Bacterial_spot", "à valider"),
    "Bell_pepper leaf": ("Pepper,_bell___healthy", "directe (saine)"),
    "Blueberry leaf": ("Blueberry___healthy", "directe (saine)"),
    "Cherry leaf": ("Cherry_(including_sour)___healthy", "directe (saine)"),
    "Corn Gray leaf spot": ("Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot", "directe"),
    "Corn leaf blight": ("Corn_(maize)___Northern_Leaf_Blight", "à valider"),
    "Corn rust leaf": ("Corn_(maize)___Common_rust_", "à valider"),
    "Peach leaf": ("Peach___healthy", "directe (saine)"),
    "Potato leaf early blight": ("Potato___Early_blight", "directe"),
    "Potato leaf late blight": ("Potato___Late_blight", "directe"),
    "Raspberry leaf": ("Raspberry___healthy", "directe (saine)"),
    "Soyabean leaf": ("Soybean___healthy", "directe (saine)"),
    "Squash Powdery mildew leaf": ("Squash___Powdery_mildew", "directe"),
    "Strawberry leaf": ("Strawberry___healthy", "directe (saine)"),
    "Tomato Early blight leaf": ("Tomato___Early_blight", "directe"),
    "Tomato Septoria leaf spot": ("Tomato___Septoria_leaf_spot", "directe"),
    "Tomato leaf bacterial spot": ("Tomato___Bacterial_spot", "directe"),
    "Tomato leaf late blight": ("Tomato___Late_blight", "directe"),
    "Tomato leaf mosaic virus": ("Tomato___Tomato_mosaic_virus", "directe"),
    "Tomato leaf yellow virus": ("Tomato___Tomato_Yellow_Leaf_Curl_Virus", "directe"),
    "Tomato leaf": ("Tomato___healthy", "directe (saine)"),
    "Tomato mold leaf": ("Tomato___Leaf_Mold", "directe"),
    "Tomato two spotted spider mites leaf": ("Tomato___Spider_mites Two-spotted_spider_mite", "directe"),
    "grape leaf black rot": ("Grape___Black_rot", "directe"),
    "grape leaf": ("Grape___healthy", "directe (saine)"),
}


# noms différents dans leaf-map.json
CLASS_ALIASES = {"Apple___Black_rot": "Apple_Frogeye Spot"}
SEQ_BLOCK = 20  # sans leaf_id : photos de numéros voisins gardées ensemble


def sequence_block(file_name, class_name):
    """Approximation : préfixe de prise de vue + tranche de SEQ_BLOCK numéros."""
    stem = Path(file_name.split("___")[-1]).stem.split(" copy")[0]
    match = re.match(r"^(.*?)(\d+)(?:\.\d+)?\D*$", stem)
    if not match:
        return ""
    return f"{class_name}|{match[1].strip().lower()}|{int(match[2]) // SEQ_BLOCK}"


def canon(name):
    return name.replace(" ", "_")


def safe_name(name):
    """Nom valide sous Windows, Linux et macOS. Le contenu du fichier ne change pas."""
    clean = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name)
    stem, suffix = Path(clean).stem, Path(clean).suffix
    if len(stem) > 80:
        stem = f"{stem[:70]}_{hashlib.md5(name.encode()).hexdigest()[:8]}"
    return stem.rstrip(" .") + suffix


def download():
    for name, (url, commit) in REPOS.items():
        dest = RAW / name
        wanted = ["color"] if name == "PlantVillage" else ["train", "test"]
        if all(any((dest / w).rglob("*.[jJpPwW]*")) for w in wanted):
            continue
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            git = ["git", "-C", tmp, "-c", "core.longpaths=true", "-c", "core.autocrlf=false"]
            subprocess.run(git + ["init", "-q"], check=True)
            subprocess.run(git + ["remote", "add", "origin", url], check=True)
            partial = ["--filter=blob:none"] if name == "PlantVillage" else []
            subprocess.run(git + ["fetch", "-q", "--depth", "1", *partial, "origin", commit], check=True)
            dest.mkdir(parents=True, exist_ok=True)
            if name == "PlantVillage":
                subprocess.run(git + ["sparse-checkout", "set", "raw/color"], check=True)
                subprocess.run(git + ["checkout", "-q", "FETCH_HEAD"], check=True)
                shutil.copytree(Path(tmp) / "raw" / "color", dest / "color", dirs_exist_ok=True)
                shutil.copy(Path(tmp) / "leaf-map.json", dest / "leaf-map.json")
            else:
                extract_blobs(git, dest, wanted)


def extract_blobs(git, dest, folders):
    """Écrit les fichiers sans « checkout » : certains noms PlantDoc sont illégaux sous Windows."""
    listing = subprocess.run(git + ["ls-tree", "-r", "-z", "FETCH_HEAD", "--", *folders],
                             check=True, capture_output=True).stdout.decode("utf-8").split("\0")
    seen = set()  # Windows et macOS ignorent la casse
    for entry in filter(None, listing):
        meta, path = entry.split("\t", 1)
        mode, kind, sha = meta.split()
        parts = path.split("/")
        if kind != "blob" or mode == "120000" or ".." in parts:
            continue
        target = dest.joinpath(*[safe_name(x) for x in parts])
        if str(target).lower() in seen:
            target = target.with_name(f"{target.stem}_{sha[:8]}{target.suffix}")
        seen.add(str(target).lower())
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(subprocess.run(git + ["cat-file", "blob", sha],
                                          check=True, capture_output=True).stdout)


def inspect(path_str):
    path = Path(path_str)
    data = path.read_bytes()
    row = {"path": path.relative_to(ROOT).as_posix(), "bytes": len(data),
           "md5": hashlib.md5(data).hexdigest(), "corrupt": False, "error": ""}
    try:
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            row.update(width=im.width, height=im.height, mode=im.mode, format=im.format)
            rgb = im.convert("RGB")  # décodage complet : détecte les fichiers tronqués
            row["phash"] = str(imagehash.phash(rgb))
    except Exception as exc:
        row.update(corrupt=True, error=f"{type(exc).__name__}: {exc}"[:150], phash="")
    return row


def thumb(rel):
    with Image.open(ROOT / rel) as im:
        a = np.asarray(im.convert("L").resize((64, 64)), dtype=np.float32).ravel()
    a -= a.mean()
    return a / (np.linalg.norm(a) or 1.0)


def leaf_id(file_name, class_name, leaf_map):
    key = file_name.replace("_final_masked", "").split("___")[-1].split("copy")[0]
    for ext in (".jpg", ".JPG", ".png", ".PNG"):
        key = key.replace(ext, "")
    accepted = {class_name.lower(), CLASS_ALIASES.get(class_name, class_name).lower()}
    for suggestion in leaf_map.get(key.strip().lower(), []):
        if suggestion.split(":::")[0].lower() in accepted:
            return suggestion.lower()
    return ""


class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, a, b):
        self.parent[self.find(a)] = self.find(b)


def build_table():
    files = []
    for dataset, subdirs in (("PlantVillage", ["color"]), ("PlantDoc", ["train", "test"])):
        for sub in subdirs:
            for p in sorted((RAW / dataset / sub).rglob("*")):
                if p.is_file() and p.suffix.lower() in EXTENSIONS:
                    files.append((dataset, sub, p))
    with ProcessPoolExecutor() as pool:
        rows = list(pool.map(inspect, [str(f[2]) for f in files], chunksize=64))
    for row, (dataset, sub, p) in zip(rows, files):
        original = p.parent.name
        target = original if dataset == "PlantVillage" else MAPPING[original][0]
        row.update(dataset=dataset, subset=sub, original_class=original, label=canon(target))
    df = pd.DataFrame(rows).sort_values("path").reset_index(drop=True)
    df["image_id"] = [f"{'pv' if d == 'PlantVillage' else 'pd'}_{i:06d}" for i, d in enumerate(df.dataset)]

    lm_path = RAW / "PlantVillage" / "leaf-map.json"
    leaf_map = json.loads(lm_path.read_text(encoding="utf-8")) if lm_path.exists() else {}
    if not leaf_map:
        raise SystemExit(f"{lm_path} introuvable : nécessaire pour grouper les photos d'une même feuille")
    df["leaf_id"] = [leaf_id(Path(r.path).name, r.original_class, leaf_map)
                     if r.dataset == "PlantVillage" else "" for r in df.itertuples()]
    df["seq_block"] = [sequence_block(Path(r.path).name, r.original_class)
                       if r.dataset == "PlantVillage" and not r.leaf_id else "" for r in df.itertuples()]
    return df


def find_duplicates(df):
    """Paires (i, j, type, distance). Exacts partout ; quasi-doublons selon le jeu."""
    pairs = []
    for _, idx in df.groupby("md5").groups.items():
        pairs += [(idx[0], j, "exact", 0) for j in idx[1:]]
    ok = df[~df.corrupt]
    index = ok.index.to_numpy()
    hashes = np.array([int(h, 16) for h in ok.phash], dtype=np.uint64)
    is_pd = (ok.dataset == "PlantDoc").to_numpy()
    cache = {}

    def get(i):
        if i not in cache:
            cache[i] = thumb(df.path[i])
        return cache[i]

    for a in range(len(index)):
        dist = np.bitwise_count(hashes[a + 1:] ^ hashes[a])
        for off in np.nonzero(dist <= NEAR_HAMMING)[0]:
            b = a + 1 + off
            i, j, d = index[a], index[b], int(dist[off])
            if df.md5[i] == df.md5[j]:
                continue
            # PlantVillage entre elles : fonds uniformes, seuil strict (pHash identique)
            if not (is_pd[a] or is_pd[b]) and d > 0:
                continue
            if float(get(i) @ get(j)) >= NEAR_CORR:
                pairs.append((i, j, "quasi", d))
    return pairs


def clean_and_split(df, pairs):
    uf = UnionFind(len(df))
    for i, j, *_ in pairs:
        uf.union(i, j)
    dup_root = [uf.find(i) for i in range(len(df))]
    for col in ("leaf_id", "seq_block"):
        for _, idx in df[df[col] != ""].groupby(col).groups.items():
            for j in idx[1:]:
                uf.union(idx[0], j)
    df["group_id"] = [f"g{uf.find(i):06d}" for i in range(len(df))]

    df["exclude_reason"] = ""
    df.loc[df.corrupt, "exclude_reason"] = "corrompue"
    # Doublons : étiquettes contradictoires -> tout retirer ; sinon garder un seul exemplaire,
    # en priorité celui du test PlantDoc.
    for _, g in df[~df.corrupt].groupby(pd.Series(dup_root)[~df.corrupt]):
        if len(g) < 2:
            continue
        if g.label.nunique() > 1:
            df.loc[g.index, "exclude_reason"] = "doublon à étiquettes contradictoires"
            continue
        rank = g.apply(lambda r: (0 if r.subset == "test" else 1 if r.dataset == "PlantDoc" else 2, r.path), axis=1)
        keep = rank.sort_values().index[0]
        df.loc[g.index.drop(keep), "exclude_reason"] = "doublon de " + df.image_id[keep]

    excluded = {canon(c) for c in EXCLUDED_CLASSES}
    common = {canon(v[0]) for v in MAPPING.values()} - excluded
    df["in_common_classes"] = df.label.isin(common)
    df["split"] = ""
    usable = (df.exclude_reason == "") & df.in_common_classes

    pdoc = usable & (df.dataset == "PlantDoc")
    df.loc[pdoc & (df.subset == "test"), "split"] = "test_plantdoc"
    df.loc[pdoc & (df.subset == "train"), "split"] = "reserve_plantdoc_train"

    rng = random.Random(SEED)
    pv = df[usable & (df.dataset == "PlantVillage")]
    for _, cls in pv.groupby("label", sort=True):
        groups = [g.index for _, g in cls.groupby("group_id", sort=True)]
        rng.shuffle(groups)
        counts = dict.fromkeys(RATIOS, 0)
        for idx in sorted(groups, key=len, reverse=True):
            name = max(RATIOS, key=lambda s: RATIOS[s] * len(cls) - counts[s])
            counts[name] += len(idx)
            df.loc[idx, "split"] = name
    df.loc[(df.split == "test") & (df.dataset == "PlantVillage"), "split"] = "test_plantvillage"
    df["class_index"] = df.label.map({c: i for i, c in enumerate(sorted(common))}).astype("Int64")
    return df


def check_no_leak(df):
    used = df[df.split != ""]
    assert used.groupby("group_id").split.nunique().max() == 1, "un groupe traverse deux ensembles"
    assert used.md5.is_unique, "doublon exact restant"
    assert not used.corrupt.any()


def write_outputs(df, pairs, copy_images):
    SPLITS.mkdir(parents=True, exist_ok=True)
    folders = {"train": "train", "validation": "validation", "test_plantvillage": "test/plantvillage",
               "test_plantdoc": "test/plantdoc", "reserve_plantdoc_train": "reserve/plantdoc_train"}
    df["processed_path"] = [
        f"data/processed/{folders[r.split]}/{r.label}/{r.image_id}{Path(r.path).suffix.lower()}" if r.split else ""
        for r in df.itertuples()]
    if copy_images:
        for sub in ("train", "validation", "test", "reserve"):
            shutil.rmtree(PROC / sub, ignore_errors=True)
        for r in df[df.split != ""].itertuples():
            dest = ROOT / r.processed_path
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / r.path, dest)

    for sub in ("train", "validation", "test"):  # conserve l'arborescence dans Git
        (PROC / sub).mkdir(parents=True, exist_ok=True)
        (PROC / sub / ".gitkeep").touch()

    cols = ["image_id", "path", "processed_path", "dataset", "subset", "original_class", "label",
            "class_index", "in_common_classes", "split", "group_id", "leaf_id", "seq_block", "exclude_reason",
            "width", "height", "mode", "format", "bytes", "md5", "phash", "corrupt", "error"]
    df[cols].to_csv(SPLITS / "all_images.csv", index=False)
    for name in folders:
        df[df.split == name][cols[:9] + ["group_id"]].to_csv(SPLITS / f"{name}.csv", index=False)

    pd.DataFrame([
        {"plantdoc_class": k, "plantvillage_class": v[0], "label": canon(v[0]), "correspondance": v[1],
         "retenue": v[0] not in EXCLUDED_CLASSES} for k, v in MAPPING.items()
    ]).to_csv(SPLITS / "class_mapping.csv", index=False)

    raw_counts = df.assign(src=df.dataset + "_" + df.subset).pivot_table(
        index="label", columns="src", values="path", aggfunc="count", fill_value=0).add_prefix("brut_")
    split_counts = df[df.split != ""].pivot_table(
        index="label", columns="split", values="path", aggfunc="count", fill_value=0)
    raw_counts.join(split_counts).fillna(0).astype(int).to_csv(SPLITS / "distribution.csv")

    pd.DataFrame([{"image_a": df.path[i], "image_b": df.path[j], "type": t, "distance": d,
                   "label_a": df.label[i], "label_b": df.label[j]} for i, j, t, d in pairs],
                 columns=["image_a", "image_b", "type", "distance", "label_a", "label_b"]
                 ).to_csv(SPLITS / "duplicates.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--no-copy", action="store_true", help="ne produire que les CSV")
    args = ap.parse_args()
    if args.download:
        download()
    df = build_table()
    pairs = find_duplicates(df)
    df = clean_and_split(df, pairs)
    check_no_leak(df)
    write_outputs(df, pairs, not args.no_copy)

    print("images :", df.groupby(["dataset", "subset"]).size().to_dict())
    print("corrompues :", int(df.corrupt.sum()))
    print("paires doublons :", pd.Series([(df.dataset[i] + "/" + df.subset[i], df.dataset[j] + "/" + df.subset[j], t)
                                          for i, j, t, _ in pairs]).value_counts().to_dict())
    print("exclusions :", df.exclude_reason.str.replace(r" de p._\d+", "", regex=True)
          .value_counts().to_dict())
    print("splits :", df[df.split != ""].split.value_counts().to_dict())
    pv = df[df.dataset == "PlantVillage"]
    print("couverture leaf_id :", round((pv.leaf_id != "").mean(), 3))
    print(pv.assign(c=pv.leaf_id != "").groupby("label").c.mean().round(2).sort_values().head(12).to_dict())
    print("formats/modes :", df.groupby(["dataset", "format", "mode"]).size().to_dict())


if __name__ == "__main__":
    main()