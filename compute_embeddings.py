"""Run once to pre-compute embeddings and save to disk."""
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer

df = pd.read_excel("all orgs.xlsx")
df = df[~df["deleted"]].copy()
df = df[df["path"].str.startswith("77/") | (df["id"] == 77)].copy()
df["name_ru"] = df["name_ru"].fillna("").str.strip()
junk = {"Удалить", "Удалить1", "удалить", "Тест", "test", "test 0404", "тест 0404", "54", "62"}
df = df[~df["name_ru"].isin(junk)].reset_index(drop=True)

print(f"Loading model...")
model = SentenceTransformer("cointegrated/rubert-tiny2")

df["name_ru"] = df["name_ru"].apply(lambda x: str(x) if not isinstance(x, str) else x)
df = df[df["name_ru"].str.strip() != ""].reset_index(drop=True)

names = df["name_ru"].tolist()
ids   = df["id"].tolist()

print(f"Encoding {len(names)} organizations (this takes ~2 min on CPU)...")
embeddings = model.encode(
    names,
    batch_size=256,
    show_progress_bar=True,
    normalize_embeddings=True,   # cosine sim = dot product after this
)

embeddings = embeddings.astype(np.float16)
np.save("embeddings.npy", embeddings)
np.save("org_ids.npy", np.array(ids, dtype=np.int32))

print(f"\nDone. Saved embeddings {embeddings.shape} → {embeddings.nbytes / 1e6:.1f} MB")
print(f"      Saved org_ids    {len(ids)}")
