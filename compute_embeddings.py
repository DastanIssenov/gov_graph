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
df["name_ru"] = df["name_ru"].apply(lambda x: str(x) if not isinstance(x, str) else x)
df = df[df["name_ru"].str.strip() != ""].reset_index(drop=True)

# multilingual-e5-small: purpose-built retrieval model, requires "passage: " prefix
print("Loading model: intfloat/multilingual-e5-small ...")
model = SentenceTransformer("intfloat/multilingual-e5-small")

names = df["name_ru"].tolist()
ids   = df["id"].tolist()

# e5 models require "passage: " prefix for documents
passages = ["passage: " + n for n in names]

print(f"Encoding {len(passages)} organizations...")
embeddings = model.encode(
    passages,
    batch_size=256,
    show_progress_bar=True,
    normalize_embeddings=True,
)

embeddings = embeddings.astype(np.float16)
np.save("embeddings.npy", embeddings)
np.save("org_ids.npy", np.array(ids, dtype=np.int32))

print(f"\nDone. Saved embeddings {embeddings.shape} → {embeddings.nbytes / 1e6:.1f} MB")
print(f"      Saved org_ids    {len(ids)}")
