#!/usr/bin/env python3
"""
AMSFuse - Stage 2: turn each log template into a vector of numbers with DistilBERT.

What this script does
    The preparation scripts group log lines into templates (templates.parquet). A model
    cannot read text directly, so each template is turned into a list of 768 numbers (a
    "vector", also called an embedding). Templates with a similar meaning get similar
    vectors. This is done with DistilBERT, a small language model that has already been
    trained on a large amount of English text.

    The model is "frozen": it is used as it is and never trained further. So the vectors
    are the same for every dataset, which is what transfer between systems needs.

    Steps for each template:
      1. The placeholders <NUM>, <ID>, <IP> and Drain's <*> are replaced by plain words
         (number, id, address, value), so the model sees ordinary text.
      2. DistilBERT gives one vector per word piece (token).
      3. These are averaged ("mean pooling") into one vector for the template.
    The vectors are saved as float16 (half precision) to save space.

    Only the templates are embedded, not every log line, so this takes minutes. The
    models in Stage 3 read the saved vectors and never run DistilBERT themselves.
    A GPU makes it faster, but a CPU also works.

Usage
    python embed_templates.py --out-dir <Drive>/processed/rcaeval
    It looks for <out-dir>/<folder>/templates.parquet and writes next to it:
      templates_emb.npy   [number of templates, 768] float16
      templates_emb.json  how the vectors were made
    Folders that already have vectors are skipped (use --force to redo them).
"""
import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

MODEL = "distilbert-base-uncased"
MAX_LEN = 64      # longer templates are cut to 64 tokens. Almost all are shorter
BATCH = 256       # templates sent to the model at once
# placeholder in a template -> plain word given to the model
PLACEHOLDERS = {r"<\*>": " value ", r"<NUM>": " number ", r"<ID>": " id ", r"<IP>": " address ",
                r"<UUID>": " id ", r"<HEX>": " id ", r"<[A-Z]+>": " value "}


def readable(template: str) -> str:
    """Replace the placeholders in a template by plain words (step 1 above)."""
    t = template
    for pat, rep in PLACEHOLDERS.items():
        t = re.sub(pat, rep, t)
    return re.sub(r"\s+", " ", t).strip() or "empty"


def embed(texts, tok, model, device):
    """Return one mean-pooled DistilBERT vector per text (steps 2 and 3 above)."""
    import torch
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), BATCH):
            b = tok(texts[i:i + BATCH], padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt").to(device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(device == "cuda")):
                h = model(**b).last_hidden_state
            # average over the real tokens only. Padding tokens (added to make texts
            # the same length) have attention_mask 0 and are left out
            m = b["attention_mask"].unsqueeze(-1).to(h.dtype)
            v = (h * m).sum(1) / m.sum(1).clamp(min=1)
            out.append(v.float().cpu().numpy().astype(np.float16))
    return np.vstack(out) if out else np.zeros((0, 768), np.float16)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", required=True)            # holds one sub-folder per dataset or system
    ap.add_argument("--force", action="store_true")        # make the vectors again even if they exist
    a = ap.parse_args()
    import torch
    from transformers import AutoModel, AutoTokenizer
    torch.manual_seed(42)          # the same seed as the rest of the project
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else
                                 "  (no GPU found, running on the CPU, which is slower but works)"))
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL).to(device).eval()
    for p in model.parameters():        # frozen: the model's weights are never changed
        p.requires_grad_(False)
    for tpl_path in sorted(Path(a.out_dir).glob("*/templates.parquet")):
        sdir = tpl_path.parent
        if (sdir / "templates_emb.npy").exists() and not a.force:
            print(f"{sdir.name}: embeddings exist, skipping")
            continue
        t0 = time.time()
        tab = pd.read_parquet(tpl_path).sort_values("tpl_id")
        # row i of the vector file must belong to template i
        assert (tab["tpl_id"].to_numpy() == np.arange(len(tab))).all(), "template ids must be 0..n-1"
        texts = [readable(t) for t in tab["template"]]
        E = embed(texts, tok, model, device)
        np.save(sdir / "templates_emb.npy", E)
        info = {"model": MODEL, "frozen": True, "pooling": "mean over tokens", "max_length": MAX_LEN,
                "n_templates": int(len(tab)), "dim": int(E.shape[1]), "dtype": "float16",
                "device": device, "seconds": round(time.time() - t0, 1),
                "placeholder_words": PLACEHOLDERS, "examples": dict(zip(tab["template"].head(5), texts[:5]))}
        (sdir / "templates_emb.json").write_text(json.dumps(info, indent=1))
        print(f"{sdir.name}: {len(tab):,} templates embedded in {info['seconds']} s")


if __name__ == "__main__":
    main()
