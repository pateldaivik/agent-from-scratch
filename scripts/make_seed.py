"""One-off: build data/tickets.csv from ticket-triage's train.csv (run from ticket-triage's venv).

190 random tickets + 10 that mention VPN, so the "find tickets about VPN" demo has hits.
cd ../ticket-triage && uv run python ../agent-from-scratch/scripts/make_seed.py
"""

from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "data" / "tickets.csv"
COLS = ["subject", "body", "queue", "priority"]

df = pd.read_csv("data/train.csv")[COLS].dropna(subset=["body"])
text = df.subject.fillna("") + " " + df.body
vpn = df[text.str.contains("VPN", case=False)].sample(10, random_state=42)
rest = df.drop(vpn.index).sample(190, random_state=42)
seed = pd.concat([rest, vpn]).sample(frac=1, random_state=42)  # shuffle so VPN isn't last
seed.to_csv(OUT, index=False)
print(f"{len(seed)} tickets ({len(vpn)} VPN) -> {OUT}")
