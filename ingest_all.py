"""Send one rag/ingest_pdf event per entry in catalog.json.

Usage:  uv run python ingest_all.py [doc_id ...]
With no arguments every catalog entry is sent; with doc_ids only those are.
"""
import json
import sys
from pathlib import Path

import inngest

ROOT = Path(__file__).resolve().parent

client = inngest.Inngest(app_id="rag_app", is_production=False)
catalog = json.loads((ROOT / "catalog.json").read_text())

wanted = set(sys.argv[1:])
events = []
for rel_path, meta in catalog.items():
    pdf = ROOT / rel_path
    if not pdf.exists():
        sys.exit(f"missing file: {pdf}")
    if wanted and meta["doc_id"] not in wanted:
        continue
    events.append(
        inngest.Event(
            name="rag/ingest_pdf",
            data={"pdf_path": str(pdf), "source_id": meta["doc_id"], "meta": meta},
        )
    )

if not events:
    sys.exit("no matching catalog entries")

ids = client.send_sync(events)
print(f"sent {len(ids)} ingest events; watch them at http://localhost:8288")
