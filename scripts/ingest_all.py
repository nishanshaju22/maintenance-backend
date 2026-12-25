"""Send one rag/ingest_pdf event per entry in catalog.json.

Usage:  uv run python scripts/ingest_all.py [--direct] [doc_id ...]
With no doc_ids every catalog entry is used. By default events go to Inngest
(handled by the running server); --direct ingests in this process instead,
one manual at a time, with no server needed.
"""
import json
import sys
from pathlib import Path

import inngest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

client = inngest.Inngest(app_id="pitwall_backend", is_production=False)
catalog = json.loads((ROOT / "data" / "catalog.json").read_text())

direct = "--direct" in sys.argv
wanted = {a for a in sys.argv[1:] if not a.startswith("--")}
events, jobs = [], []
for rel_path, meta in catalog.items():
    pdf = ROOT / rel_path
    if not pdf.exists():
        sys.exit(f"missing file: {pdf}")
    if wanted and meta["doc_id"] not in wanted:
        continue
    jobs.append((str(pdf), meta))
    events.append(
        inngest.Event(
            name="rag/ingest_pdf",
            data={"pdf_path": str(pdf), "source_id": meta["doc_id"], "meta": meta},
        )
    )

if not events:
    sys.exit("no matching catalog entries")

if direct:
    import time
    from rag.ingest import ingest_pdf
    total = 0
    for n, (pdf, meta) in enumerate(jobs, 1):
        t = time.time()
        c = ingest_pdf(pdf, meta["doc_id"], meta)
        total += c
        print(f"[{n}/{len(jobs)}] {meta['doc_id']}: {c} chunks in {time.time() - t:.0f}s", flush=True)
    print(f"done: {total} chunks")
    sys.exit(0)

ids = client.send_sync(events)
print(f"sent {len(ids)} ingest events; watch them at http://localhost:8288")
