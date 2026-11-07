"""Create a portable evidence archive without duplicating large model weights."""
import hashlib
import json
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parent
DEST = ROOT / "exports/backbone_experiment_2026-10-23"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def main():
    DEST.mkdir(parents=True, exist_ok=False)
    selected = set()
    for path in ROOT.iterdir():
        if path.is_file() and path.suffix in {".py", ".json", ".sh", ".md", ".txt"}:
            selected.add(path)
    for folder in ("review", "reports", "test1000_qm9", "validation_qm9",
                   "logs", "data/qm9_experiment", "data/qm9_reference"):
        for path in (ROOT / folder).rglob("*"):
            if path.is_file() and path.suffix != ".lock":
                selected.add(path)
    for folder in ("runs_qm9", "runs_qm9_batch4", "runs_qm9_rcmt500", "smoke", "evaluation_checkpoints"):
        for path in (ROOT / folder).rglob("*"):
            if path.is_file() and path.suffix in {".json", ".log", ".txt"}:
                selected.add(path)
    for path in (ROOT / "prepared_qm9/qwen35_4b").rglob("*"):
        if path.is_file() and (path.suffix == ".json" or "tokenizer" in path.parts):
            selected.add(path)
    inventory = []
    for folder in ("models", "runs_qm9", "runs_qm9_batch4", "runs_qm9_rcmt500", "evaluation_checkpoints", "prepared_qm9"):
        for path in (ROOT / folder).rglob("*"):
            if path.is_file() and path not in selected:
                inventory.append({"path":str(path.relative_to(ROOT)),"absolute_path":str(path),
                                  "bytes":path.stat().st_size})
    (DEST / "LARGE_FILES_LOCAL.json").write_text(json.dumps(inventory, indent=2))
    readme = """# Backbone experiment archive

## Start here

- Final R1-2 response: review/R1-2-backbone-test1000-response.md
- Full reviewer working response: review/Chem3DLLM-response-backbone.md
- Experimental results (including geometric diagnostics): reports/backbone_validation_results.md
- Test sample and primary outputs: test1000_qm9/qwen35_4b/
- Earlier validation outputs: validation_qm9/qwen35_4b/
- Curves, timing/batch report: reports/
- Code, configs, environment instructions: root-level files
- Reconstructed QM9 data, split and audit/source records: data/

This archive contains the same-500-update comparison on the same 1,000 sampled
test records, not an evaluation of all 13,000 test records. Earlier notes and
validation-stage drafts are historical; use the final test1000 response above.
The reply summarizes experiments; it does not embed every raw log or data file.
Manuscript integration/page references remain separate from this completed reply.

## Large artifacts

Model weights, optimizer/RNG states, tokenized JSONL data and installed Python/
CUDA environments are not duplicated into the archive. Existing weights and
prepared data remain on the server; LARGE_FILES_LOCAL.json lists their paths
and sizes. Inference checkpoints: runs_qm9_rcmt500/qwen35_4b/rcmt/checkpoint-500
and runs_qm9_batch4/qwen35_4b/sdf/checkpoint-500. Their weight hashes are recorded
in test1000_qm9/qwen35_4b/selection.json. Tokenized data can be regenerated from
the included reconstructed SDF, split, code and tokenizer using the documented
environment. No original artifact is removed by archiving.

## Integrity and portability

MANIFEST.json lists SHA256 and size for every source file in this archive.
Paths within the archive are relative. Historical configs/logs still contain
server paths; adapt them before rerunning on another machine. The archive is
stored on the shared server; download it to obtain a copy on your own computer.
"""
    (DEST / "README.md").write_text(readme)
    records = [{"path":str(p.relative_to(ROOT)),"bytes":p.stat().st_size,"sha256":digest(p)}
               for p in sorted(selected)]
    (DEST / "MANIFEST.json").write_text(json.dumps(records, indent=2))
    output = DEST.parent / (DEST.name + ".tar.gz")
    if output.exists():
        raise FileExistsError(output)
    with tarfile.open(output, "w:gz", compresslevel=3) as archive:
        for path in sorted(selected):
            archive.add(path, arcname=str(path.relative_to(ROOT)), recursive=False)
        for path in sorted(DEST.iterdir()):
            archive.add(path, arcname="ARCHIVE/"+path.name, recursive=False)
    # Verify archived bytes against the source manifest, not just tar headers.
    with tarfile.open(output, "r:gz") as archive:
        for record in records:
            stream = archive.extractfile(record["path"])
            h = hashlib.sha256()
            for block in iter(lambda: stream.read(8 * 1024**2), b""):
                h.update(block)
            assert h.hexdigest() == record["sha256"], record["path"]
    checksum = digest(output)
    output.with_suffix(output.suffix+".sha256").write_text(checksum+"  "+output.name+"\n")
    print(json.dumps({"archive":str(output),"files":len(records),"bytes":output.stat().st_size,
                      "sha256":checksum,"verified":True}))


if __name__ == "__main__":
    main()
