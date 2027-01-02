"""Restore the latest cumulative CASPER archive artifact from GitHub Actions."""
from __future__ import annotations
import argparse, os, tempfile, zipfile
from pathlib import Path
import requests
from v8_casper_archive import load_archive

REPO="marcouse/Bitcoin-Polymarket-Contract-Predictor"
ARTIFACT_NAME="casper-external-archive"


def restore(destination="data/casper_external_archive.jsonl"):
    token=os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if not token:
        raise RuntimeError("GITHUB_TOKEN is required to restore the prior archive.")
    headers={"Authorization":f"Bearer {token}","Accept":"application/vnd.github+json",
             "X-GitHub-Api-Version":"2022-11-28"}
    response=requests.get(f"https://api.github.com/repos/{REPO}/actions/artifacts",
                          params={"name":ARTIFACT_NAME,"per_page":100},
                          headers=headers,timeout=20)
    response.raise_for_status()
    artifacts=[a for a in response.json().get("artifacts",[]) if not a.get("expired")]
    target=Path(destination); target.parent.mkdir(parents=True,exist_ok=True)
    if not artifacts:
        target.write_text("",encoding="utf-8")
        return {"restored":False,"reason":"No prior archive artifact exists.","records":0}
    artifact=max(artifacts,key=lambda x:x.get("created_at",""))
    download=requests.get(artifact["archive_download_url"],headers=headers,timeout=60)
    download.raise_for_status()
    with tempfile.TemporaryDirectory() as tmp:
        archive=Path(tmp)/"archive.zip"
        archive.write_bytes(download.content)
        with zipfile.ZipFile(archive) as zf:
            candidates=[n for n in zf.namelist() if n.endswith("casper_external_archive.jsonl")]
            if not candidates: raise ValueError("Latest artifact has no CASPER JSONL archive.")
            content=zf.read(candidates[0])
        target.write_bytes(content)
    records=load_archive(target)
    return {"restored":True,"artifact_id":artifact["id"],"records":len(records),
            "last_captured_at":records[-1]["captured_at"] if records else None}


def main():
    p=argparse.ArgumentParser(); p.add_argument("command",choices=["restore"])
    p.add_argument("--output",default="data/casper_external_archive.jsonl")
    a=p.parse_args(); print(restore(a.output))
if __name__=="__main__": main()
