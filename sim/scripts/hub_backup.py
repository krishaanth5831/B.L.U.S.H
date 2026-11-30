"""Every Hugging Face repo of an account, downloaded into a folder and checked against the Hub's own record of each file
(K7 2026-11-30: "put all the datasets and training policy checkpoins on the drive and free up the hub"; the Hub repos
are deleted only after this check passed on the Drive copy). Used by sim/colab_hub_to_drive.ipynb (on Colab, into the
mounted Drive); runs anywhere with huggingface_hub (tested on the laptop on two small repos, 2026-11-30).

    copy(api, repo_id, repo_type, dest)   -> the Hub's file list of main (path -> size, sha256 or git sha1)
    check(record, dest)                   -> (ok, problems): every file there, same size, same hash
A file the Hub stores in LFS (videos, parquet, safetensors) is checked by sha256 (the Hub's lfs.sha256); a small
file in git (json, md) by its git blob sha1 (sha1 of b"blob <size>\\0" + content), which is the Hub's blob_id.
"""
import hashlib
import os

from huggingface_hub import snapshot_download
from huggingface_hub.hf_api import RepoFile

BLOCK = 1 << 24                  # 16 MB reads


def record_of(api, repo_id, repo_type):
    """The Hub's own record of main: {path: dict(size, sha256 or sha1)}."""
    out = {}
    for f in api.list_repo_tree(repo_id, repo_type=repo_type, recursive=True, expand=True):
        if isinstance(f, RepoFile):              # folders are listed too
            out[f.path] = (dict(size=int(f.size), sha256=f.lfs.sha256) if f.lfs else
                           dict(size=int(f.size), sha1=f.blob_id))
    return out


def copy(api, repo_id, repo_type, dest):
    """Download main into dest (resumes: files already there with the right size are skipped by huggingface_hub)."""
    record = record_of(api, repo_id, repo_type)
    snapshot_download(repo_id, repo_type=repo_type, local_dir=dest, max_workers=4)
    return record


def file_hashes(path, git_size=None):
    """(sha256, git blob sha1) of one file in a single read."""
    h256, h1 = hashlib.sha256(), hashlib.sha1()
    h1.update(f"blob {os.path.getsize(path) if git_size is None else git_size}\0".encode())
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(BLOCK), b""):
            h256.update(block)
            h1.update(block)
    return h256.hexdigest(), h1.hexdigest()


def check(record, dest):
    """Every file of the Hub's record in dest with the same size and hash. Returns (ok, problems)."""
    problems = []
    for path, want in sorted(record.items()):
        p = os.path.join(dest, path)
        if not os.path.isfile(p):
            problems.append(f"missing {path}")
            continue
        size = os.path.getsize(p)
        if size != want["size"]:
            problems.append(f"size {path}: {size} != {want['size']}")
            continue
        sha256, sha1 = file_hashes(p)
        if "sha256" in want and sha256 != want["sha256"]:
            problems.append(f"sha256 {path}")
        if "sha1" in want and sha1 != want["sha1"]:
            problems.append(f"git sha1 {path}")
    return not problems, problems
