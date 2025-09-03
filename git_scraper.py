"""
GitHub miner for OpenMP data-race fixes: issue/PR → patch pairs → JSONL dataset.

Prereqs:
  - Python 3.10+
  - pip install: requests, tenacity, python-dateutil, tqdm, regex
  - A GitHub token in env: GITHUB_TOKEN (scopes: public_repo is enough for public data)

Notes:
  * This mines candidates; you should still manually/automatically validate with TSan/Archer/LLOV.
    - Archer (OpenMP race detector): https://github.com/PRUNERS/archer
    - LLOV (static OpenMP race checker): https://github.com/utpalbora/LLOV
    - DataRaceBench (ground-truth OpenMP races/non-races): https://github.com/LLNL/dataracebench

Output:
  ./out/openmp_race_dataset.jsonl with entries like:
  {
    "repo": "owner/name",
    "issue": {"number": 123, "title": "...", "url": "..."},
    "pr": {"number": 456, "title": "...", "url": "...", "merged_at": "..."},
    "linkage": {"reason": "closing_keyword|title_overlap|comment_reference"},
    "commits": {"base_sha": "...", "merge_sha": "..."},
    "files": [{"filename": "src/foo.c", "status": "modified"}],
    "diff": "unified diff...",
    "openmp_cues": {"before_count": 3, "after_count": 4},
    "fix_cues": {"atomic": True, "critical": False, "reduction": False,
                 "private": True, "firstprivate": False, "barrier": False},
    "labels": {"is_openmp": True, "is_probable_race_fix": True},
    "confidence": 0.78
  }

Strategy (high-level):
  1) Discover repos with OpenMP: code search for '#pragma omp' (language:C,C++,Fortran), rank by stars.
  2) Per repo, search issues/PRs with race-related keywords.
  3) For each matching PR:
       - Check for linkage to an issue (closing keywords 'fixes/closes/resolves #N').
       - Download patch (diff) and changed files.
       - Heuristically accept if patch touches files with OpenMP pragmas and inserts typical fixes:
           e.g., 'atomic', 'critical', 'reduction(', '(first)?private\\s*\\(', 'barrier', 'ordered'.
  4) Serialize a JSONL corpus. (Optional) run a verifier pipeline (TSan/Archer) to label ground truth.

Caveats:
  - GitHub search APIs are rate limited; this script is backoff-aware but you may want to save/restore state.
  - Licensing: store diffs + metadata and keep repo/license attribution. Respect each project's license.
  - Build verification is project-specific; the provided stubs show where to integrate it.

Author: (you)
"""

from __future__ import annotations
import os, sys, json, time, re, math, pathlib, textwrap, subprocess
from dataclasses import dataclass, asdict
from typing import List, Dict, Any, Optional, Iterable, Tuple
import requests
from requests.exceptions import HTTPError
from tenacity import retry, wait_exponential, stop_after_attempt
from dateutil import parser as dateparser
from tqdm import tqdm
import regex as reg
import hashlib
import requests
import argparse
from urllib.parse import quote_plus
# -----------------------------------
# Config
# -----------------------------------
BATCH_SIZE = 20         # repos per run
CACHE_DIR = pathlib.Path("cache")
CACHE_DIR.mkdir(exist_ok=True)
OUTDIR = pathlib.Path("out")
OUTDIR.mkdir(exist_ok=True)

GITHUB_TOKEN = "YOUR_TOKEN"
if not GITHUB_TOKEN:
    raise SystemExit("Please set GITHUB_TOKEN env var.")

token_index = 0

GQL = "https://api.github.com/graphql"
REST = "https://api.github.com"

HEADERS = {
    "Authorization": f"Bearer {GITHUB_TOKEN}",
    "Accept": "application/vnd.github+json",
    "X-Github-Api-Version": "2022-11-28"
}

# -----------------------------------
# Caching layer
# -----------------------------------
def cache_key(url, params=None):
    key = url + json.dumps(params or {}, sort_keys=True)
    return hashlib.sha1(key.encode()).hexdigest()

def cached_get(url, params=None, expire_hours=24):
    """Cache GET responses to disk so we don't hit the API repeatedly."""
    key = cache_key(url, params)
    path = CACHE_DIR / f"{key}.json"
    if path.exists() and (time.time() - path.stat().st_mtime < expire_hours * 3600):
        return json.loads(path.read_text())

    data = rest_get(url, params=params).json()
    path.write_text(json.dumps(data))
    return data

def load_progress():
    path = OUTDIR / "progress.json"
    if path.exists():
        return json.loads(path.read_text())
    return {"processed": []}

def save_progress(state):
    path = OUTDIR / "progress.json"
    path.write_text(json.dumps(state, indent=2))
# -------------------------------
# Utilities
# -------------------------------

def save_jsonl(path: pathlib.Path, rows: Iterable[dict]) -> None:
    with path.open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

def jprint(obj): print(json.dumps(obj, indent=2, ensure_ascii=False))

# -----------------------------------
# Rate-limit safe rest_get
# -----------------------------------
class RateLimitSleep(Exception):
    def __init__(self, sleep_for, reset_time):
        self.sleep_for = sleep_for
        self.reset_time = reset_time
        super().__init__(f"Rate limited. Sleep {sleep_for}s until {reset_time}")
        
def rest_get_once(url, params=None, headers=None):
    merged_headers = {**HEADERS, **(headers or {})}
    r = requests.get(url, headers=merged_headers, params=params, timeout=60)

    if r.status_code in (403, 429):  # handle both forbidden + too many requests
        if "rate limit" in r.text.lower() or r.status_code == 429 or r.status_code == 403:
            reset = r.headers.get("X-RateLimit-Reset")
            reset_ts = int(reset) if reset else int(time.time()) + 60
            sleep_for = max(0, reset_ts - int(time.time()) + 5)
            reset_time = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(reset_ts))
            raise RateLimitSleep(sleep_for, reset_time)

    r.raise_for_status()
    return r

def rest_get(url, params=None, headers=None):
    """Retry loop that sleeps until reset instead of exiting."""
    while True:
        try:
            return rest_get_once(url, params=params, headers=headers)
        except RateLimitSleep as rl:
            print(f"Rate limited. Sleeping {rl.sleep_for}s (until {rl.reset_time})...")
            time.sleep(rl.sleep_for)
            print("Retrying request...")

@retry(wait=wait_exponential(min=1, max=30), stop=stop_after_attempt(5))
def gql_post(query, variables=None):
    r = requests.post(GQL, headers=HEADERS, json={"query": query, "variables": variables or {}}, timeout=90)
    r.raise_for_status()
    data = r.json()
    if "errors" in data:
        raise RuntimeError(f"GraphQL errors: {data['errors']}")
    return data

# -------------------------------
# Discovery: find OpenMP repos
# -------------------------------

def search_openmp_repos(max_repos: int = 200,
                        start_state: Dict[str, Any] = None) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Use GitHub code search to find files containing '#pragma omp' in C/C++/Fortran.
    Aggregates by repo, fetches metadata, ranks/limits.
    Supports resume via start_state (lang, shard, page).
    Shards are based on pushed date ranges instead of stars.
    Also ensures important repos (e.g., DataraceBench) are always included.
    """
    import datetime

    langs = ["C", "C++", "Fortran"]
    # Example date shards: adjust depending on how far back you want to search
    date_shards = [
        "pushed:2025-01-01..2025-07-31",
        "pushed:2024-01-01..2024-12-31",
        "pushed:2023-01-01..2023-12-31",
        "pushed:2022-01-01..2022-12-31",
        "pushed:2021-01-01..2021-12-31",
        "pushed:2020-01-01..2020-12-31",
        "pushed:2019-01-01..2019-12-31",
        "pushed:2018-01-01..2018-12-31",
        "pushed:2017-01-01..2017-12-31",
        "pushed:2016-01-01..2016-12-31",
        "pushed:2015-01-01..2015-12-31",
    ]
    def q_template(lang: str, date_range: str) -> str:
        """
        Returns a GitHub code search query for OpenMP keywords.
        Works for C/C++ (#pragma omp) and Fortran (!$omp, c$omp, $omp)
        without URL-encoding special characters.
        """
        if lang in ("C", "C++"):
            return f'"#pragma omp" language:{lang} {date_range}'
        elif lang == "Fortran":
            # GitHub search supports quotes around !$omp etc.
            return f'"omp" language:{lang} {date_range}'
        else:
            raise ValueError(f"Unsupported language: {lang}")

    seen_repos = {}

    # restore resume state
    start_lang_idx = langs.index(start_state.get("lang", langs[0])) if start_state else 0
    start_shard_idx = start_state.get("shard", 0) if start_state else 0
    start_page = start_state.get("page", 1) if start_state else 1

    # whitelist important repos
    important_repos = ["LLNL/dataracebench"]

    for lang_idx in range(start_lang_idx, len(langs)):
        lang = langs[lang_idx]

        for shard_idx in range(start_shard_idx if lang_idx == start_lang_idx else 0, len(date_shards)):
            date_range = date_shards[shard_idx]
            page = start_page if (lang_idx == start_lang_idx and shard_idx == start_shard_idx) else 1

            while len(seen_repos) < max_repos and page <= 10:
                query = q_template(lang, date_range)
                # encode only once
                encoded_query = quote_plus(query)

                url = f"{REST}/search/code?q={encoded_query}&per_page=100&page={page}"
                resp = rest_get(url).json()

                for item in resp.get("items", []):
                    repo = item["repository"]
                    key = repo["full_name"]
                    if key not in seen_repos:
                        seen_repos[key] = {
                            "full_name": key,
                            "stargazers_count": repo.get("stargazers_count", 0),
                            "forks_count": repo.get("forks_count", 0),
                            "language": repo.get("language"),
                            "html_url": repo.get("html_url"),
                        }

                if len(resp.get("items", [])) < 100:
                    break
                page += 1

                # Save incremental progress
                last_state = {"lang": lang, "shard": shard_idx, "page": page}
                yield None, last_state

    # Ensure important repos are always included
    for repo_name in important_repos:
        if repo_name not in seen_repos:
            query = q_template(lang, date_range)
            # encode only once
            encoded_query = quote_plus(query)

            url = f"{REST}/search/code?q={encoded_query}&per_page=100&page={page}"
            resp = rest_get(url).json()

            if resp.get("items"):
                r = resp["items"][0]["repository"]
                seen_repos[repo_name] = {
                    "full_name": repo_name,
                    "stargazers_count": r.get("stargazers_count", 0),
                    "forks_count": r.get("forks_count", 0),
                    "language": r.get("language"),
                    "html_url": r.get("html_url"),
                }

    # Rank by stars and take top N
    repos = sorted(seen_repos.values(), key=lambda r: r["stargazers_count"], reverse=True)[:max_repos]
    yield repos, {"lang": langs[-1], "shard": len(date_shards) - 1, "page": page}


# -------------------------------
# Mining issues/PRs for races
# -------------------------------

import re as reg
from typing import List, Dict, Any, Tuple, Iterable, Optional

# Broader keyword set (normalize everything to lowercase later)
RACE_KEYWORDS = [
    "data race", "race condition", "race-condition", "racy", "racing",
    "ThreadSanitizer", "tsan", "thread sanitizer",
    "Archer", "OMPRacer", "LLOV",
    "OpenMP race", "omp race"
]

CLOSING = ["fixes", "closes", "resolves", "fixed", "closed", "resolved"]


OPENMP_REGEX = re.compile(r"""
    ^[+\-]?\s*                      # Optional diff sign (+/-) and whitespace
    (?:\#\s*pragma|!\$omp|c\$omp|\$omp)\s+omp\s+
    (?:                             # Use non-capturing group for all directives
        atomic
      | barrier
      | critical
      | reduction
      | private
      | firstprivate
      | shared
      | ordered
      | taskgroup
      | taskloop
      | taskwait
      | task
      | depend
      | parallel\s+for
      | parallel\s+sections
      | parallel
      | sections
      | master
      | single
      | simd
      | threadprivate
      | distribute
      | teams
      | target
    )
""", re.I | re.M | re.X)

FIX_CUES = {
    "atomic": reg.compile(r"(#\s*pragma\s+omp\s+atomic|!\$omp\s+atomic|c\$omp\s+atomic|\$omp\s+atomic|\batomic\b)", reg.I),
    "barrier": reg.compile(r"(#\s*pragma\s+omp\s+barrier|!\$omp\s+barrier|c\$omp\s+barrier|\$omp\s+barrier|\bbarrier\b)", reg.I),
    "critical": reg.compile(r"(#\s*pragma\s+omp\s+critical|!\$omp\s+critical|c\$omp\s+critical|\$omp\s+critical|\bcritical\b)", reg.I),
    "ordered": reg.compile(r"(#\s*pragma\s+omp\s+ordered|!\$omp\s+ordered|c\$omp\s+ordered|\$omp\s+ordered|\bordered\b)", reg.I),

    # Clauses
    "reduction": reg.compile(r"\breduction\s*\(", reg.I),
    "private": reg.compile(r"\bprivate\s*\(", reg.I),
    "firstprivate": reg.compile(r"\bfirstprivate\s*\(", reg.I),
    "shared": reg.compile(r"\bshared\s*\(", reg.I),
    "depend": reg.compile(r"\bdepend\s*\(", reg.I),

    # Parallel constructs
    "parallel_for": reg.compile(r"(#\s*pragma\s+omp\s+parallel\s+for|!\$omp\s+parallel\s+for|c\$omp\s+parallel\s+for|\$omp\s+parallel\s+for)", reg.I),
    "parallel_sections": reg.compile(r"(#\s*pragma\s+omp\s+parallel\s+sections|!\$omp\s+parallel\s+sections|c\$omp\s+parallel\s+sections|\$omp\s+parallel\s+sections)", reg.I),
    "parallel": reg.compile(r"(#\s*pragma\s+omp\s+parallel|!\$omp\s+parallel|c\$omp\s+parallel|\$omp\s+parallel)", reg.I),

    # Worksharing
    "sections": reg.compile(r"(#\s*pragma\s+omp\s+sections|!\$omp\s+sections|c\$omp\s+sections|\$omp\s+sections)", reg.I),
    "single": reg.compile(r"(#\s*pragma\s+omp\s+single|!\$omp\s+single|c\$omp\s+single|\$omp\s+single)", reg.I),
    "master": reg.compile(r"(#\s*pragma\s+omp\s+master|!\$omp\s+master|c\$omp\s+master|\$omp\s+master)", reg.I),
    "simd": reg.compile(r"(#\s*pragma\s+omp\s+simd|!\$omp\s+simd|c\$omp\s+simd|\$omp\s+simd)", reg.I),
    "for": reg.compile(r"(#\s*pragma\s+omp\s+for|!\$omp\s+for|c\$omp\s+for|\$omp\s+for)", reg.I),

    # Tasks
    "task": reg.compile(r"(#\s*pragma\s+omp\s+task|!\$omp\s+task|c\$omp\s+task|\$omp\s+task|\btask\b)", reg.I),
    "taskgroup": reg.compile(r"(#\s*pragma\s+omp\s+taskgroup|!\$omp\s+taskgroup|c\$omp\s+taskgroup|\$omp\s+taskgroup)", reg.I),
    "taskloop": reg.compile(r"(#\s*pragma\s+omp\s+taskloop|!\$omp\s+taskloop|c\$omp\s+taskloop|\$omp\s+taskloop)", reg.I),
    "taskwait": reg.compile(r"(#\s*pragma\s+omp\s+taskwait|!\$omp\s+taskwait|c\$omp\s+taskwait|\$omp\s+taskwait)", reg.I),

    # Data environment
    "threadprivate": reg.compile(r"(#\s*pragma\s+omp\s+threadprivate|!\$omp\s+threadprivate|c\$omp\s+threadprivate|\$omp\s+threadprivate)", reg.I),

    # Distribute/teams/target
    "distribute": reg.compile(r"(#\s*pragma\s+omp\s+distribute|!\$omp\s+distribute|c\$omp\s+distribute|\$omp\s+distribute)", reg.I),
    "teams": reg.compile(r"(#\s*pragma\s+omp\s+teams|!\$omp\s+teams|c\$omp\s+teams|\$omp\s+teams)", reg.I),
    "target": reg.compile(r"(#\s*pragma\s+omp\s+target|!\$omp\s+target|c\$omp\s+target|\$omp\s+target)", reg.I),
}



def search_repo_race_prs_and_linked(full_name: str, max_items: int = 100) -> List[Dict[str, Any]]:
    """
    Search PRs in a repo for race-related text, including PRs linked from
    issues that mention race-related keywords.
    """
    results = []
    seen_urls = set()

    def add_item(it):
        if it["html_url"] not in seen_urls:
            results.append(it)
            seen_urls.add(it["html_url"])

    # --- Step 1: Direct PR search ---
    for kw in RACE_KEYWORDS:
        q = f'repo:{full_name} is:pr "{kw}"'
        page = 1
        while len(results) < max_items and page <= 10:
            url = f"{REST}/search/issues"
            params = {"q": q, "per_page": 100, "page": page}
            data = rest_get(url, params=params).json()
            for it in data.get("items", []):
                add_item(it)
            if len(data.get("items", [])) < 100:
                break
            page += 1

    # --- Step 2: Issues mentioning race, collect linked PRs ---
    for kw in RACE_KEYWORDS:
        q = f'repo:{full_name} is:issue "{kw}"'
        page = 1
        while len(results) < max_items and page <= 5:  # fewer pages since many issues
            url = f"{REST}/search/issues"
            params = {"q": q, "per_page": 100, "page": page}
            data = rest_get(url, params=params).json()
            for issue in data.get("items", []):
                issue_number = issue["number"]

                # fetch timeline for linked PRs (needs preview header)
                timeline_url = f"{REST}/repos/{full_name}/issues/{issue_number}/timeline"
                timeline = rest_get(
                    timeline_url,
                    headers={"Accept": "application/vnd.github.mockingbird-preview+json"},
                ).json()

                for ev in timeline:
                    if ev.get("event") == "cross-referenced":
                        pr = ev.get("source", {}).get("issue")
                        if pr and "pull_request" in pr:  # only add if it's really a PR
                            add_item(pr)

            if len(data.get("items", [])) < 100:
                break
            page += 1

    return results

def fetch_race_related_commit_diffs(repo_full_name: str, max_commits: int = 100) -> List[Dict[str, Any]]:
    """
    Fetch commit diffs from a repo where commit messages mention race-related keywords.
    """
    commit_diffs = []
    seen_shas = set()

    for kw in RACE_KEYWORDS:
        q = f'repo:{repo_full_name} "{kw}"'
        page = 1
        while len(commit_diffs) < max_commits and page <= 10:
            url = f"{REST}/search/commits"
            params = {"q": q, "per_page": 100, "page": page}
            resp = rest_get(url, params=params, headers={"Accept": "application/vnd.github.cloak-preview+json"})
            data = resp.json()

            for item in data.get("items", []):
                sha = item["sha"]
                if sha in seen_shas:
                    continue

                # fetch diff for this commit
                diff_resp = rest_get(
                    f"https://api.github.com/repos/{repo_full_name}/commits/{sha}",
                    headers={"Accept": "application/vnd.github.v3.diff"}
                )
                commit_diffs.append({
                    "sha": sha,
                    "diff": diff_resp.text,
                    "message": item["commit"]["message"],
                    "author": item["commit"]["author"],
                    "url": item["html_url"],
                })
                seen_shas.add(sha)

                if len(commit_diffs) >= max_commits:
                    break

            if len(data.get("items", [])) < 100:
                break
            page += 1

    return commit_diffs


def fetch_pr_patch_and_files(full_name: str, pr_number: int) -> Tuple[str, List[Dict[str, Any]], Dict[str, str]]:
    """
    Fetch PR patch (unified diff), file list, and metadata.
    """
    pr_url = f"{REST}/repos/{full_name}/pulls/{pr_number}"
    pr = rest_get(pr_url).json()
    patch = rest_get(f"{pr_url}", headers={"Accept": "application/vnd.github.v3.diff"}).text
    files = rest_get(f"{pr_url}/files", params={"per_page": 100}).json()
    meta = {
        "merge_commit_sha": pr.get("merge_commit_sha"),
        "base_sha": pr.get("base", {}).get("sha"),
        "merged_at": pr.get("merged_at"),
        "title": pr.get("title") or "",
        "body": pr.get("body") or "",
        "html_url": pr.get("html_url"),
    }
    return patch, files, meta

def patch_has_openmp_and_fix_cues(diff_text: str) -> Tuple[bool, Dict[str, bool], Dict[str, int]]:
    """
    Detect OpenMP pragmas and fix cues in a diff (C/C++ and Fortran).
    """
    # Match lines with OMP directives in C/C++ (#pragma omp) or Fortran (!$/c$/ $omp)
    omp_pattern = r"(#\s*pragma\s+omp|!\$omp|c\$omp|\$omp)"

    before_omp = len([1 for _ in reg.finditer(r"^-\s*.*" + omp_pattern, diff_text, reg.I | reg.M)])
    after_omp  = len([1 for _ in reg.finditer(r"^\+\s*.*" + omp_pattern, diff_text, reg.I | reg.M)])

    # Scan for "fix cues" (atomic, critical, barrier, etc.)
    cues = {k: bool(rx.search(diff_text)) for k, rx in FIX_CUES.items()}

    # True if any OpenMP directive or cue was found
    has_omp = OPENMP_REGEX.search(diff_text) is not None or (before_omp + after_omp) > 0

    return has_omp, cues, {"before_count": before_omp, "after_count": after_omp}


def infer_linkage_reason(pr_title: str, pr_body: str) -> Optional[str]:
    """
    Heuristic: infer why this PR is related to a race fix.
    """
    txt = f"{pr_title}\n{pr_body}".lower()
    if any(f"{w} #" in txt for w in CLOSING):
        return "closing_keyword"
    if "race" in txt and "openmp" in txt:
        return "title_overlap"
    if "tsan" in txt or "threadsanitizer" in txt:
        return "sanitizer_reference"
    return None

def mine_repo(full_name: str, max_items: int = 80, max_commits: int = 200) -> Iterable[Dict[str, Any]]:
    """
    Mine a repo for race-condition PRs likely fixing OpenMP data races.
    """
    prs = search_repo_race_prs_and_linked(full_name, max_items=max_items)
    for pr in prs:
        try:
            pr_number = pr["number"]
            patch, files, meta = fetch_pr_patch_and_files(full_name, pr_number)
            has_omp, cues, omp_counts = patch_has_openmp_and_fix_cues(patch)
            if not has_omp:
                continue
            reason = infer_linkage_reason(meta["title"], meta["body"])
            item = {
                "repo": full_name,
                "pr": {
                    "number": pr_number,
                    "title": meta["title"],
                    "url": meta["html_url"],
                    "merged_at": meta["merged_at"],
                },
                "linkage": {"reason": reason or "heuristic"},
                "commits": {
                    "base_sha": meta["base_sha"],
                    "merge_sha": meta["merge_commit_sha"],
                },
                "files": [{"filename": f["filename"], "status": f.get("status")} for f in files],
                "diff": patch,
                "openmp_cues": omp_counts,
                "fix_cues": cues,
                "labels": {
                    "is_openmp": True,
                    "is_probable_race_fix": any(cues.values()),
                },
                "confidence": 0.5
                    + 0.3 * sum(cues.values()) / len(cues)
                    + (0.1 if reason else 0.0),
            }
            yield item
        except Exception:
            continue
    
        # --- Commit based mining ---
    commits = fetch_race_related_commit_diffs(full_name, max_commits=max_commits)
    for commit in commits:
        is_fix, cues, _ = patch_has_openmp_and_fix_cues(commit["diff"])
        if is_fix:
            yield {
                "repo": full_name,
                "type": "commit",
                "commit_sha": commit["sha"],
                "commit_url": commit["url"],
                "message": commit["message"],
                "openmp_cues": cues,
                "confidence": 0.6 + 0.2*sum(cues.values())/len(cues)
            }


# -----------------------------------
# Batch driver
# -----------------------------------
def load_repos_list(max_repos=200000, append=True, resume=True):
    repos_path = OUTDIR / "repos.json"
    meta_path = OUTDIR / "repos_meta.json"

    existing, meta = [], {"lang": "C", "page": 0}
    if repos_path.exists():
        existing = json.loads(repos_path.read_text())
    if meta_path.exists() and resume:
        meta = json.loads(meta_path.read_text())

    print(f"[INFO] Starting search from lang={meta['lang']} page={meta['page']}")

    new_repos = []
    for result, state in search_openmp_repos(max_repos=max_repos, start_state=meta):
        if result is not None:  # finished
            new_repos = result
            print(len(new_repos))
        meta = state
        meta_path.write_text(json.dumps(meta, indent=2))  # update state incrementally

    if append:
        full_names = {r["full_name"] for r in existing}
        merged = existing + [r for r in new_repos if r["full_name"] not in full_names]
    else:
        merged = new_repos

    repos_path.write_text(json.dumps(merged, indent=2))
    return merged

def load_progress():
    path = OUTDIR / "progress.json"
    if path.exists():
        return json.loads(path.read_text())
    return {"processed": []}

def save_progress(state):
    path = OUTDIR / "progress.json"
    path.write_text(json.dumps(state, indent=2))
    
# -------------------------------
# Main: orchestrate the crawl
# -------------------------------

def main():
    parser = argparse.ArgumentParser(description="Mine GitHub OpenMP race fixes")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from last progress.json (default)")
    parser.add_argument("--reset", action="store_true",
                        help="Ignore previous progress and start fresh")
    args = parser.parse_args()

    repos = load_repos_list()
    print(f'Number of repos found: {len(repos)}')

    if args.reset:
        print("Resetting progress. Starting fresh...")
        state = {"processed": []}
        save_progress(state)
    else:
        state = load_progress()

    processed = set(state["processed"])
    out_path = OUTDIR / "openmp_race_dataset.jsonl"

    while True:
        # get next batch
        batch = [r for r in repos if r["full_name"] not in processed][:BATCH_SIZE]
        if not batch:
            print("All repos processed.")
            break

        print(f"🔎 Starting batch of {len(batch)} repos...")
        for repo in batch:
            full = repo["full_name"]
            print(f"Processing {full} ...")
            try:
                for row in mine_repo(full, max_items=60):  # your existing function
                    with open(out_path, "a") as f:
                        f.write(json.dumps(row) + "\n")
                processed.add(full)
                state["processed"] = list(processed)
                save_progress(state)
                print(f'Finish processing {full}')
            except RateLimitSleep as rl:
                # custom exception we’ll throw from rest_get when sleeping
                print(f"Rate limited. Sleeping {rl.sleep_for}s until reset at {rl.reset_time}...")
                time.sleep(rl.sleep_for + 2)
                # retry current repo after sleep
                continue
            except Exception as e:
                print(f"Error on {full}: {e}")

        print(f"Batch finished. {len(processed)} repos done so far.")

if __name__ == "__main__":
    main()

