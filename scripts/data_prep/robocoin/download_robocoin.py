"""Download every dataset repo of the RoboCOIN Hugging Face organization (https://huggingface.co/RoboCOIN).

    HF_TOKEN=<token> python -I scripts/data_prep/robocoin/download_robocoin.py --root <root> [--repos 8] [--workers 8]

The gated repos need their terms accepted on the Hugging Face website with the account of the token. The full
organization is 810 repos, 6.5 TB.

Layout: <root>/RoboCOIN/<name>/ -- the same as `robocoin-download --target-dir <root>` (<target>/<namespace>/<name>),
so <root> works as HF_LEROBOT_HOME.

Why not snapshot_download: HF rate-limits /resolve/ requests ("resolvers": 5000 / 5 min free, 12000 PRO), and
RoboCOIN is 837k files. snapshot_download spends 2 resolvers per file on xet-backed repos (a HEAD, then -- with
xet disabled -- a GET on the same /resolve/ URL, because xet_file_data keeps url_to_download on /resolve/), and
with xet enabled it was slow on our machines (17-37 MB/s measured). Here each repo's file list comes from the
tree API (API bucket, ~1 call per 1000 files) and each file costs exactly ONE /resolve/ GET: a 302 to the xet
bridge CDN (us.aws.cdn.hf.co, not rate-limited; fetched without the auth header) for LFS files, or a direct
200 / a relative 307 to /api/resolve-cache/ (followed with auth; some repos) for small git files. Every response's `ratelimit: "resolvers";r=..;t=..` header is parsed; when the window
is nearly spent, all threads of the process pause until it resets. Content is verified while streaming
(LFS: sha256; git files: git blob sha1) and written via <file>.part + rename.

State lives in <root>/_status/:
  listing.json        the org listing of the latest pass (id, gated, mainSize, sha, lastModified)
  done/<name>.json    written when a repo finished; a repo is skipped while its sha matches the listing
  gated_pending.txt   gated repos the token cannot read yet (403); re-checked every pass
  failed.txt          repos that failed all retries in the latest pass
Within a repo, a file already on disk with the listed size is skipped without a request.

Concurrency: up to --repos repos at once, one process each, each with --workers file threads. If --control
names a file holding an integer, that value replaces --repos whenever a slot frees (live tuning).

A PROGRESS line every --log-every s reports the machine's network receive rate (/proc/net/dev: last interval,
last 10 min, whole run), bytes written, resolver requests / 429s / last seen remaining budget, repos done /
active / gated / failed, ETA at the 10-min rate, and volume usage.

Exit: after a pass that leaves nothing downloadable. Gated repos still denied are polled every
--gated-poll-min for up to --wait-gated-hours, so access granted later is picked up without a relaunch.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import multiprocessing as mp
import os
import random
import shutil
import sys
import threading
import time
import urllib.parse
import urllib.request

ORG = "RoboCOIN"
HF = "https://huggingface.co"
# shared counters (parent <-> workers): resolver requests, 429s, bytes written, last remaining, last reset (s)
C_REQ, C_429, C_BYTES, C_REM, C_RESET = range(5)
COUNTERS = None


def log(msg: str) -> None:
    print(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {msg}", flush=True)


def bump(i: int, v: int = 1, set_: bool = False) -> None:
    if COUNTERS is None:
        return
    with COUNTERS.get_lock():
        COUNTERS[i] = v if set_ else COUNTERS[i] + v


# --------------------------------------------------------------------------- listing


def fetch_listing(token: str | None) -> list[dict]:
    url = (f"{HF}/api/datasets?author={ORG}&limit=1000&expand=gated&expand=mainSize&expand=sha"
           f"&expand=lastModified&expand=disabled&expand=private")
    hdr = {"Authorization": f"Bearer {token}"} if token else {}
    for attempt in range(8):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=hdr), timeout=120) as r:
                rows = json.load(r)
            if len(rows) >= 1000:
                raise RuntimeError("listing hit limit=1000; add pagination")
            return [{"id": x["id"], "gated": x.get("gated") or False, "size": int(x.get("mainSize") or 0),
                     "sha": x.get("sha"), "lastModified": x.get("lastModified"),
                     "disabled": bool(x.get("disabled")), "private": bool(x.get("private"))} for x in rows]
        except Exception as e:  # noqa: BLE001
            log(f"listing attempt {attempt} failed: {type(e).__name__}: {str(e)[:200]}")
            time.sleep(min(300, 15 * 2 ** attempt))
    raise RuntimeError("could not fetch the RoboCOIN listing")


# --------------------------------------------------------------------------- worker (child process)


def init_worker(counters):
    global COUNTERS
    COUNTERS = counters


class ResolverGate:
    """Per-process gate on /resolve/ requests, driven by HF's `ratelimit` response header."""

    def __init__(self, reserve: int):
        self.reserve = reserve
        self.lock = threading.Lock()
        self.pause_until = 0.0

    def wait(self):
        while True:
            with self.lock:
                dt = self.pause_until - time.time()
            if dt <= 0:
                return
            time.sleep(min(dt, 10) + random.random())

    def observe(self, resp):
        """Called on every huggingface.co response. `ratelimit: "<bucket>";r=<left>;t=<reset s>`; only the
        "resolvers" bucket drives the reserve pause (/api/resolve-cache/ hops report another bucket)."""
        bump(C_REQ)
        parts = [p.strip() for p in resp.headers.get("ratelimit", "").split(";")]
        bucket = parts[0].strip('"') if parts else ""
        rem = reset = None
        for part in parts[1:]:
            k, _, v = part.partition("=")
            if k == "r" and v.isdigit():
                rem = int(v)
            elif k == "t" and v.isdigit():
                reset = int(v)
        low = bucket == "resolvers" and rem is not None and rem < self.reserve
        if bucket == "resolvers":
            if rem is not None:
                bump(C_REM, rem, set_=True)
            if reset is not None:
                bump(C_RESET, reset, set_=True)
        if resp.status_code == 429:
            bump(C_429)
        if resp.status_code == 429 or low:
            wait = (reset if reset is not None else 60) + 2 + random.random() * 3
            with self.lock:
                self.pause_until = max(self.pause_until, time.time() + wait)


class Gated(Exception):
    pass


def git_blob_sha1(size: int):
    h = hashlib.sha1()
    h.update(b"blob %d\0" % size)
    return h


def open_stream(client, gate, url, auth):
    """GET `url`, following redirects by hand. huggingface.co hops keep the auth header and are observed by the
    rate-limit gate: the /resolve/ hit itself, plus relative hops such as /api/resolve-cache/ (small git files)
    or a renamed repo. The first off-host hop (the signed xet-bridge CDN URL) is fetched without auth.
    Returns the final streaming response; the caller closes it."""
    hf_host = urllib.parse.urlparse(HF).netloc
    headers = auth
    for _ in range(6):
        r = client.send(client.build_request("GET", url, headers=headers), stream=True, follow_redirects=False)
        on_hf = urllib.parse.urlparse(url).netloc == hf_host
        if on_hf:
            gate.observe(r)
        if r.status_code not in (301, 302, 303, 307, 308):
            return r
        nxt = urllib.parse.urljoin(url, r.headers["location"])
        r.close()
        if urllib.parse.urlparse(nxt).netloc != hf_host:
            headers = {}
        url = nxt
    raise RuntimeError("too many redirects")


def get_file(client, gate, repo_id, sha, f, dest, auth) -> int:
    """Download one file with exactly one /resolve/ request per attempt. Returns bytes written."""
    lfs_sha = getattr(f.lfs, "sha256", None) if f.lfs is not None else None
    if lfs_sha is None and isinstance(f.lfs, dict):
        lfs_sha = f.lfs.get("sha256")
    url = f"{HF}/datasets/{repo_id}/resolve/{sha}/{urllib.parse.quote(f.path)}"
    tmp = dest + ".part"
    err = ""
    for attempt in range(8):
        gate.wait()
        try:
            r = open_stream(client, gate, url, auth)
            try:
                if r.status_code == 429:
                    continue
                if r.status_code in (401, 403):
                    raise Gated(f"{r.status_code} on {f.path}")
                if r.status_code != 200:
                    raise RuntimeError(f"HTTP {r.status_code} from {urllib.parse.urlparse(str(r.url)).netloc}")
                h = hashlib.sha256() if lfs_sha else git_blob_sha1(f.size)
                n = 0
                with open(tmp, "wb") as out:
                    for chunk in r.iter_bytes(1 << 20):
                        h.update(chunk)
                        out.write(chunk)
                        n += len(chunk)
                        bump(C_BYTES, len(chunk))
            finally:
                r.close()
            if n != f.size:
                raise RuntimeError(f"size {n} != {f.size}")
            want = lfs_sha or f.blob_id
            if h.hexdigest() != want:
                raise RuntimeError(f"hash mismatch {h.hexdigest()[:12]} != {want[:12]}")
            os.replace(tmp, dest)
            return n
        except Gated:
            raise
        except Exception as e:  # noqa: BLE001
            err = f"{type(e).__name__}: {str(e)[:200]}"
            try:
                os.remove(tmp)
            except OSError:
                pass
            time.sleep(min(60, 2 * 2 ** attempt) + random.random())
    raise RuntimeError(f"{f.path}: {err}")


def fetch_repo(repo_id: str, sha: str | None, gated, local_dir: str, workers: int, reserve: int) -> dict:
    """Runs in a child process. Returns {status: ok|gated|missing|failed, seconds, files, error}."""
    import httpx
    from huggingface_hub import HfApi
    from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError
    from huggingface_hub.hf_api import RepoFile

    token = os.environ.get("HF_TOKEN") or None
    api = HfApi(token=token)
    t0 = time.time()
    try:
        if gated:
            api.auth_check(repo_id, repo_type="dataset")
        files = [x for x in api.list_repo_tree(repo_id, repo_type="dataset", revision=sha, recursive=True)
                 if isinstance(x, RepoFile)]
    except GatedRepoError:
        return {"status": "gated", "seconds": time.time() - t0}
    except RepositoryNotFoundError as e:
        return {"status": "missing", "seconds": time.time() - t0, "error": str(e)[:200]}
    except Exception as e:  # noqa: BLE001
        return {"status": "failed", "seconds": time.time() - t0, "error": f"tree: {type(e).__name__}: {str(e)[:200]}"}
    sha = sha or "main"

    todo = []
    for f in files:
        dest = os.path.join(local_dir, f.path)
        if os.path.exists(dest) and os.path.getsize(dest) == f.size:
            continue
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        todo.append((f, dest))
    auth = {"Authorization": f"Bearer {token}"} if token else {}
    gate = ResolverGate(reserve)
    errors = []
    with httpx.Client(timeout=httpx.Timeout(60.0, connect=30.0),
                      limits=httpx.Limits(max_connections=2 * workers + 4)) as client, \
            cf.ThreadPoolExecutor(workers) as pool:
        futs = {pool.submit(get_file, client, gate, repo_id, sha, f, dest, auth): f for f, dest in todo}
        for fut in cf.as_completed(futs):
            try:
                fut.result()
            except Gated:
                for other in futs:
                    other.cancel()
                return {"status": "gated", "seconds": time.time() - t0}
            except Exception as e:  # noqa: BLE001
                errors.append(str(e)[:200])
    if errors:
        return {"status": "failed", "seconds": time.time() - t0, "files": len(files),
                "error": f"{len(errors)} files failed, e.g. {errors[0]}"}
    # snapshot_download (first launch) left per-file metadata here; not needed
    shutil.rmtree(os.path.join(local_dir, ".cache", "huggingface"), ignore_errors=True)
    return {"status": "ok", "seconds": time.time() - t0, "files": len(files), "fetched": len(todo)}


# --------------------------------------------------------------------------- progress


def net_rx_bytes() -> int:
    tot = 0
    with open("/proc/net/dev") as f:
        for line in f.readlines()[2:]:
            name, data = line.split(":", 1)
            if name.strip() != "lo":
                tot += int(data.split()[0])
    return tot


def vol_usage(path: str) -> tuple[int, int]:
    s = os.statvfs(path)
    return (s.f_blocks - s.f_bfree) * s.f_frsize, s.f_bavail * s.f_frsize


class Progress:
    def __init__(self, root: str, interval: int, counters):
        self.root, self.interval, self.counters = root, interval, counters
        self.lock = threading.Lock()
        self.t0 = time.time()
        self.rx0 = net_rx_bytes()
        self.hist = [(self.t0, self.rx0)]
        self.state = {}  # id -> ok|gated|failed|missing|active|todo
        self.size = {}
        self.stop = threading.Event()

    def set(self, rid, status):
        with self.lock:
            self.state[rid] = status

    def line(self) -> str:
        now, rx = time.time(), net_rx_bytes()
        self.hist.append((now, rx))
        self.hist = [h for h in self.hist if now - h[0] <= 660] or self.hist[-2:]
        t1, r1 = self.hist[-2] if len(self.hist) >= 2 else (self.t0, self.rx0)
        t10, r10 = self.hist[0]
        rate1 = (rx - r1) / max(1e-6, now - t1)
        rate10 = (rx - r10) / max(1e-6, now - t10)
        rate_all = (rx - self.rx0) / max(1e-6, now - self.t0)
        with self.lock:
            st = dict(self.state)
        with self.counters.get_lock():
            n_req, n429, b_written, rem, reset = list(self.counters)
        cnt = {k: sum(1 for v in st.values() if v == k) for k in ("ok", "active", "gated", "failed", "missing", "todo")}
        b_done = sum(self.size[r] for r, v in st.items() if v == "ok")
        b_all = sum(self.size.get(r, 0) for r in st)
        b_reach = sum(self.size[r] for r, v in st.items() if v in ("active", "todo", "failed"))
        b_gated = sum(self.size[r] for r, v in st.items() if v == "gated")
        eta_reach = b_reach / rate10 / 3600 if rate10 > 1e5 else float("inf")
        eta_all = (b_reach + b_gated) / rate10 / 3600 if rate10 > 1e5 else float("inf")
        used, free = vol_usage(self.root)
        return (f"PROGRESS elapsed={(now - self.t0) / 3600:.2f}h rx_last={rate1 / 1e6:.1f}MB/s "
                f"rx_10m={rate10 / 1e6:.1f}MB/s rx_run={rate_all / 1e6:.1f}MB/s written={b_written / 1e9:.1f}GB | "
                f"resolvers req={n_req} 429={n429} left={rem} reset={reset}s | "
                f"repos ok={cnt['ok']}/{len(st)} active={cnt['active']} todo={cnt['todo']} gated={cnt['gated']} "
                f"failed={cnt['failed']} missing={cnt['missing']} | done={b_done / 1e9:.0f}GB of {b_all / 1e9:.0f}GB "
                f"(left reachable {b_reach / 1e9:.0f}GB, gated {b_gated / 1e9:.0f}GB) | "
                f"eta_reachable={eta_reach:.1f}h eta_all={eta_all:.1f}h | "
                f"vol used={used / 1e12:.2f}TB free={free / 1e12:.2f}TB")

    def run(self):
        while not self.stop.wait(self.interval):
            try:
                log(self.line())
            except Exception as e:  # noqa: BLE001
                log(f"progress error {type(e).__name__}: {e}")


# --------------------------------------------------------------------------- main


def read_target(control: str | None, default: int, cap: int) -> int:
    if control and os.path.exists(control):
        try:
            return max(0, min(cap, int(open(control).read().strip())))
        except (ValueError, OSError):
            pass
    return default


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--repos", type=int, default=8, help="concurrent repos (processes)")
    ap.add_argument("--max-repos", type=int, default=32, help="upper bound for --control")
    ap.add_argument("--workers", type=int, default=8, help="file threads per repo")
    ap.add_argument("--reserve", type=int, default=30,
                    help="pause a process when HF reports fewer resolver requests left than this")
    ap.add_argument("--control", default=None, help="file holding the live --repos value")
    ap.add_argument("--log-every", type=int, default=60)
    ap.add_argument("--gated-poll-min", type=float, default=15)
    ap.add_argument("--wait-gated-hours", type=float, default=12)
    ap.add_argument("--min-free-gb", type=float, default=50)
    ap.add_argument("--only", nargs="*", default=None, help="restrict to these repo names (testing)")
    args = ap.parse_args()

    import huggingface_hub
    token = os.environ.get("HF_TOKEN") or None
    log(f"huggingface_hub {huggingface_hub.__version__}, token={'set' if token else 'NONE'}, "
        f"repos={args.repos} workers={args.workers} reserve={args.reserve}")
    if token:
        try:
            who = huggingface_hub.HfApi(token=token).whoami()
            log(f"whoami: {who.get('name')} (pro={who.get('isPro')})")
        except Exception as e:  # noqa: BLE001
            log(f"whoami failed: {type(e).__name__}")

    data_root = os.path.join(args.root, ORG)
    status = os.path.join(args.root, "_status")
    done_dir = os.path.join(status, "done")
    os.makedirs(done_dir, exist_ok=True)
    os.makedirs(data_root, exist_ok=True)

    ctx = mp.get_context("spawn")
    counters = ctx.Array("q", 5)
    prog = Progress(args.root, args.log_every, counters)
    threading.Thread(target=prog.run, daemon=True).start()
    pool = cf.ProcessPoolExecutor(max_workers=args.max_repos, mp_context=ctx,
                                  initializer=init_worker, initargs=(counters,))
    gated_since = None
    n_pass = 0

    while True:
        n_pass += 1
        listing = fetch_listing(token)
        if args.only:
            listing = [r for r in listing if r["id"].split("/")[1] in set(args.only)]
        with open(os.path.join(status, "listing.json"), "w") as f:
            json.dump({"fetched": time.strftime("%Y-%m-%dT%H:%M:%S"), "repos": listing}, f, indent=1)
        todo = []
        for r in listing:
            name = r["id"].split("/")[1]
            prog.size[r["id"]] = r["size"]
            marker = os.path.join(done_dir, name + ".json")
            ok = False
            if os.path.exists(marker):
                try:
                    ok = json.load(open(marker)).get("sha") == r["sha"]
                except (ValueError, OSError):
                    ok = False
            if ok:
                prog.set(r["id"], "ok")
            elif r["disabled"]:
                prog.set(r["id"], "missing")
            else:
                prog.set(r["id"], "todo")
                todo.append(r)
        # largest first, so the tail is not one 140 GB repo running alone
        todo.sort(key=lambda r: -r["size"])
        log(f"pass {n_pass}: {len(listing)} repos, {len(todo)} to do "
            f"({sum(r['size'] for r in todo) / 1e9:.0f} GB, {sum(1 for r in todo if r['gated'])} gated)")

        active: dict[cf.Future, dict] = {}
        gated, failed = [], []
        queue = list(todo)
        while queue or active:
            target = read_target(args.control, args.repos, args.max_repos)
            while queue and len(active) < target:
                r = queue[0]
                _, free = vol_usage(args.root)
                need = r["size"] + sum(a["size"] for a in active.values()) + args.min_free_gb * 1e9
                if free < need and active:
                    break  # wait for space to be confirmed by finishing repos
                if free < r["size"] + args.min_free_gb * 1e9:
                    log(f"NOSPACE skip {r['id']} ({r['size'] / 1e9:.1f} GB, free {free / 1e9:.0f} GB)")
                    queue.pop(0)
                    failed.append(r)
                    prog.set(r["id"], "failed")
                    continue
                queue.pop(0)
                fut = pool.submit(fetch_repo, r["id"], r["sha"], r["gated"],
                                  os.path.join(data_root, r["id"].split("/")[1]), args.workers, args.reserve)
                active[fut] = r
                prog.set(r["id"], "active")
            if not active:
                time.sleep(30)
                continue
            fin, _ = cf.wait(list(active), timeout=30, return_when=cf.FIRST_COMPLETED)
            for fut in fin:
                r = active.pop(fut)
                try:
                    res = fut.result()
                except Exception as e:  # noqa: BLE001 -- worker crash
                    res = {"status": "failed", "seconds": 0, "error": f"{type(e).__name__}: {e}"}
                st = res["status"]
                prog.set(r["id"], st)
                if st == "ok":
                    name = r["id"].split("/")[1]
                    with open(os.path.join(done_dir, name + ".json"), "w") as f:
                        json.dump({"id": r["id"], "sha": r["sha"], "bytes": r["size"], "files": res.get("files"),
                                   "seconds": round(res["seconds"], 1),
                                   "finished": time.strftime("%Y-%m-%dT%H:%M:%S")}, f)
                    log(f"DONE {r['id']} {r['size'] / 1e9:.2f} GB, {res.get('fetched')}/{res.get('files')} files "
                        f"fetched in {res['seconds']:.0f}s ({r['size'] / 1e6 / max(1, res['seconds']):.1f} MB/s)")
                elif st == "gated":
                    gated.append(r)
                else:
                    failed.append(r)
                    log(f"{st.upper()} {r['id']}: {res.get('error', '')}")

        with open(os.path.join(status, "gated_pending.txt"), "w") as f:
            f.writelines(r["id"] + "\n" for r in gated)
        with open(os.path.join(status, "failed.txt"), "w") as f:
            f.writelines(r["id"] + "\n" for r in failed)
        log(f"pass {n_pass} end: gated pending {len(gated)} ({sum(r['size'] for r in gated) / 1e9:.0f} GB), "
            f"failed {len(failed)}")
        log(prog.line())

        if failed and n_pass < 20:
            log("re-running failed repos after 60 s")
            time.sleep(60)
            continue
        if not gated:
            break
        gated_since = gated_since or time.time()
        if time.time() - gated_since > args.wait_gated_hours * 3600:
            log(f"gave up waiting for gated access after {args.wait_gated_hours} h")
            break
        log(f"{len(gated)} gated repos still denied; next check in {args.gated_poll_min} min")
        time.sleep(args.gated_poll_min * 60)

    prog.stop.set()
    pool.shutdown(wait=False, cancel_futures=True)
    st = list(prog.state.values())
    log(f"FINISHED ok={st.count('ok')} gated={st.count('gated')} failed={st.count('failed')} "
        f"missing={st.count('missing')} of {len(st)}")
    sys.exit(0 if st.count("ok") == len(st) else 3)


if __name__ == "__main__":
    main()
