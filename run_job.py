"""Run OpenShorts' pipeline inside a GitHub Actions job and collect clips + clips.json.

Starts the app on localhost, submits the URL through its own REST API, polls the job,
then copies the finished clip files and a summary JSON into ./artifacts.
"""
import json, os, shutil, subprocess, sys, time, urllib.request, urllib.error

URL = os.environ["VIDEO_URL"]
N = int(os.environ.get("NUM_CLIPS") or 3)
NOTE = os.environ.get("NOTE", "")
BASE = "http://127.0.0.1:8000"
OUT = "artifacts"
os.makedirs(OUT, exist_ok=True)

def req(method, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    r = urllib.request.Request(BASE + path, data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(r, timeout=60) as f:
            return f.status, json.loads(f.read() or b"{}")
    except urllib.error.HTTPError as e:
        return e.code, {"error": e.read().decode()[:500]}

log = open("server.log", "w")
srv = subprocess.Popen([sys.executable, "-m", "uvicorn", "app:app", "--host", "127.0.0.1", "--port", "8000"],
                       stdout=log, stderr=subprocess.STDOUT)
try:
    for _ in range(120):
        try:
            if urllib.request.urlopen(BASE + "/health/ready", timeout=3).status == 200:
                break
        except Exception:
            time.sleep(2)
    else:
        sys.exit("server did not start")
    t0 = time.time()
    body = {"acknowledged": True, "target_clips": N, "output_format": "vertical", "force_low_quality": True}
    src = os.environ.get("SOURCE_FILE")
    if src:
        st, up = req("POST", "/api/uploads", {"filename": os.path.basename(src)})
        if st >= 400:
            sys.exit(f"upload slot failed {st}: {up}")
        with open(src, "rb") as fh:
            ur = urllib.request.Request(BASE + "/api/uploads/" + up["upload_id"], data=fh, method="PUT",
                                        headers={"Content-Length": str(os.path.getsize(src))})
            urllib.request.urlopen(ur, timeout=600).read()
        body["upload_id"] = up["upload_id"]
    else:
        body["url"] = URL
    st, p = req("POST", "/api/process", body)
    if st >= 400:
        sys.exit(f"submit failed {st}: {p}")
    job = p["job_id"]
    print("job", job, flush=True)
    seen = 0
    while True:
        st, s = req("GET", f"/api/status/{job}")
        logs = s.get("logs") or []
        for line in logs[seen:]:
            print("  ", line[:200], flush=True)
        seen = len(logs)
        if s.get("status") in ("completed", "failed"):
            break
        if time.time() - t0 > 50 * 60:
            sys.exit("timed out after 50 min")
        time.sleep(10)
    if s["status"] != "completed":
        sys.exit("job failed (see log above)")
    clips = (s.get("result") or {}).get("clips") or []
    jobdir = os.path.join("output", job)
    copied = []
    for i, c in enumerate(clips):
        rel = (c.get("video_url") or "").split("?")[0]
        fn = os.path.basename(rel)
        src = os.path.join(jobdir, fn)
        if fn and os.path.exists(src):
            shutil.copy(src, os.path.join(OUT, f"clip{i+1}_{fn}"))
            copied.append(f"clip{i+1}_{fn}")
        else:
            copied.append(None)
    summary = {"source_url": URL, "note": NOTE, "requested_clips": N, "seconds": round(time.time() - t0),
               "clips": [{"file": copied[i], "title": c.get("video_title_for_youtube_short") or c.get("title"),
                          "start": c.get("start"), "end": c.get("end"), "score": c.get("virality_score") or c.get("score"),
                          "raw": {k: v for k, v in c.items() if k not in ("video_url",)}}
                         for i, c in enumerate(clips)]}
    json.dump(summary, open(os.path.join(OUT, "clips.json"), "w"), indent=2, default=str)
    print(f"done: {len(clips)} clips, {sum(1 for x in copied if x)} files, {summary['seconds']}s")
    if not any(copied):
        sys.exit("no clip files found")
finally:
    srv.terminate()
