"""Build, evaluate, and publish one resumable model release per Tokyo calendar day."""
import hashlib
import json
import os
import random
import re
import subprocess
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

REV = "f05b5816a8c1ce8c1f5ae3cd87ae5a7b6409fea5"
SOURCE = f"https://huggingface.co/datasets/llm-jp/oasst1-21k-ja/resolve/{REV}/oasst1-21k-ja.jsonl"
MODEL = "model.tane"
STATUS = "status.json"
REPO = os.environ.get("GITHUB_REPOSITORY", "")
ROOT = Path(__file__).resolve().parent
TZ = timezone(timedelta(hours=9))


def cmd(*args):
    return subprocess.run(args, check=True, text=True, encoding="utf-8", stdout=subprocess.PIPE).stdout.strip()


def gh(*args):
    return cmd("gh", *args, "--repo", REPO)


def jsonfile(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def examples(path):
    pairs = set()
    with urllib.request.urlopen(SOURCE, timeout=90) as response, path.open("wb") as out:
        import shutil
        shutil.copyfileobj(response, out)
    with path.open(encoding="utf-8") as source:
        for line in source:
            turns = json.loads(line)["conversations"]
            for question, answer in zip(turns, turns[1:]):
                if question["from"] != "human" or answer["from"] != "gpt":
                    continue
                q, a = (" ".join(turn["value"].split()) for turn in (question, answer))
                if not 2 <= len(q) <= 240 or not re.search(r"[ぁ-んァ-ヶ一-龯]", q):
                    continue
                sentence = re.match(r"^.{3,96}?[。！？](?:[」』])?", a)
                if len(a) > 96:
                    if not sentence:
                        continue
                    a = sentence.group()
                if len(a) >= 2 and re.search(r"[ぁ-んァ-ヶ一-龯]", a):
                    pairs.add((q, a))
    return sorted(pairs, key=lambda x: hashlib.sha256(("\t".join(x)).encode()).digest())


def curriculum(items, completed, work):
    if not items:
        raise ValueError("No eligible corpus rows")
    anchors = (ROOT / "lessons.tsv").read_text(encoding="utf-8").strip().splitlines()
    checks = {line.split("\t")[0] for line in (ROOT / "heldout.tsv").read_text(encoding="utf-8").splitlines()}
    # Split by prompt so the same question cannot enter both sets with different answers.
    hold = {q for q, _ in items if int.from_bytes(hashlib.sha256(q.encode()).digest()[:2], "big") % 20 == 0}
    pool = [item for item in items if item[0] not in hold and item[0] not in checks]
    validation = [item for item in items if item[0] in hold]
    if not pool or not validation:
        raise ValueError("Empty training or evaluation split")
    width = min(512, len(pool))
    batch = [pool[(completed * width + i) % len(pool)] for i in range(width)]
    replay = random.Random(941 + completed).sample(pool, min(128,len(pool)))
    training = list(dict.fromkeys(anchors + ["\t".join(item) for item in batch + replay]))
    (work / "train.tsv").write_text("\n".join(training) + "\n", encoding="utf-8")
    # Fixed test set. The exact-match metric is deliberately labelled as such.
    tests = (ROOT / "heldout.tsv").read_text(encoding="utf-8").strip().splitlines()[:5]
    tests += ["\t".join(item) for item in validation[:7]]
    (work / "test.tsv").write_text("\n".join(tests) + "\n", encoding="utf-8")
    return len(pool), len(training)


def record(report):
    output = ROOT / STATUS
    jsonfile(output, report)
    cmd("git", "config", "user.name", "github-actions[bot]")
    cmd("git", "config", "user.email", "41898282+github-actions[bot]@users.noreply.github.com")
    cmd("git", "add", "--", STATUS)
    changed = subprocess.run(["git","diff","--cached","--quiet"]).returncode
    if changed == 1:
        cmd("git", "commit", "-m", "Record evaluated model " + report["date"])
        cmd("git", "push", "origin", "HEAD:" + os.environ["DEFAULT_BRANCH"])
    elif changed != 0:
        raise RuntimeError("Could not check release record")


def run(work):
    today = datetime.now(TZ).date()
    # Only an empty successful response can seed the initial model. API errors abort.
    releases = json.loads(gh("release","list","--limit","15","--json","tagName,isDraft,isPrerelease"))
    published = sorted((r["tagName"] for r in releases if not r["isDraft"] and not r["isPrerelease"] and
                        re.fullmatch(r"study-\d{4}-\d{2}-\d{2}", r["tagName"])), reverse=True)
    state = None
    if published:
        gh("release","download",published[0],"--pattern",STATUS,"--dir",str(work))
        state = json.loads((work / STATUS).read_text(encoding="utf-8"))
    elif (ROOT / STATUS).exists():
        raise RuntimeError("Saved progress exists but the matching release is missing.")
    start = date.fromisoformat(state["start"]) if state else today
    day = (today - start).days + 1
    finished = bool(state and (day > 365 or state["day"] == 365))
    if finished or (state and state["date"] == today.isoformat()):
        record(state)
        if finished:
            gh("workflow","disable","daily.yml")
        return
    if state:
        gh("release","download",published[0],"--pattern",MODEL,"--dir",str(work))
        if hashlib.sha256((work / MODEL).read_bytes()).hexdigest() != state["sha256"]:
            raise RuntimeError("Checkpoint checksum mismatch")
    runs = state["runs"] if state else 0
    pool, size = curriculum(examples(work / "corpus.jsonl"), runs, work)
    trainer = ("dotnet", str(ROOT / "bin/Release/net10.0/Trainer.dll"))
    rounds = 4
    trainlog = cmd(*trainer,"resume" if state else "new",str(work/"train.tsv"),str(work/MODEL),str(rounds))
    print(trainlog)
    testlog = cmd(*trainer,"eval",str(work/MODEL),str(work/"test.tsv"))
    score = re.fullmatch(r"exact=(\d+)/(\d+)", testlog.splitlines()[-1])
    if not score:
        raise ValueError("Invalid evaluation output")
    tag = "study-" + today.isoformat()
    report = dict(start=start.isoformat(), date=today.isoformat(), day=day, runs=runs+1, tag=tag,
                  epochs=(state["epochs"] if state else 0)+rounds, examples=size, corpus=pool,
                  exact=int(score[1]), tested=int(score[2]), bytes=(work/MODEL).stat().st_size,
                  sha256=hashlib.sha256((work/MODEL).read_bytes()).hexdigest(), dataset_revision=REV)
    jsonfile(work / STATUS, report)
    if not any(r["tagName"] == tag and r["isDraft"] for r in releases):
        gh("release","create",tag,"--draft","--target",os.environ["GITHUB_SHA"],"--title","たねことば "+str(today),
           "--notes","乱数から学習した日本語モデル。評価結果とSHA-256は status.json に記録しています。")
    gh("release","upload",tag,str(work/MODEL),str(work/STATUS),"--clobber")
    gh("release","edit",tag,"--draft=false","--latest")
    record(report)
    if day == 365:
        gh("workflow","disable","daily.yml")


if __name__ == "__main__":
    with TemporaryDirectory() as temp:
        run(Path(temp))
