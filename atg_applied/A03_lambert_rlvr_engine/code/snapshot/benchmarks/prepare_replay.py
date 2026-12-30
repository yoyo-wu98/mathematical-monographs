"""Rebuild compact, text-free test fixtures from hash-pinned public model outputs."""
import ast
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from urllib.request import urlopen

SOURCES = {
    "math": ("https://media.githubusercontent.com/media/openai/prm800k/main/prm800k/data/phase2_test.jsonl",
             "6b172efa884ac8341a946dd82e06947c135b7254109fb3f7aa907c715d98aaad"),
    "code": ("https://huggingface.co/datasets/livecodebench/submissions/resolve/main/Gemini-Pro-1.5%20%28May%29/Scenario.codegeneration_10_0.2_eval_all.json",
             "f88888b92c82711664ad28d949e7b2ef720a58fb3b22f239de0cdfa435603957"),
}


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()[:16]


def read(name):
    url, sha = SOURCES[name]
    with urlopen(url, timeout=150) as f:
        raw = f.read()
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError(f"{name}: unexpected source hash")
    return raw


def collect(read=read, on_trace=None):
    rows = defaultdict(list)
    removed = Counter()
    seen = set()
    for line in read("math").splitlines():
        r = json.loads(line)
        q = r["question"]
        grade = r["label"]["finish_reason"]
        if r["is_quality_control_question"] or r["is_initial_screening_question"]:
            removed["control"] += 1
            continue
        score = q["pre_generated_verifier_score"]
        if grade not in ("solution", "found_error") or score is None:
            removed["missing_or_incomplete"] += 1
            continue
        key = "math-" + digest(q["problem"])
        ident = (key, tuple(q["pre_generated_steps"]))
        if ident in seen:
            removed["duplicate"] += 1
            continue
        seen.add(ident)
        rows[key].append([int(grade == "solution"), float(score)])
        if on_trace:
            on_trace(key, q["pre_generated_steps"], r["label"]["steps"])
    for r in json.loads(read("code")):
        key = "code-" + r["difficulty"] + "-" + digest(r["platform"] + str(r["question_id"]))
        for source, ok in zip(r["code_list"], r["graded_list"], strict=True):
            try:
                # Static check only. Never import or execute generated code.
                ast.parse(source)
                parses = bool(source.strip())
            except (SyntaxError, ValueError, RecursionError):
                parses = False
            rows[key].append([int(ok), int(parses)])
            if on_trace:
                on_trace(key, [x for x in source.splitlines() if x.strip()] or [""], None)
    return rows, removed


def prepare():
    rows, removed = collect()
    path = Path(__file__).with_name("replay.jsonl")
    with path.open("w", encoding="utf8") as f:
        for key, samples in sorted(rows.items()):
            print(json.dumps([key, samples], separators=(",", ":")), file=f)
    b = path.read_bytes()
    print(path, len(b), hashlib.sha256(b).hexdigest(), b.splitlines()[0])
    print(len(rows), sum(map(len, rows.values())), removed)


if __name__ == "__main__":
    prepare()
