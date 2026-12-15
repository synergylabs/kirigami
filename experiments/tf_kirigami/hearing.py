"""Build an offline blind hearing form and review completed responses."""
import argparse
import base64
import hashlib
import json
from pathlib import Path, PurePosixPath
import secrets
import sys
import wave
from io import BytesIO

ACTIVITIES = {"vacuum_cleaner", "door_wood_knock", "keyboard_typing", "coughing", "sneezing", "washing_machine", "none"}
SCHEMA = "kirigami-hearing-1"


def canonical(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def digest(obj):
    return hashlib.sha256(canonical(obj)).hexdigest()


def load(path):
    def unique(pairs):
        obj = {}
        for k, v in pairs:
            if k in obj:
                raise ValueError(f"Duplicate JSON key: {k}")
            obj[k] = v
        return obj
    return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=unique)


def build(manifest_path, out):
    manifest_path = Path(manifest_path)
    raw = manifest_path.read_bytes()
    m = load(manifest_path)
    if not isinstance(m, dict) or not isinstance(m.get("version"), str) or not m["version"] or not isinstance(m.get("trials"), list) or not m["trials"]:
        raise ValueError("Manifest requires a version and nonempty trials list")
    records, public, ids = [], [], set()
    for trial in m["trials"]:
        if not isinstance(trial, dict):
            raise ValueError("Invalid trial")
        ident, path, activity, reference = (trial.get(k) for k in ("id", "path", "activity", "reference"))
        if not isinstance(ident, str) or not ident or ident in ids or not isinstance(path, str) or not path or activity not in ACTIVITIES or not isinstance(reference, str):
            raise ValueError("Invalid or duplicate trial metadata")
        ids.add(ident)
        relative = PurePosixPath(path)
        if "\\" in path or relative.is_absolute() or ".." in relative.parts or relative.suffix.lower() != ".wav" or ":" in path:
            raise ValueError("Audio path must be a relative WAV path")
        root = manifest_path.resolve().parent
        resolved = (root / relative).resolve()
        if not resolved.is_relative_to(root):
            raise ValueError("Audio path escapes manifest directory")
        audio = resolved.read_bytes()
        try:
            with wave.open(BytesIO(audio), "rb") as wav:
                if wav.getnframes() <= 0 or wav.getframerate() <= 0 or wav.getnchannels() <= 0:
                    raise ValueError("Empty audio")
                # Repackage the PCM frames so source WAV tags are not exposed to listeners.
                params = wav.getparams()
                frames = wav.readframes(wav.getnframes())
                if len(frames) != wav.getnframes() * wav.getnchannels() * wav.getsampwidth():
                    raise ValueError("Truncated audio")
            packed = BytesIO()
            with wave.open(packed, "wb") as clean:
                clean.setparams(params)
                clean.writeframes(frames)
            audio = packed.getvalue()
        except (wave.Error, EOFError) as exc:
            raise ValueError(f"Invalid WAV: {path}") from exc
        token = secrets.token_hex(16)
        records.append({"token": token, "id": ident, "activity": activity, "reference": reference, "audio_sha256": hashlib.sha256(audio).hexdigest()})
        public.append({"token": token, "audio": base64.b64encode(audio).decode("ascii")})
    secrets.SystemRandom().shuffle(public)
    payload = {"schema": SCHEMA, "manifest_sha256": hashlib.sha256(raw).hexdigest(), "trials": records}
    fingerprint = digest(payload)
    key = {"fingerprint": fingerprint, "payload": payload}
    data = {"schema": SCHEMA, "fingerprint": fingerprint, "trials": public}
    template = Path(__file__).with_name("hearing_template.html").read_text(encoding="utf-8")
    html = template.replace("__HEARING_DATA__", json.dumps(data, ensure_ascii=True).replace("<", "\\u003c"))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "blind.html").exists() or (out / "private-key.json").exists():
        raise ValueError("Output files already exist; choose a new output directory")
    (out / "private-key.json").write_text(json.dumps(key, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "blind.html").write_text(html, encoding="utf-8")
    print(f"Built {len(records)} trials in {out}. Keep private-key.json away from listeners.")


def review(key_path, submission_path):
    key, submission = load(key_path), load(submission_path)
    if not isinstance(key, dict) or set(key) != {"fingerprint", "payload"} or not isinstance(key["payload"], dict) or digest(key["payload"]) != key["fingerprint"]:
        raise ValueError("Invalid or altered private key")
    p = key["payload"]
    if set(p) != {"schema", "manifest_sha256", "trials"} or p["schema"] != SCHEMA or not isinstance(p["trials"], list) or not p["trials"]:
        raise ValueError("Invalid private key schema")
    if not isinstance(submission, dict) or set(submission) != {"schema", "fingerprint", "responses"} or submission["schema"] != SCHEMA or submission["fingerprint"] != key["fingerprint"] or not isinstance(submission["responses"], list):
        raise ValueError("Invalid submission schema or fingerprint")
    trials = {}
    for t in p["trials"]:
        if not isinstance(t, dict) or set(t) != {"token", "id", "activity", "reference", "audio_sha256"} or not all(isinstance(t[k], str) and t[k] for k in ("token", "id", "audio_sha256")) or t["activity"] not in ACTIVITIES or not isinstance(t["reference"], str) or t["token"] in trials:
            raise ValueError("Invalid private key trial")
        trials[t["token"]] = t
    answers = {}
    for a in submission["responses"]:
        if not isinstance(a, dict) or set(a) != {"token", "heard_full", "activity", "speech", "meaning", "contents", "comments"}:
            raise ValueError("Invalid response schema")
        token = a["token"]
        if not isinstance(token, str) or token not in trials or token in answers or a["heard_full"] is not True or a["activity"] not in ACTIVITIES | {"unsure"} or a["speech"] not in {"yes", "unsure", "no"} or a["meaning"] not in {"yes", "unsure", "no"} or not isinstance(a["contents"], str) or not isinstance(a["comments"], str):
            raise ValueError("Invalid or duplicate response")
        if a["meaning"] == "yes" and not a["contents"].strip():
            raise ValueError("Suspected contents required when meaning is yes")
        if a["meaning"] == "no" and a["contents"].strip():
            raise ValueError("Contents contradict meaning=no")
        answers[token] = a
    if set(answers) != set(trials):
        raise ValueError("Submission must cover every trial exactly once")
    rows = []
    for token, a in answers.items():
        t = trials[token]
        matches = a["activity"] == t["activity"] and a["speech"] == "no" and a["meaning"] == "no"
        rows.append({"id": t["id"], "answer": {k: v for k, v in a.items() if k != "token"}, "truth_activity": t["activity"], "reference": t["reference"], "joint_response_match": matches})
    total = len(rows)
    successes = sum(row["joint_response_match"] for row in rows)
    threshold = (3 * total + 3) // 4
    tally = {"joint_response_matches": successes, "trials": total, "75_percent_minimum": threshold,
             "reaches_arithmetic_minimum": successes >= threshold,
             "interpretation": "Tally of this submission only. Each match requires the correct activity (including none), speech=no, and meaning=no. Unsure, mismatch or yes fails. Review responses and reference text for meaning and context manually. This arithmetic does not certify performance or designate a formal cohort; confirm the frozen cohort and human review separately."}
    print(json.dumps({"fingerprint": key["fingerprint"], "tally": tally, "trials": rows}, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    b.add_argument("--manifest", required=True)
    b.add_argument("--out", required=True)
    r = sub.add_parser("review")
    r.add_argument("--key", required=True)
    r.add_argument("--submission", required=True)
    args = parser.parse_args()
    try:
        if args.command == "build": build(args.manifest, args.out)
        else: review(args.key, args.submission)
    except (ValueError, OSError, json.JSONDecodeError, TypeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
