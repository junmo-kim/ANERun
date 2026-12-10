"""Build the reference answers of the decision self-test (Sources/anerun/DecisionGoldens.swift).

  requests  turn evaluation cases into /v1/decisions request bodies
  collect   send them twice to `anerun serve` for an installed model and record every answer
  build     join the requests, the FP32 references and the answers from the verified architectures
  swift     write DecisionGoldens.swift from built goldens

A case file is a JSON list of {"id", "state", "name", "type", "instructions", "criteria": [[key, description]],
optional "image": path}; a request directory holds <id>.json request bodies (as Tools/elephant/reference.py writes
them). A reference is JSONL of {"id", "result": {"answers": ...}} or a directory of <id>-reference.json files.
"""
import argparse
import base64
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

FORMAT = "anerun-decision-selftest/1"


def case_request(case):
    question = {"name": case["name"], "kind": case["type"], "instructions": case["instructions"],
                "candidates": [{"key": key, "description": text} for key, text in case.get("criteria", [])]}
    body = {"state": case["state"], "questions": [question]}
    if case.get("image"):
        body["image"] = base64.b64encode(Path(case["image"]).read_bytes()).decode()
    return body


def requests(args):
    wanted = args.ids.split(",")
    found = {}
    for path in args.cases or []:
        for case in json.loads(Path(path).read_text()):
            if case["id"] in wanted:
                found[case["id"]] = case_request(case)
    for directory in args.request_dir or []:
        for key in wanted:
            file = Path(directory) / f"{key}.json"
            if file.exists():
                found[key] = json.loads(file.read_text())
    missing = [key for key in wanted if key not in found]
    if missing:
        sys.exit(f"missing cases: {missing}")
    Path(args.out).write_text(json.dumps({key: found[key] for key in wanted}, ensure_ascii=False, indent=1))


def collect(args):
    bodies = json.loads(Path(args.requests).read_text())
    command = [args.anerun, "serve", "--model", args.model, "--port", str(args.port), "--idle-timeout", "0"]
    if args.data_dir:
        command += ["--data-dir", args.data_dir]
    server = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def call(body):
        request = urllib.request.Request(f"http://127.0.0.1:{args.port}/v1/decisions", json.dumps(body).encode(),
                                         {"content-type": "application/json"})
        for _ in range(600):
            try:
                return json.loads(urllib.request.urlopen(request, timeout=3600).read())
            except (ConnectionError, urllib.error.URLError):
                time.sleep(1)
        raise RuntimeError("server did not answer")

    try:
        with open(args.out, "w") as out:
            for repeat in range(2):
                for key, body in bodies.items():
                    start = time.monotonic()
                    response = call(body)
                    out.write(json.dumps({"id": key, "repeat": repeat, "ms": round((time.monotonic() - start) * 1000, 1),
                                          "result": response}) + "\n")
                    out.flush()
    finally:
        server.terminate()
        server.wait()


def distributions(result):
    rows = {}
    for name, answer in result["answers"].items():
        rows[name] = {"yes": answer["noul"]} if answer["type"] == "noul" else answer["probabilities"]
    return rows


def difference(a, b):
    if set(a) != set(b) or any(set(a[name]) != set(b[name]) for name in a):
        return 1.0
    return max(abs(a[name][key] - b[name][key]) for name in a for key in a[name])


def answer(distribution):
    if set(distribution) == {"yes"}:
        return "yes" if distribution["yes"] >= 0.5 else "no"
    return max(sorted(distribution), key=lambda key: distribution[key])


def load_references(paths):
    found = {}
    for path in paths:
        path = Path(path)
        if path.is_dir():
            for file in path.glob("*-reference.json"):
                found[file.name[:-len("-reference.json")]] = distributions(json.loads(file.read_text()))
        else:
            for line in path.read_text().splitlines():
                if line.strip():
                    row = json.loads(line)
                    found[row["id"]] = distributions(row["result"])
    return found


def build(args):
    bodies = json.loads(Path(args.requests).read_text())
    references = load_references(args.reference)
    devices = {}
    for item in args.device:
        architecture, path = item.split("=", 1)
        rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
        devices[architecture] = rows
    verified = sorted(devices)
    first = devices[verified[0]]
    cases, report = [], []
    for key, body in bodies.items():
        if key not in references:
            sys.exit(f"no reference for {key}")
        answers = [distributions(row["result"]) for architecture in verified for row in devices[architecture] if row["id"] == key]
        if len(answers) != 2 * len(verified):
            sys.exit(f"{key}: expected two answers from each of {verified}")
        device = answers[0]
        spread = max(difference(device, other) for other in answers)
        reference = references[key]
        error = difference(device, reference)
        same = all(answer(device[name]) == answer(reference[name]) for name in reference)
        report.append({"id": key, "reference_difference": error, "device_spread": spread, "same_answers": same,
                       "ms": [row["ms"] for row in first if row["id"] == key]})
        if spread > args.device_tolerance:
            sys.exit(f"{key}: the verified architectures or repeats disagree by {spread:.2e}")
        if not same or error > args.reference_tolerance:
            sys.exit(f"{key}: the verified answers differ from the reference ({error:.6f}, same answers: {same})")
        cases.append({"id": key, "request": json.dumps(body, ensure_ascii=False, separators=(",", ":")),
                      "reference": reference, "verified": device})
    golden = {"format": FORMAT, "model": args.model, "manifest_sha256": args.manifest, "verified": verified, "cases": cases}
    Path(args.out).write_text(json.dumps(golden, ensure_ascii=False))
    json.dump(report, sys.stdout, indent=1)
    print()


def swift(args):
    # One line each, so that the raw string literal needs only the delimiters' indentation.
    goldens = [json.dumps(json.loads(Path(path).read_text()), ensure_ascii=False) for path in args.goldens]
    for text in goldens:
        if '"#' in text:
            sys.exit("a golden contains the raw string delimiter")
    lines = ["// Self-test data of the published decision packages, one JSON document per pinned package.",
             "// Generated by Packages/DecisionRuntime/Tools/selftest_golden.py; do not edit by hand.",
             "enum DecisionGoldens {",
             "    static let all: [String] = ["]
    for text in goldens:
        lines += ['        #"""', '        ' + text, '        """#,']
    lines += ["    ]", "}", ""]
    Path(args.out).write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("requests")
    p.add_argument("--cases", action="append")
    p.add_argument("--request-dir", action="append")
    p.add_argument("--ids", required=True, help="comma-separated case IDs, in self-test order")
    p.add_argument("--out", required=True)
    p.set_defaults(run=requests)
    p = commands.add_parser("collect")
    p.add_argument("--anerun", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--data-dir")
    p.add_argument("--port", type=int, default=8396)
    p.add_argument("--requests", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(run=collect)
    p = commands.add_parser("build")
    p.add_argument("--model", required=True)
    p.add_argument("--manifest", required=True, help="SHA-256 of the pinned decision-manifest.json")
    p.add_argument("--requests", required=True)
    p.add_argument("--reference", action="append", required=True)
    p.add_argument("--device", action="append", required=True, help="ARCHITECTURE=collect output, once per verified architecture")
    p.add_argument("--reference-tolerance", type=float, default=0.01)
    p.add_argument("--device-tolerance", type=float, default=0.000001, help="the self-test's matches_verified tolerance")
    p.add_argument("--out", required=True)
    p.set_defaults(run=build)
    p = commands.add_parser("swift")
    p.add_argument("goldens", nargs="+")
    p.add_argument("--out", required=True)
    p.set_defaults(run=swift)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
