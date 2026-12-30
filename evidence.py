import csv, json, re, tarfile, pathlib, sys, shutil, statistics, hashlib, collections, io, zipfile
from pathlib import Path

p = Path("public")
ids = sys.argv[1:]


def short(name):
    if re.search("mega_?gate", name, re.I):
        return "MegaGate"
    if re.search("mega_?moe", name, re.I):
        return "MegaMoE"
    return name


def check(b):
    for pattern in [
        rb"/(?:root|home|tmp|mnt|work|weights|data|opt|usr)/",
        rb"(?<![\d.])\d{1,3}(?:\.\d{1,3}){3}(?![\d.])",
        rb"(?i)authorization|password|github_pat|ghp_|api_key|localhost\.localdomain|docker|/dev/davinci",
    ]:
        m = re.search(pattern, b)
        if m:
            raise RuntimeError((f, m.group()[:16]))


def csvout(file, rows):
    with (p / file).open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


agg = []
events = []
for tag in ids:
    root = Path(tag)
    assert len((root / "client.log").read_text().splitlines()) == 43
    for f in ["client.log", "profile.log"]:
        check((root / f).read_bytes())
        shutil.copyfile(root / f, p / f"{tag}-{f}")
    stats = json.loads((root / f"{tag}-stats.json").read_text())
    path = p / f"{tag}-rank0.zip"
    if not path.exists():
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=5) as z:
            for stage in ["decode", "prefill"]:
                folder = Path(stage) / f"{tag}_ascend_pt" / "ASCEND_PROFILER_OUTPUT"
                for name in [
                    "kernel_details.csv",
                    "trace_view.json",
                    "op_statistic.csv",
                ]:
                    f = folder / name
                    data = f.read_bytes()
                    check(data)
                    if name != "op_statistic.csv":
                        key = "csv_sha256" if name.endswith(".csv") else "trace_sha256"
                        assert (
                            hashlib.sha256(data).hexdigest() == stats[stage]["0"][key]
                        )
                    z.writestr(f.as_posix(), data)
    for stage, data in stats.items():
        assert len(data) == 8
        sums = []
        for rank, v in data.items():
            counter = collections.Counter()
            for i, (span, (left, mid, right), dur) in enumerate(
                zip(v["spans"], v["indices"], v["dur"])
            ):
                assert len(dur) == right - left - 1
                kernel = dur[mid - left - 1]
                events.append(
                    dict(
                        run=tag,
                        stage=stage,
                        rank=rank,
                        occurrence=i + 1,
                        span_us=span,
                        kernel_us=kernel,
                        other_us=round(span - kernel, 6),
                    )
                )
                sums.append((span, kernel))
            for count, ops in v["sequence"]:
                for op in ops:
                    counter[short(op)] += count
            assert (
                counter["MegaMoE"]
                == len(v["spans"])
                == (400 if stage == "decode" else 160)
            )
            if rank == "0":
                print(
                    tag,
                    stage,
                    [(a, [short(x) for x in b]) for a, b in v["sequence"][:1]],
                )
        a, b = zip(*sums)
        agg.append(
            dict(
                run=tag,
                stage=stage,
                count=len(a),
                mean_span_us=round(statistics.mean(a), 4),
                median_span_us=round(statistics.median(a), 4),
                mean_kernel_us=round(statistics.mean(b), 4),
                mean_other_us=round(statistics.mean(a) - statistics.mean(b), 4),
            )
        )
    with zipfile.ZipFile(p / f"{tag}-all-ranks.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.write(root / f"{tag}-stats.json", f"{tag}-stats.json")
csvout("intervals.csv", events)
csvout("operators.csv", agg)
(p / "SHA256SUMS").write_text(
    "".join(
        f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.name}\n"
        for f in sorted(p.iterdir())
        if f.is_file() and f.name != "SHA256SUMS"
    )
)
