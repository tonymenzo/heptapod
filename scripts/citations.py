"""
# citations.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

The references HEPTAPOD's data cite, and the files their quotes come from.

The experiment entries, background libraries and hadronic records quote
papers. Each citation keeps its source, locator, quote, the path of the file
the quote is in and that file's SHA-256. Files HEPTAPOD may not redistribute
(arXiv submissions, journal and preprint material) are not in the repository.
This script lists the references and gets those files back.

    python scripts/citations.py build     # write CITATIONS.md (BibTeX cached in data/citations.bib and,
                                          # for the software the tools run, data/software.bib)
    python scripts/citations.py fetch     # download the cited arXiv files and check their SHA-256
    python scripts/citations.py check     # fail if a file that may not be redistributed is tracked by git

`fetch` tries each arXiv version of a paper until the named file has the
recorded SHA-256, and writes it where the citation says. Journal and preprint
files are listed with their links, to be fetched by hand.
"""
import argparse
import collections
import gzip
import hashlib
import io
import json
import re
import subprocess
import sys
import tarfile
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
BIB = DATA / "citations.bib"
SOFTWARE = DATA / "software.yaml"
SOFTWARE_BIB = DATA / "software.bib"
OUT = ROOT / "CITATIONS.md"
UA = {"User-Agent": "heptapod-citations/1.0"}

# Kinds of saved file that may be redistributed: PDG data (CC BY 4.0, cited),
# HEPData records (CC0), and HEPTAPOD's own derived files.
REDISTRIBUTABLE = ("pdg", "hepdata", "derived")

TEXKEY = re.compile(r"^([A-Za-z][\w.\-]*:\d{4}[a-z]{2,3})\b")
ARXIV = re.compile(r"(?:arXiv:)?\b(\d{4}\.\d{4,5}|(?:hep|astro|nucl|gr)-[a-z]+/\d{7})\b")
HEPDATA = re.compile(r"HEPData (ins\d+) v(\d+)")
DOI = re.compile(r"\b(10\.\d{4,9}/[^\s,;]+)")
URL = re.compile(r"https?://[^\s,;)]+")


def _walk(obj):
    if isinstance(obj, dict):
        if "quote" in obj and "source" in obj:
            yield obj
        for v in obj.values():
            yield from _walk(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _walk(v)


def documents():
    """(area, label, directory, data) for every document that carries citations."""
    for p in sorted(DATA.glob("experiments/*/entry.json")):
        yield "Experiment entries", p.parent.name, p.parent, json.loads(p.read_text())
    for p in sorted(DATA.glob("backgrounds/*/library.json")):
        yield "Background libraries", p.parent.name, p.parent, json.loads(p.read_text())
    for p in sorted(DATA.glob("hadrons/records/*/entry.json")):
        yield "Hadronic records", p.parent.name, p.parent, json.loads(p.read_text())


def parse(source):
    """The identifiers in a citation's source string."""
    ref = {"source": source}
    if m := TEXKEY.match(source):
        ref["texkey"] = m.group(1)
    if m := ARXIV.search(source):
        ref["arxiv"] = m.group(1)
    if m := HEPDATA.search(source):
        ref["hepdata"] = f"{m.group(1)}.v{m.group(2)}"
    if m := DOI.search(source):
        ref["doi"] = m.group(1).rstrip(".")
    if m := URL.search(source):
        ref["url"] = m.group(0)
    ref["key"] = ref.get("texkey") or (f"arXiv:{ref['arxiv']}" if "arxiv" in ref else source.split(",")[0])
    return ref


def kind(file):
    """'arxiv', 'pdg', 'hepdata', 'journal', 'preprint' or 'derived', from a saved file's path."""
    parts = Path(file).parts
    if "sources" not in parts:
        return "other"
    k = parts[parts.index("sources") + 1]
    return "arxiv" if k.lower().startswith("arxiv-") else k


def collect():
    refs = {}
    for area, label, d, data in documents():
        for c in _walk(data):
            r = parse(c["source"])
            ref = refs.setdefault(r["key"], {**r, "areas": collections.defaultdict(lambda: collections.defaultdict(set)),
                                             "files": {}})
            for k, v in r.items():
                ref.setdefault(k, v)
            ref["areas"][area][label].add(c.get("id", "?"))
            if c.get("file"):
                path = (d / c["file"]).resolve().relative_to(ROOT)
                ref["files"][str(path)] = c.get("sha256")
    return refs


def _get(url, timeout=60):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
        return r.read()


def _inspire_bibtex(ref):
    if "texkey" in ref:
        q = f'texkeys:"{ref["texkey"]}"'
    elif "arxiv" in ref:
        q = f"arxiv:{ref['arxiv']}"
    elif "doi" in ref:
        q = f"doi:{ref['doi']}"
    else:
        return None
    url = "https://inspirehep.net/api/literature?" + urllib.parse.urlencode({"q": q, "format": "bibtex", "size": 1})
    text = _get(url).decode().strip()
    return text or None


def _bib_entries(text):
    out = {}
    for m in re.finditer(r"@\w+\{([^,]+),.*?\n\}", text, re.S):
        out[m.group(1).strip()] = m.group(0)
    return out


def software_spec():
    import yaml

    return yaml.safe_load(SOFTWARE.read_text(encoding="utf-8"))


def _software_lookup(ref):
    return ref.get("arxiv") or ref.get("doi") or ref.get("inspire")


def software_cache():
    """{lookup: (key, entry)} of data/software.bib: each entry follows a line naming what it was looked up by."""
    if not SOFTWARE_BIB.exists():
        return {}
    text = SOFTWARE_BIB.read_text(encoding="utf-8")
    return {m.group(1).strip(): (m.group(3).strip(), m.group(2))
            for m in re.finditer(r"^% lookup: ([^\n]+)\n(@\w+\{([^,]+),.*?\n\})", text, re.S | re.M)}


def build_software():
    """Fetch the BibTeX of every reference in data/software.yaml that is not cached yet; write data/software.bib."""
    spec, cache = software_spec(), software_cache()
    for pid, pkg in spec["packages"].items():
        for ref in pkg.get("cite") or []:
            look = _software_lookup(ref)
            if look in cache:
                continue
            q = f"arxiv:{ref['arxiv']}" if "arxiv" in ref else f"doi:{ref['doi']}" if "doi" in ref else ref["inspire"]
            url = "https://inspirehep.net/api/literature?" + urllib.parse.urlencode({"q": q, "format": "bibtex", "size": 1})
            try:
                found = _bib_entries(_get(url).decode().strip())
            except OSError as exc:
                print(f"  {pid}: INSPIRE unreachable ({exc})", file=sys.stderr)
                continue
            if not found:
                print(f"  {pid}: {look} not found on INSPIRE", file=sys.stderr)
                continue
            cache[look] = next(iter(found.items()))
            time.sleep(0.4)
    order = [_software_lookup(r) for pkg in spec["packages"].values() for r in pkg.get("cite") or []]
    blocks = [f"% lookup: {look}\n{cache[look][1]}" for look in dict.fromkeys(order) if look in cache]
    SOFTWARE_BIB.write_text("% The references of the software HEPTAPOD's tools run (data/software.yaml), as INSPIRE gives them.\n"
                            "% Written by scripts/citations.py build; not edited by hand.\n\n" + "\n\n".join(blocks) + "\n")
    return spec, cache


def render_software(spec, cache):
    lines = ["## Software", "",
             "The software HEPTAPOD's tools run, and the references each asks to be cited (`data/software.yaml`, "
             "BibTeX in `data/software.bib`).",
             "`SoftwareCitationsTool` returns the entries owed for a given set of tool calls.",
             "A reference with a condition is owed only when that use applies.", ""]
    always = spec.get("always") or []
    for pid, pkg in spec["packages"].items():
        lines += [f"### {pkg['name']}", ""]
        if pkg.get("url"):
            lines.append(f"- Source: <{pkg['url']}>")
        if pid in always:
            lines.append("- Cited whenever any tool is used.")
        elif pkg.get("tools"):
            lines.append("- Run by: " + ", ".join(f"`{t}`" for t in pkg["tools"]))
        for ref in pkg.get("cite") or []:
            key, _ = cache.get(_software_lookup(ref), (None, None))
            where = f"arXiv:{ref['arxiv']}" if "arxiv" in ref else f"doi:{ref['doi']}" if "doi" in ref else "INSPIRE"
            lines.append(f"- Cite: `{key or '(not fetched)'}` ({where})" + (f", when {ref['when']}" if ref.get("when") else ""))
        lines.append("")
        entries = [cache[_software_lookup(r)][1] for r in pkg.get("cite") or [] if _software_lookup(r) in cache]
        if entries:
            lines += ["```bibtex", "\n\n".join(entries), "```", ""]
    return "\n".join(lines)


def build(args):
    refs = collect()
    cache = _bib_entries(BIB.read_text()) if BIB.exists() else {}
    for key, ref in sorted(refs.items()):
        if key in cache or ref.get("bibkey") in cache:
            continue
        try:
            bib = _inspire_bibtex(ref)
        except OSError as exc:
            print(f"  {key}: INSPIRE unreachable ({exc})", file=sys.stderr)
            continue
        if not bib:
            print(f"  {key}: not found on INSPIRE", file=sys.stderr)
            continue
        found = _bib_entries(bib)
        if found:
            bibkey, entry = next(iter(found.items()))
            cache[key if key == bibkey else bibkey] = entry
            ref["bibkey"] = bibkey
        time.sleep(0.4)
    BIB.write_text("\n\n".join(cache[k] for k in sorted(cache)) + "\n")
    bykey = {}
    for k, entry in cache.items():
        bykey[k] = entry
        for ref in refs.values():
            if ref.get("arxiv") and f"{ref['arxiv']}" in entry:
                bykey.setdefault(ref["key"], entry)
    spec, software = build_software()
    OUT.write_text(render(refs, bykey).rstrip("\n") + "\n\n" + render_software(spec, software))
    print(f"wrote {OUT.relative_to(ROOT)} ({len(refs)} references) and {BIB.relative_to(ROOT)} ({len(cache)} entries); "
          f"{SOFTWARE_BIB.relative_to(ROOT)} ({len(software)} entries)")


def _links(ref):
    links = []
    if "arxiv" in ref:
        links.append(f"[arXiv:{ref['arxiv']}](https://arxiv.org/abs/{ref['arxiv']})")
    if "texkey" in ref:
        links.append(f"[INSPIRE](https://inspirehep.net/literature?q=texkeys%3A{urllib.parse.quote(ref['texkey'])})")
    elif "arxiv" in ref:
        links.append(f"[INSPIRE](https://inspirehep.net/literature?q=arxiv%3A{ref['arxiv']})")
    if "doi" in ref:
        links.append(f"[DOI](https://doi.org/{ref['doi']})")
    if "hepdata" in ref:
        links.append(f"[HEPData](https://www.hepdata.net/record/{ref['hepdata']})")
    if "url" in ref and "arxiv.org" not in ref["url"]:
        links.append(f"[source]({ref['url']})")
    return links


def _title(bib):
    m = re.search(r'title\s*=\s*"\{?(.*?)\}?"\s*,', bib or "", re.S)
    return re.sub(r"\s+", " ", m.group(1)).strip() if m else None


def render(refs, bib):
    lines = ["# Citations", "",
             "The references HEPTAPOD's experiment entries, background libraries and hadronic records cite, "
             "with the full BibTeX of each, and at the end the references of the software its tools run.",
             "Every citation in the data keeps its source, locator, quote, and the path and SHA-256 of the file the "
             "quote is in.",
             "Files HEPTAPOD may not redistribute (arXiv submissions, journal and preprint material) are not in the "
             "repository or its releases.",
             "`python scripts/citations.py fetch` downloads the cited arXiv files and checks each against its "
             "SHA-256; the others are linked below.",
             "Some saved copies were edited before their hash was taken (flattened, with their inputs inlined); "
             "for those, fetch writes the paper's original TeX beside the cited path, in `arxiv-original/`.",
             "PDG data (CC BY 4.0), HEPData records (CC0) and HEPTAPOD's own derived files are kept.",
             "This file is generated by `python scripts/citations.py build`.", ""]
    areas = collections.defaultdict(list)
    for key, ref in refs.items():
        first = sorted(ref["areas"])[0]
        areas[first].append((key, ref))
    for area in ("Experiment entries", "Background libraries", "Hadronic records"):
        if not areas.get(area):
            continue
        lines += [f"## {area}", ""]
        rows = []
        for key, ref in areas[area]:
            entry = bib.get(key) or bib.get(ref.get("bibkey", ""))
            m = re.match(r"@\w+\{([^,]+),", entry or "")
            rows.append(((m.group(1).strip() if m else key), key, ref, entry))
        for heading, key, ref, entry in sorted(rows, key=lambda r: r[0].lower()):
            title = _title(entry)
            lines.append(f"### {heading}" + (f": {title}" if title else ""))
            lines.append("")
            links = _links(ref)
            if links:
                lines.append("- Links: " + ", ".join(links))
            for a in sorted(ref["areas"]):
                cited = "; ".join(f"`{label}` ({', '.join(sorted(ids))})" for label, ids in sorted(ref["areas"][a].items()))
                lines.append(f"- Cited by ({a.lower()}): {cited}")
            for f, sha in sorted(ref["files"].items()):
                k = kind(f)
                note = "kept" if k in REDISTRIBUTABLE else ("fetch" if k == "arxiv" else "not distributed")
                lines.append(f"- File ({note}): `{f}`, SHA-256 `{sha}`")
            lines.append("")
            if entry:
                lines += ["```bibtex", entry.strip(), "```", ""]
            else:
                lines += [f"Source as cited: {ref['source']}", ""]
    return "\n".join(lines)


def _arxiv_members(blob):
    """{member path: bytes} of an arXiv e-print (a gzipped tarball or a single gzipped file)."""
    try:
        with tarfile.open(fileobj=io.BytesIO(blob), mode="r:*") as tar:
            return {m.name: tar.extractfile(m).read() for m in tar.getmembers() if m.isfile()}
    except tarfile.ReadError:
        try:
            return {"": gzip.decompress(blob)}
        except OSError:
            return {"": blob}


def fetch(args):
    refs = collect()
    todo = [(f, sha, ref) for ref in refs.values() for f, sha in ref["files"].items() if kind(f) == "arxiv"]
    by_paper = collections.defaultdict(list)
    for f, sha, ref in todo:
        by_paper[ref.get("arxiv")].append((f, sha))
    # Figures the tests compare against, from the same papers (not quoted, so not in the citations).
    extra = DATA / "hadrons" / "validation_files.json"
    if extra.exists():
        for v in json.loads(extra.read_text())["files"]:
            by_paper[v["arxiv"]].append((v["file"], v["sha256"]))
    ok = bad = present = 0
    for arxiv, files in sorted(by_paper.items(), key=lambda kv: str(kv[0])):
        want = []
        for f, sha in files:
            p = ROOT / f
            if p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest() == sha:
                present += 1
            else:
                want.append((f, sha))
        if not want or not arxiv:
            continue
        found, members = {}, None
        for v in range(1, 15):
            try:
                blob = _get(f"https://arxiv.org/e-print/{arxiv}v{v}")
            except OSError:
                break
            members = _arxiv_members(blob)
            for f, sha in want:
                for name, data in members.items():
                    if (name == "" or name.endswith(Path(f).name)) and hashlib.sha256(data).hexdigest() == sha:
                        found[f] = data
            time.sleep(3)  # arXiv asks automated clients to pace their requests
            if len(found) == len(want):
                break
        latest = members
        for f, sha in want:
            if f in found:
                (ROOT / f).parent.mkdir(parents=True, exist_ok=True)
                (ROOT / f).write_bytes(found[f])
                ok += 1
            else:
                # No arXiv version has this file with this hash: the saved copy was edited (for
                # example flattened, with its inputs inlined). Write the latest e-print's TeX
                # beside it, so the quotes can still be read in the original.
                bad += 1
                d = (ROOT / f).parent / "arxiv-original"
                for name, data in (latest or {}).items():
                    if name.endswith((".tex", ".bbl")) or name == "":
                        q = d / (name or Path(f).name)
                        q.parent.mkdir(parents=True, exist_ok=True)
                        q.write_bytes(data)
                print(f"  no arXiv version matches SHA-256 {sha[:12]} (an edited copy): {f}; "
                      f"the original TeX of arXiv:{arxiv} is in {d.relative_to(ROOT)}", file=sys.stderr)
    manual = sorted({(f, ref["key"]) for ref in refs.values() for f in ref["files"] if kind(f) in ("journal", "preprint")})
    print(f"arXiv files (quoted, and figures the tests use): {present} already present, {ok} fetched, "
          f"{bad} edited copies whose original was fetched instead")
    for f, key in manual:
        if not (ROOT / f).is_file():
            print(f"  fetch by hand ({key}, see CITATIONS.md): {f}")
    return 0


def tracked_problems():
    out = subprocess.run(["git", "ls-files", "data"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return [f for f in out.splitlines() if "sources" in Path(f).parts and kind(f) not in REDISTRIBUTABLE]


def check(args):
    bad = tracked_problems()
    for f in bad:
        print(f"tracked but may not be redistributed: {f}")
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("build", "fetch", "check"))
    args = ap.parse_args()
    return {"build": build, "fetch": fetch, "check": check}[args.command](args) or 0


if __name__ == "__main__":
    sys.exit(main())
