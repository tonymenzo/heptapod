"""
# library.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

The experiment descriptions HEPTAPOD ships, and their background libraries.

The descriptions (heptapod-experiment/1) live in
data/experiments/<id>@<version>/ (entry.json with the sources it cites). An
experiment's background library is data/backgrounds/<id>/library.json: the
Standard Model samples for its common final states, each with its cross
section, K-factor, reach and SHA-256, and the scripts that generated them
(generation/). The samples' event files are too large to ship; they live in
a background store, <store>/<id>/<the sample's uri>.

A library final state serves a signal final state when the signal has at
least the objects it requires (`l` counts electrons and muons) and none it
vetoes. The most specific such final states are used (the largest number of
required objects), and their samples are merged. Where even these require
fewer of some object than the signal has (a four-muon final state for a
six-muon signal), no library final state matches the signal's multiplicity,
and `resolve` says so (library.multiplicity_shortfall and the note): the
samples are still screened in the signal's final state, but they were
chosen and validated for the smaller one.

`resolve` gives a screen what it needs: the description, and the samples
that serve the final state with their files in the store, each checked
against its SHA-256 (a file checked once is remembered by its size and
modification time in <store>/.sha256-checked.json).
"""

import hashlib
import json
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "data"
LEPTONS = ("e", "mu", "l")
CHECKED = ".sha256-checked.json"
NO_STORE = (
    "the background store is not set. It holds the libraries' event files as <experiment id>/samples/...; "
    "set it with `tb config set heptapod background_store <dir>`. To fill it, unpack the library's archive "
    "there, or regenerate the samples with data/backgrounds/<id>/generation/ (generate.py, then "
    "histograms.py, validate.py and build_library.py, run in <dir>/<id>), which writes a new library with "
    "its own hashes; point experiments_path at a data directory holding it."
)


def data_dir(path=None):
    """The data directory: the configured one, else the one shipped here."""
    return Path(path).expanduser() if path else DATA


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _version_key(v):
    return tuple((0, int(x)) if x.isdigit() else (1, x) for x in v.replace("-", ".").split("."))


def available(data=None):
    """The experiments, each with its versions, oldest first."""
    out = {}
    root = data_dir(data) / "experiments"
    for d in sorted(root.glob("*@*")) if root.is_dir() else []:
        if (d / "entry.json").is_file():
            i, v = d.name.split("@", 1)
            out.setdefault(i, []).append(v)
    return {i: sorted(vs, key=_version_key) for i, vs in out.items()}


def _listing(data):
    return ", ".join(f"{i} ({', '.join(vs)})" for i, vs in available(data).items()) or "none"


def find_entry(experiment, data=None):
    """The directory of `<id>@<version>`, or of the highest version of `<id>`."""
    root = data_dir(data) / "experiments"
    if "@" in experiment:
        found = [root / experiment] if (root / experiment / "entry.json").is_file() else []
    else:
        found = [d for d in root.glob(f"{experiment}@*") if (d / "entry.json").is_file()]
    if not found:
        raise ValueError(f"no experiment {experiment}; the experiments are {_listing(data)}")
    return max(found, key=lambda d: _version_key(d.name.split("@", 1)[1]))


def serves(requires, cuts, final_state):
    """Whether a library final state (its required objects and cuts) serves a signal final state."""
    n = {k: int(v) for k, v in final_state.items()}

    def have(k):
        return sum(n.get(x, 0) for x in LEPTONS) if k == "l" else n.get(k, 0)

    if any(have(k) > 0 for k in (cuts or {}).get("veto") or []):
        return False
    return all(have(k) >= need for k, need in requires.items())


def matching(library, final_state):
    """The ids of the most specific library final states that serve the signal's."""
    ok = {fs: sum(v["requires"].values()) for fs, v in library["final_states"].items()
          if serves(v["requires"], v.get("cuts"), final_state)}
    if not ok:
        return []
    top = max(ok.values())
    return sorted(fs for fs, n in ok.items() if n == top)


def shortfall(requires, final_state):
    """The objects of which a library final state requires fewer than the signal's final state has,
    {kind: [signal's count, library's count]}; empty when it matches the signal's multiplicity. Where either
    counts l, the electrons and muons are compared together as l."""
    sig = {k: int(v) for k, v in final_state.items()}
    lib = {k: int(v) for k, v in requires.items()}
    if "l" in sig or "l" in lib:
        for d in (sig, lib):
            d["l"] = sum(d.pop(k, 0) for k in LEPTONS)
    return {k: [n, lib.get(k, 0)] for k, n in sorted(sig.items()) if n > lib.get(k, 0)}


def library_path(entry, data=None):
    """The library file an entry names, or None. The entry names it relative to the data
    directory's parent ("data/backgrounds/<id>/library.json")."""
    ref = (entry.get("backgrounds") or {}).get("library")
    if not ref:
        return None
    rel = Path(ref)
    if rel.parts and rel.parts[0] == "data":
        rel = Path(*rel.parts[1:])
    return data_dir(data) / rel


def summary(experiment, data=None):
    """An experiment's versions, regions and library final states, for a listing."""
    d = find_entry(experiment, data)
    entry = json.loads((d / "entry.json").read_text())
    lib = library_path(entry, data)
    library = json.loads(lib.read_text()) if lib and lib.is_file() else None
    return {"experiment": f"{entry['id']}@{entry['version']}",
            "regions": [{"id": r["id"], "regime": r["regime"]} for r in entry.get("regions") or []],
            "library_final_states": {fs: v["requires"] for fs, v in (library or {}).get("final_states", {}).items()},
            "working_points": {k: [o["working_point"]] + list(o["working_points"])
                               for k, o in (entry.get("objects") or {}).items() if o.get("working_points")},
            "limitations": (library or {}).get("limitations") or []}


def multiplicity_note(short, final_state):
    """What a screen says when no library final state matches the signal's multiplicity."""
    def fewer(d):
        return ", ".join(f"{lib} {k} against {sig}" for k, (sig, lib) in d.items())

    used = "; ".join(f"{fs} requires {fewer(d)}" for fs, d in short.items())
    return (f"no library final state matches the signal's multiplicity {final_state}: the most specific that serve it "
            f"require fewer objects ({used}). Their samples are screened in the signal's final state, but they "
            "were chosen and validated for the smaller one, so processes that make the signal's multiplicity may "
            "be missing, and a sample with no selected event is a bound from its size, not a background estimate")


def _verified(path, expected, store):
    """Whether a file has the expected SHA-256, remembering files already checked."""
    cache_file = Path(store) / CHECKED
    try:
        cache = json.loads(cache_file.read_text())
    except (OSError, ValueError):
        cache = {}
    st = path.stat()
    key = str(path.resolve())
    hit = cache.get(key)
    if hit and hit["size"] == st.st_size and hit["mtime"] == st.st_mtime and hit["sha256"] == expected:
        return True
    ok = sha256(path) == expected
    if ok:
        cache[key] = {"size": st.st_size, "mtime": st.st_mtime, "sha256": expected}
        try:
            cache_file.write_text(json.dumps(cache, indent=1))
        except OSError:
            pass
    return ok


def sample(experiment, sample_id, store=None, data=None):
    """One library sample of an experiment, by id, for a selection of your own.

    Returns {"experiment" (id@version), "id", "process", "path" (absolute, in the store), "events",
    "cross_section_pb", "k_factor", "sha256"}. The path is checked against the library's SHA-256.
    Raises ValueError for an unknown experiment or sample (naming the ones there are), a description
    with no library, a missing store or file, or a file that does not match.
    """
    d = find_entry(experiment, data)
    spec = json.loads((d / "entry.json").read_text())
    lib = library_path(spec, data)
    if lib is None or not lib.is_file():
        raise ValueError(f"{spec['id']}@{spec['version']} has no background library")
    library = json.loads(lib.read_text())
    samples = {s["id"]: s for s in library["samples"]}
    if sample_id not in samples:
        raise ValueError(f"no sample {sample_id!r} in the {spec['id']} library; its samples are "
                         + ", ".join(f"{i} ({s['process']})" for i, s in samples.items()))
    if not store:
        raise ValueError(NO_STORE)
    s = samples[sample_id]
    path = Path(store).expanduser() / spec["id"] / s["file"]["uri"]
    if not path.is_file():
        raise ValueError(f"sample {sample_id}: {path} is not in the background store. " + NO_STORE)
    if not _verified(path, s["file"]["sha256"], Path(store).expanduser()):
        raise ValueError(f"sample {sample_id}: {path} does not match the library's SHA-256")
    return {"experiment": f"{spec['id']}@{spec['version']}", "id": sample_id, "process": s["process"],
            "path": str(path), "events": s.get("events"), "cross_section_pb": s["cross_section_pb"],
            "k_factor": s.get("k_factor", 1.0), "sha256": s["file"]["sha256"]}


# What a screen is told of a quoted background: its treatment and, where the library tabulates it, the
# expected events per bin of an observable at the library's exposure, with the citations.
QUOTED_KEYS = ("id", "label", "treatment", "observable", "luminosity_fb", "table", "cite")


def resolve(experiment, final_state, store=None, data=None):
    """The description of an experiment and the library samples that serve a final state.

    Returns {"spec", "experiment" (id@version, the entry's SHA-256, its source), "library" (final states
    used, limitations, quoted backgrounds) or None, "backgrounds" (samples for the screen, with absolute
    paths in the store), "note" (when the prompt background is unknown)}. Raises ValueError for an unknown
    experiment, a missing store or file, or a file whose SHA-256 does not match the library.
    """
    d = find_entry(experiment, data)
    spec = json.loads((d / "entry.json").read_text())
    out = {"spec": spec,
           "experiment": {"id": spec["id"], "version": spec["version"], "sha256": sha256(d / "entry.json"),
                          "source": "shipped with HEPTAPOD" if data is None else str(d)},
           "library": None, "backgrounds": []}
    lib = library_path(spec, data)
    if lib is None:
        out["note"] = "the description has no background library; prompt regions have no simulated background"
        return out
    library = json.loads(lib.read_text())
    chosen = matching(library, final_state)
    out["library"] = {"luminosity_fb": library.get("luminosity_fb"),
                      "final_states": [{"id": fs, "label": library["final_states"][fs]["label"],
                                        "requires": library["final_states"][fs]["requires"],
                                        "cuts": library["final_states"][fs].get("cuts") or {}} for fs in chosen],
                      "limitations": library.get("limitations") or [],
                      "quoted": [{k: q[k] for k in QUOTED_KEYS if k in q}
                                 for q in library.get("quoted") or []
                                 if not q.get("final_states") or set(q["final_states"]) & set(chosen)]}
    if not chosen:
        out["note"] = ("no library final state serves this final state: the prompt background is not known, so "
                       "a class is optimistic until a background is quoted or simulated")
        return out
    short = {fs: shortfall(library["final_states"][fs]["requires"], final_state) for fs in chosen}
    if all(short.values()):
        out["library"]["multiplicity_shortfall"] = short
        out["note"] = multiplicity_note(short, final_state)
    quoted_only = [fs for fs in chosen if library["final_states"][fs].get("background") == "quoted"]
    if quoted_only:
        out["note"] = ((out["note"] + "; ") if out.get("note") else "") + (f"the background of {', '.join(quoted_only)} is quoted, not simulated: the samples cannot "
                       "model it, so pass the quoted background in the signal's window as {'id', 'events', 'cite'}")
    simulated = [fs for fs in chosen if fs not in quoted_only]
    if not simulated:
        return out
    if not store:
        raise ValueError(NO_STORE)
    ids = list(dict.fromkeys(s["id"] for fs in simulated for s in library["final_states"][fs]["samples"]))
    samples = {s["id"]: s for s in library["samples"]}
    for sid in ids:
        s = samples[sid]
        path = Path(store).expanduser() / spec["id"] / s["file"]["uri"]
        if not path.is_file():
            raise ValueError(f"sample {sid}: {path} is not in the background store. " + NO_STORE)
        if not _verified(path, s["file"]["sha256"], Path(store).expanduser()):
            raise ValueError(f"sample {sid}: {path} does not match the library's SHA-256")
        b = {"id": sid, "path": str(path), "cross_section_pb": s["cross_section_pb"],
             "k_factor": s.get("k_factor", 1.0), "sha256": s["file"]["sha256"]}
        if s.get("reach"):
            b["reach"] = {k: v for k, v in s["reach"].items() if k in ("mass_min_gev", "mass_max_gev")}
        out["backgrounds"].append(b)
    return out
