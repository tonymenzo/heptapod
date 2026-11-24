"""Write the weak-sector records of phase 3: decay constants and Standard Model
inputs (heptapod-hadronic/2), and the charged mesons and the tau in
pdg_masses.json.

Run from the repository root: python data/hadrons/build/build_weak_records.py

Every value comes from the literature collection in data/hadrons/build/weak/,
whose entries carry the locator, verbatim quote, file and SHA-256 of their
source. Each quote is checked against its file again before a record is
written, and a record is never overwritten: a changed record is a new version.
"""
import hashlib
import json
import re
import sys
from pathlib import Path

H = Path(__file__).resolve().parents[1]
WEAK = H / "build" / "weak"
OUT = H / "records"
MASSES = H / "pdg_masses.json"
VERSION = "1.0.0"
FORMAT = "heptapod-hadronic/2"
HBAR_GEV_S = 6.582119569e-25          # exact in the 2019 SI
TEST = "tools/hadrons/tests/test_weak_records.py::test_validation"

PDG_SOURCE = ("ParticleDataGroup:2026mpi, PDG API edition 2026 (https://pdgapi.lbl.gov/summaries/{pid}, "
              "data release 2026-05-30, CC BY 4.0), Int. J. Mod. Phys. A 41 (2026) 2630011")
PDG_REVIEW = ("ParticleDataGroup:2026mpi, Review of Particle Physics 2026, {sec} ({url}, CC BY 4.0), "
              "Int. J. Mod. Phys. A 41 (2026) 2630011; quoted from the text extracted by pdftotext 25.12.0 -layout")

PARTS = {p: json.loads((WEAK / f"{p}.json").read_text()) for p in ("pdg", "pdgrev", "flag", "other", "hnl")}


def norm_ws(s):
    return re.sub(r"\s+", " ", s).strip()


def ref_of(part, key):
    for r in PARTS[part]["references"]:
        if r["key"] == key:
            return r
    raise KeyError(f"{part}: no reference {key}")


def value(part, key, i):
    """The i-th value of a reference, with its quote checked against the saved file."""
    v = ref_of(part, key)["values"][i]
    if v.get("label") != "V":
        raise ValueError(f"{part}/{key}[{i}] is not a verified value")
    f = H / v["file"]
    raw = f.read_bytes()
    if hashlib.sha256(raw).hexdigest() != v["sha256"]:
        raise ValueError(f"{part}/{key}[{i}]: sha256 of {v['file']} changed")
    if norm_ws(v["quote"]) not in norm_ws(raw.decode("utf-8", errors="replace")):
        raise ValueError(f"{part}/{key}[{i}]: quote not in {v['file']}")
    return v


def source_of(part, key, v):
    r = ref_of(part, key)
    if part == "pdg":
        pid = re.search(r"pdgid (\S+)", v["locator"]["value"]).group(1)
        return PDG_SOURCE.format(pid=re.match(r"[SM]\d{3}", pid).group(0))
    if part == "pdgrev":
        sec = r["title"].split(", ", 1)[1].rsplit(" (", 1)[0]
        return PDG_REVIEW.format(sec=sec, url=r["url"])
    arx = f"arXiv:{r['arxiv']}v{r['arxiv_version']} (TeX source)" if r.get("arxiv") else ""
    return ", ".join(x for x in (r.get("texkey"), arx, r.get("journal")) if x)


def citation(cid, part, key, i):
    v = value(part, key, i)
    loc = v["locator"]["value"] if isinstance(v["locator"], dict) else v["locator"]
    return {"id": cid, "source": source_of(part, key, v), "locator": loc, "quote": v["quote"],
            "file": "../../" + v["file"], "sha256": v["sha256"]}


def write(rec):
    d = OUT / f"{rec['id']}@{rec['version']}"
    path = d / "entry.json"
    text = json.dumps(rec, indent=1, ensure_ascii=False) + "\n"
    if path.is_file():
        if path.read_text() != text:
            sys.exit(f"{path} exists with other content: released records never change; bump the version")
        return
    d.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


# ------------------------------------------------------------------ decay constants

FLAG_REF = ("flag", "FLAG2024")
FLAG_DEF = {  # convention values of the FLAG reference
    "pi_k": 0, "d": 10, "b": 17,
}
DEF_TEX = {
    "fpi": r"\langle 0|\bar d\gamma_\mu\gamma_5 u|\pi^+(p)\rangle = i p_\mu f_{\pi^+}",
    "fk": r"\langle 0|\bar s\gamma_\mu\gamma_5 u|K^+(p)\rangle = i p_\mu f_{K^+}",
    "fd": r"\langle 0|\bar c\gamma^\mu\gamma_5 d|D^+(p)\rangle = i p^\mu f_{D}",
    "fds": r"\langle 0|\bar c\gamma^\mu\gamma_5 s|D_s^+(p)\rangle = i p^\mu f_{D_s}",
    "fb": r"\langle 0|\bar b\gamma^\mu\gamma_5 u|B^-(p)\rangle = i p^\mu f_{B}",
    "fbs": r"\langle 0|\bar b\gamma^\mu\gamma_5 s|\bar B_s(p)\rangle = i p^\mu f_{B_s}",
    "fbc": r"\langle 0|\bar b\gamma^\mu\gamma_5 c|B_c^-(p)\rangle = i p^\mu f_{B_c}",
}
CONV = ("The normalisation in which f_pi+ is about 130 MeV (Gamma(P -> l nu) is proportional to f_P^2/(8 pi)); "
        "a source in the f_pi ~ 92 MeV normalisation must be multiplied by sqrt(2). The value is for the "
        "isospin-symmetric or charged meson as stated in the notes, in GeV.")


def decay_constant(rid, process, tex_key, def_ix, cite_val, quoted, nf, alternatives, notes, validation=()):
    """quoted: the (value, error) as the source gives them, in the source's unit."""
    part, key, i = cite_val
    v = value(part, key, i)
    if abs(v["value"] - quoted[0]) > 1e-9 or abs((v.get("error") or 0) - quoted[1]) > 1e-9:
        raise ValueError(f"{rid}: {v['value']}({v.get('error')}) is not the expected {quoted}")
    to_gev = {"MeV": 1e-3, "GeV": 1.0}[v["unit"]]
    cites = [citation("value", part, key, i)]
    if def_ix is not None:
        cites.append(citation("definition", *FLAG_REF, def_ix))
    rec = {
        "format": FORMAT, "id": rid, "version": VERSION, "kind": "decay_constant", "process": process,
        "unit": "GeV",
        "definition": {"tex": DEF_TEX[tex_key], "conventions": CONV,
                       **({"cite": "definition"} if def_ix is not None else {})},
        "parametrisation": {"form": "constant"},
        "parameters": {"value": {"value": round(quoted[0] * to_gev, 12), "error": round(quoted[1] * to_gev, 12),
                                 "cite": "value", "note": f"{quoted[0]}({quoted[1]}) {v['unit']} as quoted; {nf}"}},
        "alternatives": [{"id": f"{a}@{VERSION}", "why": w} for a, w in alternatives],
        "validation": list(validation),
        "citations": cites,
        "notes": notes,
    }
    return rec


def pdg_br_check(quantity, pid_key_index, tolerance, kind, inputs):
    v = value("pdg", "PDG2026", pid_key_index)
    cid = "check-" + re.sub(r"[^a-z0-9]+", "-", quantity.lower()).strip("-")
    entry = {"quantity": quantity, "value": v["value"], "error": v.get("error"),
             "tolerance": tolerance, "cite": cid, "test": TEST, "kind": kind, "inputs": inputs}
    if v.get("error") is None:
        entry["error_note"] = "asymmetric in the PDG summary; see the quote"
    return entry, citation(cid, "pdg", "PDG2026", pid_key_index)


def with_checks(rec, checks):
    for entry, cite in checks:
        rec["validation"].append(entry)
        rec["citations"].append(cite)
    return rec


RADIATIVE = ("the rate is evaluated at tree level times S_EW; the long-distance electromagnetic corrections "
             "are not included and the tolerance allows 2% for them")


def build_decay_constants():
    recs = []
    recs.append(with_checks(decay_constant(
        "fpi", "pi+ -> vacuum (axial current)", "fpi", FLAG_DEF["pi_k"], ("flag", "FLAG2024", 6), (130.2, 0.8),
        "FLAG 2024, Nf = 2+1 (no Nf = 2+1+1 average: those calculations set the scale with f_pi)", [],
        "Lattice value, so that the leptonic pion decays test it independently of their own use to extract "
        "f_pi. FLAG 2024 gives no Nf = 2+1+1 average for f_pi."),
        [pdg_br_check("BR(pi+ -> mu+ nu_mu)", 40, 0.03, "independent",
                      "f_pi, |V_ud| (superallowed beta decays), tau_pi, S_EW; " + RADIATIVE),
         pdg_br_check("BR(tau- -> pi- nu_tau)", 57, 0.03, "independent",
                      "f_pi, |V_ud| (superallowed beta decays), tau_tau, S_EW; " + RADIATIVE)]))
    recs.append(with_checks(decay_constant(
        "fk", "K+ -> vacuum (axial current)", "fk", FLAG_DEF["pi_k"], ("flag", "FLAG2024", 7), (155.7, 0.3),
        "FLAG 2024, Nf = 2+1+1", [("fk-nf21", "FLAG 2024 Nf = 2+1 average, without dynamical charm")],
        "The Nf = 2+1+1 average uses f_pi to set the lattice scale (FLAG Sec. 5.6)."),
        [pdg_br_check("BR(K+ -> mu+ nu_mu)", 42, 0.03, "consistency",
                      "f_K, |V_us| (PDG average, which uses K_l2), tau_K, S_EW; " + RADIATIVE),
         pdg_br_check("BR(tau- -> K- nu_tau)", 58, 0.04, "independent",
                      "f_K, |V_us| (PDG average, which does not use tau decays), tau_tau, S_EW; " + RADIATIVE)]))
    recs.append(decay_constant(
        "fk-nf21", "K+ -> vacuum (axial current)", "fk", FLAG_DEF["pi_k"], ("flag", "FLAG2024", 8), (155.7, 0.7),
        "FLAG 2024, Nf = 2+1", [("fk", "FLAG 2024 Nf = 2+1+1 average, the default")], "Alternative to fk."))
    recs.append(with_checks(decay_constant(
        "fd", "D+ -> vacuum (axial current)", "fd", FLAG_DEF["d"], ("flag", "FLAG2024", 14), (212.0, 0.7),
        "FLAG 2024, Nf = 2+1+1", [("fd-nf21", "FLAG 2024 Nf = 2+1 average")],
        "FLAG rescaled the error of the Nf = 2+1+1 average by 1.22 (Sec. 7.1)."),
        [pdg_br_check("BR(D+ -> mu+ nu_mu)", 48, 0.08, "independent",
                      "f_D, |V_cd| (CKM unitarity fit), tau_D, S_EW; " + RADIATIVE)]))
    recs.append(decay_constant(
        "fd-nf21", "D+ -> vacuum (axial current)", "fd", FLAG_DEF["d"], ("flag", "FLAG2024", 11), (210.4, 1.5),
        "FLAG 2024, Nf = 2+1", [("fd", "FLAG 2024 Nf = 2+1+1 average, the default")], "Alternative to fd."))
    recs.append(with_checks(decay_constant(
        "fds", "D_s+ -> vacuum (axial current)", "fds", FLAG_DEF["d"], ("flag", "FLAG2024", 15), (249.9, 0.5),
        "FLAG 2024, Nf = 2+1+1", [("fds-nf21", "FLAG 2024 Nf = 2+1 average")], ""),
        [pdg_br_check("BR(D_s+ -> mu+ nu_mu)", 49, 0.06, "independent",
                      "f_Ds, |V_cs| (CKM unitarity fit), tau_Ds, S_EW; " + RADIATIVE),
         pdg_br_check("BR(D_s+ -> tau+ nu_tau)", 50, 0.08, "independent",
                      "f_Ds, |V_cs| (CKM unitarity fit), tau_Ds, S_EW; " + RADIATIVE)]))
    recs.append(decay_constant(
        "fds-nf21", "D_s+ -> vacuum (axial current)", "fds", FLAG_DEF["d"], ("flag", "FLAG2024", 12),
        (247.7, 1.2), "FLAG 2024, Nf = 2+1", [("fds", "FLAG 2024 Nf = 2+1+1 average, the default")],
        "Alternative to fds."))
    recs.append(with_checks(decay_constant(
        "fb", "B+ -> vacuum (axial current)", "fb", FLAG_DEF["b"], ("flag", "FLAG2024", 22), (190.0, 1.3),
        "FLAG 2024, Nf = 2+1+1", [("fb-nf21", "FLAG 2024 Nf = 2+1 average")],
        "Isospin-averaged: FLAG gives no separate f_B+ and f_B0 averages and estimates f_B+ - f_B ~ 0.5 MeV."),
        [pdg_br_check("BR(B+ -> tau+ nu_tau)", 53, 0.45, "independent",
                      "f_B, |V_ub| (CKM unitarity fit), tau_B, S_EW; the measured branching fraction has an "
                      "uncertainty of about 20%")]))
    recs.append(decay_constant(
        "fb-nf21", "B+ -> vacuum (axial current)", "fb", FLAG_DEF["b"], ("flag", "FLAG2024", 19), (192.0, 4.3),
        "FLAG 2024, Nf = 2+1", [("fb", "FLAG 2024 Nf = 2+1+1 average, the default")], "Alternative to fb."))
    recs.append(decay_constant(
        "fbs", "B_s -> vacuum (axial current)", "fbs", FLAG_DEF["b"], ("flag", "FLAG2024", 23), (230.3, 1.3),
        "FLAG 2024, Nf = 2+1+1", [("fbs-nf21", "FLAG 2024 Nf = 2+1 average")], ""))
    recs.append(decay_constant(
        "fbs-nf21", "B_s -> vacuum (axial current)", "fbs", FLAG_DEF["b"], ("flag", "FLAG2024", 20),
        (228.4, 3.7), "FLAG 2024, Nf = 2+1", [("fbs", "FLAG 2024 Nf = 2+1+1 average, the default")],
        "Alternative to fbs."))
    fbc = decay_constant(
        "fbc", "B_c+ -> vacuum (axial current)", "fbc", None, ("other", "HPQCD-McNeile2012", 2), (427, 6),
        "HPQCD 2012, Nf = 2+1, HISQ b quarks",
        [("fbc-hpqcd15", "HPQCD 2015, Nf = 2+1+1 with NRQCD b quarks, 434(15) MeV")],
        "No FLAG average exists for f_Bc. The paper quotes 0.427(6)(2) GeV in the text and 427(6) MeV in "
        "the conclusions; the record takes the latter.")
    fbc["definition"]["conventions"] += (" HPQCD 2012 uses the same normalisation as FLAG (f_pi ~ 130 MeV); the "
                                        "matrix element is written here in the FLAG form.")
    recs.append(fbc)
    alt = decay_constant(
        "fbc-hpqcd15", "B_c+ -> vacuum (axial current)", "fbc", None, ("other", "HPQCD-Colquhoun2015", 1),
        (0.434, 0.015), "HPQCD 2015, Nf = 2+1+1, NRQCD b quarks", [("fbc", "HPQCD 2012, the default")],
        "Alternative to fbc.")
    recs.append(alt)
    return recs


# ------------------------------------------------------------------ Standard Model inputs

def sm_input(rid, process, part, key, i, alternatives, notes, error=None, extra=None):
    v = value(part, key, i)
    err = error if error is not None else v.get("error")
    par = {"value": v["value"], "error": err, "cite": "value"}
    if extra:
        par.update(extra)
    return {
        "format": FORMAT, "id": rid, "version": VERSION, "kind": "sm_input", "process": process, "unit": v.get("unit") or "",
        "parametrisation": {"form": "constant"}, "parameters": {"value": par},
        "alternatives": [{"id": f"{a}@{VERSION}", "why": w} for a, w in alternatives],
        "validation": [], "citations": [citation("value", part, key, i)], "notes": notes,
    }


def build_sm_inputs():
    R = ("pdgrev", "PDG2026CKM")
    fit = "PDG 2026 CKM unitarity fit, Eq. (12.27); the default for every |V_ij|."
    asym = ("The fit quotes an asymmetric error ({p}, {m}); the record carries the larger, {e}, as a symmetric "
            "one-sigma error.")
    recs = [
        sm_input("ckm-vud", "|V_ud|", *R, 8, [("ckm-vud-beta", "superallowed beta decays alone, Eq. (12.7)")], fit),
        sm_input("ckm-vud-beta", "|V_ud|", *R, 0, [("ckm-vud", "the unitarity fit, the default")],
                 "Individual determination from superallowed 0+ -> 0+ nuclear beta decays; independent of "
                 "meson decays."),
        sm_input("ckm-vus", "|V_us|", *R, 9, [("ckm-vus-average", "the review's average, Eq. (12.8)")], fit),
        sm_input("ckm-vus-average", "|V_us|", *R, 1, [("ckm-vus", "the unitarity fit, the default")],
                 "Average of the K_l3 and K_l2/pi_l2 determinations, Eq. (12.8)."),
        sm_input("ckm-vcd", "|V_cd|", *R, 11, [("ckm-vcd-average", "the review's average, Eq. (12.9)")], fit),
        sm_input("ckm-vcd-average", "|V_cd|", *R, 2, [("ckm-vcd", "the unitarity fit, the default")],
                 "Average of the review's determinations, Eq. (12.9)."),
        sm_input("ckm-vcs", "|V_cs|", *R, 12, [("ckm-vcs-average", "the review's average, Eq. (12.10)")], fit),
        sm_input("ckm-vcs-average", "|V_cs|", *R, 3, [("ckm-vcs", "the unitarity fit, the default")],
                 "Average of the review's determinations, Eq. (12.10)."),
        sm_input("ckm-vcb", "|V_cb|", *R, 13,
                 [("ckm-vcb-inclusive", "inclusive B -> X_c l nu"), ("ckm-vcb-exclusive", "exclusive B -> D* l nu"),
                  ("ckm-vcb-average", "the review's average of both, Eq. (12.11)")],
                 fit + " " + asym.format(p="+0.00081", m="-0.00069", e="0.00081"), error=0.00081),
        sm_input("ckm-vcb-inclusive", "|V_cb|", *R, 4, [("ckm-vcb", "the unitarity fit, the default")],
                 "Inclusive determination; carries the inclusive-exclusive tension."),
        sm_input("ckm-vcb-exclusive", "|V_cb|", *R, 5, [("ckm-vcb", "the unitarity fit, the default")],
                 "Exclusive B -> D* l nu determination; extracted from the decays an exclusive form factor "
                 "would be validated against."),
        sm_input("ckm-vcb-average", "|V_cb|", *R, 6, [("ckm-vcb", "the unitarity fit, the default")],
                 "The review's average of inclusive and exclusive with a scaled error, Eq. (12.11)."),
        sm_input("ckm-vub", "|V_ub|", *R, 10, [("ckm-vub-average", "the review's average, Eq. (12.12)")],
                 fit + " " + asym.format(p="+0.000088", m="-0.000083", e="0.000088"), error=0.000088),
        sm_input("ckm-vub-average", "|V_ub|", *R, 7, [("ckm-vub", "the unitarity fit, the default")],
                 "The review's average of inclusive and exclusive, Eq. (12.12)."),
        sm_input("g-fermi", "G_F/(hbar c)^3", "pdgrev", "PDG2026Constants", 0, [],
                 "PDG 2026 Physical Constants. Unit GeV^-2."),
        sm_input("s-ew", "S_EW, short-distance electroweak correction to semileptonic and leptonic rates",
                 "other", "Cirigliano2012-RMP", 0, [],
                 "As written by Cirigliano et al. 2012, Eq. (SEW), for leptonic decays of pseudoscalars. "
                 "FlaviaNet 2010 uses 1.0232(3) for K_l3; the two are not reconciled in any source read."),
    ]
    for r in recs:
        if r["id"] == "g-fermi":
            r["unit"] = "GeV^-2"
    return recs


# ------------------------------------------------------------------ masses and lifetimes

MESONS = {  # key in pdg_masses.json: (mass index, lifetime index or None) in the pdg part
    "piplus": (0, 1), "kplus": (2, 3), "k0": (22, None), "k0l": (None, 23), "k0s": (None, 24),
    "dplus": (4, 5), "d0": (6, 7), "dsplus": (8, 9), "bplus": (10, 11), "b0": (12, 13), "bs0": (14, 15),
    "bcplus": (16, 17), "tau": (18, 19), "dstarplus": (26, None), "dstar0": (27, None),
    "dsstarplus": (28, None), "kstarplus": (29, None), "kstarplus-tau": (30, None), "kstar0": (31, None),
    "rhoplus": (33, None),
}


def parse_value_text(t):
    """'139.57039+-0.00018', '1637+-4E-15', '1776.93+-0.09' or '1.27+0.04-0.03': value, error (larger side)."""
    t = t.replace(" ", "")
    exp = 0
    m = re.search(r"E([+-]?\d+)$", t)
    if m:
        exp, t = int(m.group(1)), t[: m.start()]
    t = t.strip("()")
    m = re.fullmatch(r"([-\d.]+)\+-([\d.]+)", t)
    if m:
        return float(m.group(1)) * 10 ** exp, float(m.group(2)) * 10 ** exp
    m = re.fullmatch(r"([-\d.]+)\+([\d.]+)-([\d.]+)", t)
    if m:
        return float(m.group(1)) * 10 ** exp, max(float(m.group(2)), float(m.group(3))) * 10 ** exp
    raise ValueError(f"cannot parse value_text {t!r}")


def sig(x, n=12):
    """x to n significant digits, without the noise of a unit conversion."""
    return float(f"{x:.{n}g}")


def build_masses():
    data = json.loads(MASSES.read_text())
    cites = {c["id"]: c for c in data["citations"]}
    to_gev = {"MeV": 1e-3, "GeV": 1.0}
    for key, (mi, ti) in MESONS.items():
        entry = {"cite": []}
        for i, kind in ((mi, "mass"), (ti, "lifetime")):
            if i is None:
                continue
            v = value("pdg", "PDG2026", i)
            pid = re.search(r"pdgid (\S+)", v["locator"]["value"]).group(1)
            cid = f"pdg-{pid}" + ("-1" if "pdg_values[1]" in v["locator"]["value"] else "")
            c = citation(cid, "pdg", "PDG2026", i)
            c["file"] = v["file"]                                   # pdg_masses.json sits in data/hadrons/
            c["locator"] = f"pdgid {pid}, {v.get('pdg_description', v['quantity'])}, {v.get('pdg_type', '')}".rstrip(", ")
            if cid in cites and cites[cid] != c:
                raise ValueError(f"{cid} already cited differently")
            cites[cid] = c
            entry["cite"].append(cid)
            x, e = parse_value_text(v["value_text"])
            if kind == "mass":
                f = to_gev[v["unit"]]
                entry.update(mass_gev=sig(x * f), mass_error_gev=sig(e * f))
            else:
                entry.update(lifetime_s=sig(x), lifetime_error_s=sig(e), width_gev=sig(HBAR_GEV_S / x),
                             width_error_gev=sig(HBAR_GEV_S / x * e / x),
                             width_rationale=f"Gamma = hbar / tau with hbar = {HBAR_GEV_S} GeV s (exact in the "
                                             f"2019 SI); tau from PDG {pid}")
        if key in data["values"] and data["values"][key] != entry:
            raise ValueError(f"pdg_masses.json already has {key} with other values")
        data["values"][key] = entry
    data["citations"] = list(cites.values())
    MASSES.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")


# ------------------------------------------------------------------ semileptonic form factors

FF_DEF_TEX = (r"\langle P'(k)|\bar q'\gamma^\mu q|P(p)\rangle = f_+(q^2)\left[(p+k)^\mu - "
              r"\frac{m_P^2-m_{P'}^2}{q^2}q^\mu\right] + f_0(q^2)\frac{m_P^2-m_{P'}^2}{q^2}q^\mu,\ q = p-k")


def flag_coeffs(ixs, names):
    """FLAG coefficient values {name: (value, error, citation id)} from flag.json indices."""
    out = {}
    for i, n in zip(ixs, names):
        v = value("flag", "FLAG2024", i)
        out[n] = (v["value"], v["error"], f"coeff-{n.replace('^', '').replace('_', '')}")
    return out


def matrix(part, key, i, keep):
    """The correlation matrix of a value, restricted to the named parameters, in their order."""
    v = value(part, key, i)
    idx = [v["names"].index(k) for k in keep]
    return [[v["matrix"][a][b] for b in idx] for a in idx]


def ff_record(rid, process, parent_daughter, conventions, components, corr_names, corr, cites, notes,
              variable_max, validation=(), alternatives=()):
    return {
        "format": FORMAT, "id": rid, "version": VERSION, "kind": "meson_meson_ff", "process": process,
        "variable": {"name": "q2", "unit": "GeV^2", "min": 0.0, "max": variable_max, "outside": "refuse",
                     "domain_rationale": f"the physical region of {parent_daughter} with the fit's own masses, "
                                         "0 <= q^2 <= (m_P - m_P')^2"},
        "definition": {"tex": FF_DEF_TEX, "conventions": conventions, "cite": "definition"},
        "components": components,
        "correlations": {"names": corr_names, "matrix": corr},
        "alternatives": [{"id": f"{a}@{VERSION}", "why": w} for a, w in alternatives],
        "validation": list(validation),
        "citations": cites,
        "notes": notes,
    }


def series(form, coeffs, settings, cite_of, derived=None):
    """A component block: coefficients a_0.. with their errors and citations, and an optional derived one."""
    params = {}
    for k, (val, err, cid) in enumerate(coeffs):
        params[f"a_{k}"] = {"value": val, "error": err, "cite": cid}
    if derived:
        params[f"a_{len(coeffs)}"] = derived
    return {"parametrisation": dict(form=form, **settings), "parameters": params}


def flag_bcl(rid, process, pd, conv, ixs_plus, ixs_zero, mat_ix, conv_ixs, m_heavy, m_light, t_plus, t_minus,
             t0, pole_plus, pole_zero, derived_index, notes, validation=()):
    """A FLAG BCL fit: f_+ in the constrained BCL form (bcl), f_0 a plain series (z_expansion) whose
    last coefficient is fixed by f_+(0) = f_0(0)."""
    cp = [(value("flag", "FLAG2024", i)["value"], value("flag", "FLAG2024", i)["error"], f"coeff-plus-{k}")
          for k, i in enumerate(ixs_plus)]
    c0 = [(value("flag", "FLAG2024", i)["value"], value("flag", "FLAG2024", i)["error"], f"coeff-zero-{k}")
          for k, i in enumerate(ixs_zero)]
    cites = [citation(f"coeff-plus-{k}", "flag", "FLAG2024", i) for k, i in enumerate(ixs_plus)]
    cites += [citation(f"coeff-zero-{k}", "flag", "FLAG2024", i) for k, i in enumerate(ixs_zero)]
    cites.append(citation("correlations", "flag", "FLAG2024", mat_ix))
    cites.append(citation("definition", "flag", "FLAG2024", 25))
    for k, i in enumerate(conv_ixs):
        cites.append(citation(f"setup-{k}", "flag", "FLAG2024", i))
    setup = [f"setup-{k}" for k in range(len(conv_ixs))]
    zs = {"t_cut": t_plus, "t0": t0}
    plus = series("bcl", cp, dict(zs, **({"pole_mass": pole_plus} if pole_plus else {})), None)
    zero = series("z_expansion", c0, dict(zs, **({"pole_mass": pole_zero} if pole_zero else {})), None,
                  derived={"derived": {"equal_at": {"component": "f_plus", "x": 0.0}}, "cite": setup})
    v = value("flag", "FLAG2024", mat_ix)
    qualified = []
    for n in v["names"]:
        k, side = re.match(r"a_(\d+)\^(\+|0)", n).groups()
        qualified.append(f"{'f_plus' if side == '+' else 'f_zero'}.a_{k}")
    corr = v["matrix"]
    for comp, block in (("f_plus", plus), ("f_zero", zero)):
        for k, par in block["parameters"].items():
            if "derived" in par:
                continue
            assert f"{comp}.{k}" in qualified, (rid, comp, k)
    rec = ff_record(rid, process, pd, conv, {"f_plus": plus, "f_zero": zero}, qualified, corr, cites, notes,
                    variable_max=t_minus, validation=validation)
    rec["notes"] = notes + (f" Kinematic inputs (FLAG App. B.3): m = {m_heavy} and {m_light} GeV, "
                            f"t_+ = {t_plus:.6g} GeV^2, t_- = {t_minus:.6g} GeV^2, t_0 = {t0:.6g} GeV^2"
                            + (f", f_+ pole {pole_plus} GeV" if pole_plus else ", no f_+ pole")
                            + (f", f_0 pole {pole_zero} GeV." if pole_zero else ", no f_0 pole."))
    return rec


def t_opt(t_plus, t_minus):
    return t_plus - (t_plus * (t_plus - t_minus)) ** 0.5


def ff_check(quantity, pdg_index, tolerance, kind, inputs):
    entry, cite = pdg_br_check(quantity, pdg_index, tolerance, kind, inputs)
    entry["test"] = "tools/hadrons/tests/test_weak_records.py::test_ff_validation"
    return entry, cite


def build_form_factors():
    recs = []
    # D -> K, FLAG Tab. 30 (Nf = 2+1+1), App. B.3.1
    mD, mK = 1.87265, 0.495644
    tp, tm = (mD + mK) ** 2, (mD - mK) ** 2
    rec = flag_bcl("dk-ff", "D -> K (c -> s vector current)", "D -> K",
                   "FLAG normalisation; for D0 -> K- l+ nu (the isospin factor of D+ -> Kbar0 is 1). "
                   "f_+(0) = f_0(0).", [33, 34, 35, 36], [37, 38, 39], 40, [30, 32], mD, mK, tp, tm,
                   t_opt(tp, tm), 2.1122, 2.317, 3,
                   "FLAG 2024 fit to ETM 17D, HPQCD 21 and FNAL/MILC 22 (Nf = 2+1+1), N+ = N0 = 4; FLAG rescaled "
                   "the errors by about 1.55.")
    recs.append(with_checks(rec, [
        ff_check("BR(D0 -> K- e+ nu_e)", 51, 0.05, "consistency",
                 "the record's f_+, |V_cs| (CKM unitarity fit, which includes the D -> K l nu determinations among "
                 "its inputs), tau_D0, S_EW; tree level times S_EW")]))
    # B -> pi, FLAG Tab. 38 (Nf = 2+1), App. B.3.2
    mB, mpi = 5.27934, 0.1349768
    tp, tm = (mB + mpi) ** 2, (mB - mpi) ** 2
    t0 = (mB + mpi) * (mB ** 0.5 - mpi ** 0.5) ** 2
    rec = flag_bcl("bpi-ff", "B -> pi (b -> u vector current)", "B -> pi",
                   "FLAG normalisation; for a neutral B to a charged pion (the isospin factor of B+ -> pi0 is "
                   "1/sqrt(2)). f_+(0) = f_0(0).", [51, 52, 53], [54, 55], 56, [49, 50, 43], mB, mpi, tp, tm, t0,
                   5.32471, None, 2,
                   "FLAG 2024 fit (Nf = 2+1) to FNAL/MILC 15, RBC/UKQCD 15 and JLQCD 22, N+ = N0 = 3; errors "
                   "rescaled by 1.9. App. B.3.2 prints t_0 = (m_B + m_pi)(sqrt(m_B) - sqrt(m_pi)) without the "
                   "square of Eq. (522); that expression is not a squared mass, so the record uses Eq. (522).")
    recs.append(with_checks(rec, [
        ff_check("BR(B0 -> pi- l+ nu_l)", 56, 0.20, "consistency",
                 "the record's f_+, |V_ub| (CKM unitarity fit, whose |V_ub| input uses this decay), tau_B0, "
                 "S_EW; tree level times S_EW")]))
    # B_s -> K, FLAG Tab. 40 (Nf = 2+1), App. B.3.3
    mB, mBs, mK, mpi = 5.27931, 5.36688, 0.493677, 0.1349766
    tp, tm = (mB + mpi) ** 2, (mBs - mK) ** 2
    rec = flag_bcl("bsk-ff", "B_s -> K (b -> u vector current)", "B_s -> K",
                   "FLAG normalisation; for B_s -> K- l+ nu. f_+(0) = f_0(0).", [59, 60, 61, 62], [63, 64, 65], 66,
                   [57, 58], mBs, mK, tp, tm, t_opt(tp, tm), 5.3251, 5.68, 3,
                   "FLAG 2024 fit (Nf = 2+1) to HPQCD 14, RBC/UKQCD 15 and FNAL/MILC 19, N+ = N0 = 4; errors "
                   "rescaled by 1.95; FLAG notes a significant tension in f_0 between collaborations. t_+ is "
                   "(m_B + m_pi)^2, the B pi threshold, as FLAG defines it. The B* pole is 5.3251 GeV in App. "
                   "B.3.3 and 5.32465 GeV in Sec. 8.3.3; the record uses the appendix, as FLAG asks.")
    recs.append(rec)
    # B -> D, FLAG Tab. 45 (Nf = 2+1), App. B.3.5
    mB, mD = 5.27931, (1.86483 + 1.86965) / 2
    tp, tm = (mB + mD) ** 2, (mB - mD) ** 2
    t0 = (mB + mD) * (mB ** 0.5 - mD ** 0.5) ** 2
    rec = flag_bcl("bd-ff", "B -> D (b -> c vector current)", "B -> D",
                   "FLAG normalisation; for B0 -> D- l+ nu. f_+(0) = f_0(0).", [70, 71, 72], [73, 74], 75,
                   [67, 68, 69], mB, mD, tp, tm, t0, None, None, 2,
                   "FLAG 2024 fit (Nf = 2+1) to FNAL/MILC 15C and HPQCD 15, N+ = N0 = 3, with the pole factors set "
                   "to 1. App. B.3.5 prints t_0 without the square of the main text's (M_B0 + M_D)(sqrt(M_B0) - "
                   "sqrt(M_D))^2 ~ 6.19 GeV^2; the record uses the squared form with the appendix masses.")
    recs.append(with_checks(rec, [
        ff_check("BR(B0 -> D- l+ nu_l)", 54, 0.12, "consistency",
                 "the record's f_+, |V_cb| from exclusive B -> D* l nu (PDG review; a different channel), tau_B0, "
                 "S_EW; tree level times S_EW. With the unitarity-fit |V_cb| = 0.04189 the prediction is about 16% "
                 "above the measurement, which is the inclusive-exclusive |V_cb| tension")]))
    # B_s -> D_s, HPQCD 19 as reproduced in FLAG Tab. 46 (Nf = 2+1+1)
    mBs, mDs = 5.3669, 1.9683
    tp, tm = (mBs + mDs) ** 2, (mBs - mDs) ** 2
    cz = [(value("flag", "FLAG2024", i)["value"], value("flag", "FLAG2024", i)["error"], f"coeff-zero-{k}")
          for k, i in enumerate([77, 78, 79])]
    cpl = [(value("flag", "FLAG2024", i)["value"], value("flag", "FLAG2024", i)["error"], f"coeff-plus-{k}")
           for k, i in enumerate([80, 81, 82])]
    plus = series("bcl", cpl, {"t_cut": tp, "t0": 0.0, "pole_mass": 6.329}, None)
    zero = {"parametrisation": {"form": "z_expansion", "t_cut": tp, "t0": 0.0, "pole_mass": 6.704},
            "parameters": {"a_0": {"derived": {"equal_at": {"component": "f_plus", "x": 0.0}},
                                   "cite": ["hpqcd-constraint"]},
                           "a_1": {"value": cz[1][0], "error": cz[1][1], "cite": "coeff-zero-1"},
                           "a_2": {"value": cz[2][0], "error": cz[2][1], "cite": "coeff-zero-2"}}}
    keep = ["a_1^0", "a_2^0", "a_0^+", "a_1^+", "a_2^+"]
    cites = [citation(f"coeff-zero-{k}", "flag", "FLAG2024", i) for k, i in ((1, 78), (2, 79))]
    cites += [citation(f"coeff-plus-{k}", "flag", "FLAG2024", i) for k, i in enumerate([80, 81, 82])]
    cites += [citation("correlations", "flag", "FLAG2024", 83), citation("setup-flag", "flag", "FLAG2024", 76),
              citation("hpqcd-form", "other", "HPQCD-McLean2019", 1),
              citation("hpqcd-constraint", "other", "HPQCD-McLean2019", 3),
              citation("definition", "other", "HPQCD-McLean2019", 0)]
    recs.append(ff_record(
        "bsds-ff", "B_s -> D_s (b -> c vector current)", "B_s -> D_s",
        "HPQCD 2019 normalisation, the same decomposition as FLAG; for B_s -> D_s- l+ nu. f_+(0) = f_0(0).",
        {"f_plus": plus, "f_zero": zero},
        ["f_zero.a_1", "f_zero.a_2", "f_plus.a_0", "f_plus.a_1", "f_plus.a_2"],
        matrix("flag", "FLAG2024", 83, keep), cites,
        "HPQCD 2019 (Nf = 2+1+1) as reproduced in FLAG 2024 Tab. 46. The fit imposes a_0^0 = a_0^+ (t_0 = 0, "
        "so z(0) = 0 and f_0(0) = a_0^0, f_+(0) = a_0^+), so a_0^0 is derived here and its row, identical to that "
        f"of a_0^+ in Tab. 46, is left out of the correlations. t_+ = (5.3669 + 1.9683)^2 = {tp:.6g} GeV^2 "
        "(HPQCD's PDG 2018 masses); poles M_Bc* = 6.329 GeV (f_+) and M_Bc0 = 6.704 GeV (f_0).",
        variable_max=tm))
    # K -> pi, FLAG f_+(0) (Nf = 2+1+1) with the dispersive shape (FlaviaNet 2010 averages, BOPS 2009 G and H)
    f0v = value("flag", "FLAG2024", 2)
    lam, lnc = value("other", "FlaviaNet2010", 8), value("other", "FlaviaNet2010", 9)
    com = value("other", "FlaviaNet2010", 11)
    assert "0.30}{-3}" in com["quote"] and "0.0040" in com["quote"], "the common errors are not those quoted"
    s_lam = ((lam["error"] * 1e-3) ** 2 + 0.30e-3 ** 2) ** 0.5
    s_lnc = (lnc["error"] ** 2 + 0.0040 ** 2) ** 0.5
    rho = value("other", "FlaviaNet2010", 10)["matrix"][0][1]
    rho_total = rho * (lam["error"] * 1e-3) * lnc["error"] / (s_lam * s_lnc)
    bops = {n: value("other", "BOPS2009", i) for n, i in (("d", 5), ("D", 6), ("k", 7), ("H_1", 9), ("H_2", 10))}
    scale = {"H_1": 1e-3, "H_2": 1e-4}
    mK, mpi = 0.493677, 0.1349768
    settings = {"form": "kl3_dispersive", "m_K": mK, "m_pi": mpi}
    rep = ("common dispersive-representation uncertainty of FlaviaNet 2010 (0.30e-3 on Lambda_+, 0.0040 on ln C) "
           "added in quadrature to the average's error")
    plus = {"parametrisation": dict(settings, part="plus"), "parameters": {
        "norm": {"value": f0v["value"], "error": f0v["error"], "cite": "fplus0"},
        "Lambda_plus": {"value": lam["value"] * 1e-3, "error": round(s_lam, 8), "cite": ["lambda", "common"],
                        "note": "25.66(41) x 1e-3 as quoted, with the " + rep},
        "H_1": {"value": bops["H_1"]["value"] * scale["H_1"], "error": 0.0, "cite": "h1",
                "note": "the uncertainty of the polynomial representation is in the common error of Lambda_+"},
        "H_2": {"value": bops["H_2"]["value"] * scale["H_2"], "error": 0.0, "cite": "h2",
                "note": "as for H_1"}}}
    zero = {"parametrisation": dict(settings, part="zero"), "parameters": {
        "norm": {"derived": {"equal_at": {"component": "f_plus", "x": 0.0}}, "cite": "definition",
                 "note": "f_0(0) = f_+(0)"},
        "lnC": {"value": lnc["value"], "error": round(s_lnc, 8), "cite": ["lnc", "common"],
                "note": "0.2004(91) as quoted, with the " + rep},
        "d": {"value": bops["d"]["value"], "error": 0.0, "cite": "g-d", "note": "in the common error of ln C"},
        "D": {"value": bops["D"]["value"], "error": 0.0, "cite": "g-D", "note": "in the common error of ln C"},
        "k": {"value": bops["k"]["value"], "error": 0.0, "cite": "g-k", "note": "in the common error of ln C"}}}
    cites = [citation("fplus0", "flag", "FLAG2024", 2), citation("definition", "other", "FlaviaNet2010", 0),
             citation("lambda", "other", "FlaviaNet2010", 8), citation("lnc", "other", "FlaviaNet2010", 9),
             citation("rho", "other", "FlaviaNet2010", 10), citation("common", "other", "FlaviaNet2010", 11),
             citation("form-zero", "other", "FlaviaNet2010", 3), citation("form-plus", "other", "FlaviaNet2010", 4),
             citation("g-form", "other", "BOPS2009", 4), citation("h-form", "other", "BOPS2009", 8),
             citation("kinematics", "other", "BOPS2009", 1), citation("g-d", "other", "BOPS2009", 5),
             citation("g-D", "other", "BOPS2009", 6), citation("g-k", "other", "BOPS2009", 7),
             citation("h1", "other", "BOPS2009", 9), citation("h2", "other", "BOPS2009", 10),
             citation("flag-k0", "flag", "FLAG2024", 1)]
    rec = ff_record(
        "kpi-ff", "K -> pi (s -> u vector current)", "K -> pi",
        "FLAG and FlaviaNet normalisation: f_+(0) for K0 -> pi- l+ nu (FLAG Eq. (66)); K+ -> pi0 has the factor "
        "1/sqrt(2) and an isospin-breaking correction, which this record does not include. f_0(0) = f_+(0).",
        {"f_plus": plus, "f_zero": zero}, ["f_plus.Lambda_plus", "f_zero.lnC"],
        [[1.0, round(rho_total, 6)], [round(rho_total, 6), 1.0]], cites,
        "f_+(0) from FLAG 2024 (Nf = 2+1+1); the shape is the dispersive representation of Bernard, Oertel, "
        "Passemar and Stern with their polynomial G and H (BOPS Table 1 and Eq. for H_1, H_2) and the FlaviaNet "
        f"2010 averages of Lambda_+ and ln C. The correlation {rho} of the averages becomes {rho_total:.4f} once "
        "the common representation errors are added. As in BOPS, m_K = m_K+ and m_pi = m_pi0 in the kinematic "
        "variables; the Taylor parametrisation in other sources uses m_pi+-, a difference below the errors.",
        variable_max=(mK - mpi) ** 2)
    recs.append(with_checks(rec, [
        ff_check("BR(K0L -> pi+- e-+ nu_e)", 46, 0.03, "consistency",
                 "the record's f_+, |V_us| (the review's average, which uses K_l3), tau_KL, S_EW; tree level "
                 "times S_EW, without the long-distance correction delta_EM(K0 e3) = 0.495(110)% of FlaviaNet")]))
    return recs


def build_bdstar():
    """B -> D* in the BSZ form, from the GKvD 2018 ancillary file (LCSR and lattice). The charged-current
    form factors V, A0, A1, A12; A12's a_0 is fixed by A12(0) = (m_B^2 - m_V^2)/(8 m_B m_V) A0(0)."""
    rel = "sources/arxiv/1811.00983/anc/BDstar_LCSR-Lattice.json"
    f = H / rel
    text = f.read_text()
    sha_f = hashlib.sha256(f.read_bytes()).hexdigest()
    lit = value("other", "GKvD2018", 4)                      # the collection's entry for this file
    if lit["sha256"] != sha_f:
        raise ValueError("the GKvD ancillary file is not the one the collection recorded")
    data = json.loads(text)
    source = source_of("other", "GKvD2018", lit).replace("(TeX source)", "(ancillary file)")
    cites, comps, names = [], {}, []

    def block(section, ff):
        start = text.index(f'"{section}"')
        i = text.index(f'"{ff}": {{', start)
        return text[i: text.index("}", i) + 1]

    m = json.loads(MASSES.read_text())["values"]
    mB, mV = m["b0"]["mass_gev"], m["dstarplus"]["mass_gev"]
    tp, tm = (mB + mV) ** 2, (mB - mV) ** 2
    t0 = tp * (1 - (1 - tm / tp) ** 0.5)
    poles = {"V": 6.330, "A0": 6.275, "A1": 6.767, "A12": 6.767}
    factor = (mB * mB - mV * mV) / (8 * mB * mV)
    for ff in ("V", "A0", "A1", "A12"):
        for section in ("central", "uncertainty"):
            cites.append({"id": f"{section}-{ff}", "source": source,
                          "locator": f"anc/BDstar_LCSR-Lattice.json, {section}.{ff}", "quote": block(section, ff),
                          "file": "../../" + rel, "sha256": sha_f})
        params = {}
        for k in ("a0", "a1", "a2"):
            if k not in data["central"][ff]:
                continue
            params[f"a_{k[1]}"] = {"value": data["central"][ff][k], "error": data["uncertainty"][ff][k],
                                   "cite": [f"central-{ff}", f"uncertainty-{ff}"]}
            names.append((ff, k))
        if ff == "A12":
            params["a_0"] = {"derived": {"equal_at": {"component": "A0", "x": 0.0, "factor": round(factor, 10)}},
                             "cite": "identities",
                             "rationale": f"A12(0) = (m_B^2 - m_V^2)/(8 m_B m_V) A0(0) = {factor:.10f} A0(0) with "
                                          f"the PDG 2026 masses m_B0 = {mB} GeV and m_D*+ = {mV} GeV"}
        comps[ff] = {"parametrisation": {"form": "bsz", "t_cut": tp, "t0": t0, "pole_mass": poles[ff]},
                     "parameters": dict(sorted(params.items()))}
    corr = [[data["correlation"][f"{a}{c}"][f"{ka}{kc}"] for (c, kc) in names] for (a, ka) in names]
    corr = [[1.0 if i == j else round(x, 15) for j, x in enumerate(row)] for i, row in enumerate(corr)]
    corr = [[(corr[i][j] + corr[j][i]) / 2 for j in range(len(names))] for i in range(len(names))]
    cites.append({"id": "correlations", "source": source, "locator": "anc/BDstar_LCSR-Lattice.json, correlation",
                  "quote": '"correlation": {', "file": "../../" + rel, "sha256": sha_f})
    cites += [citation("definition", "other", "GKvD2018", 0), citation("identities", "other", "GKvD2018", 1),
              citation("form", "other", "GKvD2018", 2), citation("poles", "other", "GKvD2018", 3)]
    tex = (r"\langle V(k,\eta)|\bar c\gamma^\mu b|B(p)\rangle = \epsilon^{\mu\nu\rho\sigma}\eta^*_\nu p_\rho k_\sigma"
           r"\frac{2V(q^2)}{m_B+m_V};\ \text{the axial current with } A_0, A_1, A_2 \text{ as in GKvD 2018, and } "
           r"A_{12} = \frac{(m_B+m_V)^2(m_B^2-m_V^2-q^2)A_1 - \lambda A_2}{16 m_B m_V^2 (m_B+m_V)}")
    return {
        "format": FORMAT, "id": "bdstar-ff", "version": VERSION, "kind": "meson_meson_ff",
        "process": "B -> D* (b -> c vector and axial currents)",
        "variable": {"name": "q2", "unit": "GeV^2", "min": 0.0, "max": tm, "outside": "refuse",
                     "domain_rationale": "the physical region of B0 -> D*- l+ nu, 0 <= q^2 <= (m_B - m_D*)^2"},
        "definition": {"tex": tex, "conventions": "Gubernari, Kokulu, van Dyk 2018, Eqs. (BtoV:vector)-(BtoV:axial), "
                       "with epsilon_0123 = +1; for B -> D* l nu. The tensor form factors T1, T2, T23 of the file "
                       "are not included: a b -> c charged current does not use them.", "cite": "definition"},
        "components": comps,
        "correlations": {"names": [f"{a}.a_{k[1]}" for a, k in names], "matrix": corr},
        "alternatives": [],
        "validation": [],
        "citations": cites,
        "notes": ("GKvD 2018, fit to light-cone sum rules and lattice QCD (anc/BDstar_LCSR-Lattice.json; the "
                  "LCSR-only fit is anc/BDstar_LCSR.json). BSZ form, F = (1 - q^2/m_R^2)^-1 sum_k a_k (z - z(0))^k, "
                  f"with t_+- = (m_B +- m_D*)^2 and t_0 = t_+ (1 - sqrt(1 - t_-/t_+)) = {t0:.6g} GeV^2. The paper "
                  "does not state the B and D* masses in t_+-; the record uses the PDG 2026 masses of B0 and "
                  "D*(2010)+, which differ from any recent choice by less than 1 MeV. Poles (B_c column of the "
                  "paper's table): V 6.330, A0 6.275, A1 and A12 6.767 GeV. The correlation matrix is the file's, "
                  "restricted to these form factors and symmetrised at the 1e-15 level. The record is validated "
                  "against B -> D* l nu once the P -> V rate is in the bundle."),
    }


def main():
    recs = build_decay_constants() + build_sm_inputs() + build_form_factors() + [build_bdstar()]
    sys.path.insert(0, str(H.parents[1]))
    from tools.hadrons import records as rec
    for r in recs:
        # The record's directory must exist for its ../../sources paths to resolve.
        (OUT / f"{r['id']}@{r['version']}").mkdir(parents=True, exist_ok=True)
        problems = rec.check(r, OUT / f"{r['id']}@{r['version']}", require_sources=True)
        if problems:
            sys.exit(f"{r['id']}: {problems}")
    for r in recs:
        write(r)
    build_masses()
    print(f"{len(recs)} records; pdg_masses.json: {len(MESONS)} entries added")


if __name__ == "__main__":
    main()
