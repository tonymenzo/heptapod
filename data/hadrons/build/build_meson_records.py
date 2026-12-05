"""Write the meson transition-form-factor and PDG branching-fraction records.

Run: python -I build_records.py <repo> <scratch>
Every quote is checked against the saved source before the record is written.
"""
import hashlib
import json
import math
import re
import shutil
import sys
from pathlib import Path

REPO = Path(sys.argv[1])
SCR = Path(sys.argv[2])
PDG_DIR = SCR / "pdg"
ARX = SCR / "arxiv"
OUT = REPO / "data" / "hadrons" / "records"
VERSION = "1.0.0"
TEST = "tools/hadrons/tests/test_meson_records.py::test_validation"

PDG_SOURCE = ("ParticleDataGroup:2026mpi, PDG API edition 2026 (https://pdgapi.lbl.gov/summaries/{pid}, "
              "data release 2026-05-30, CC BY 4.0), Int. J. Mod. Phys. A 41 (2026) 2630011")

ARXIV = {
    "1410.4691": ("TFF_v2.tex", "Hoferichter:2014vra, arXiv:1410.4691 (TeX source), Eur. Phys. J. C 74 (2014) 3180"),
    "1612.08162": ("Pi0DalitzPaper.tex", "NA62:2016zfg, arXiv:1612.08162 (TeX source), Phys. Lett. B 768 (2017) 38"),
    "1609.04503": ("omega_eta_tff_a2_v8.tex", "Adlarson:2016hpp, arXiv:1609.04503 (TeX source), Phys. Rev. C 95 (2017) 035208"),
    "1608.07898": ("na60_pA2004_form-factors.tex", "NA60:2016nad, arXiv:1608.07898 (TeX source), Phys. Lett. B 757 (2016) 437"),
    "2506.08576": ("main.tex", "BESIII:2025ivm, arXiv:2506.08576 (TeX source), Phys. Rev. D 112 (2025) 052007"),
    "2401.09136": ("main.tex", "BESIII:2024pxo, arXiv:2401.09136 (TeX source), Phys. Rev. D 109 (2024) 072001"),
    "2202.05846": ("etapipigamma_v3.tex", "Holz:2022hwz, arXiv:2202.05846v3 (TeX source), Eur. Phys. J. C 82 (2022) 434"),
    "1601.06565": ("phip0ee_v2.tex", "KLOE-2:2016pnx, arXiv:1601.06565 (TeX source), Phys. Lett. B 757 (2016) 362"),
}


def norm_ws(s):
    return re.sub(r"\s+", " ", s).strip()


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


class Builder:
    def __init__(self, rid):
        self.rid = rid
        self.dir = OUT / f"{rid}@{VERSION}"
        self.cites = []
        self.files = {}

    def _copy(self, src, rel):
        dst = self.dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        return dst

    def pdg(self, pid, sub=None):
        """Cite pdgid `pid` from the particle summary file `sub` (e.g. S009)."""
        part = sub or re.match(r"[SM]\d{3}", pid).group(0)
        src = PDG_DIR / f"{part}.json"
        rel = f"sources/pdg/{part}.json"
        dst = self._copy(src, rel)
        raw = src.read_text()
        start = raw.index(f'"pdgid": "{pid}"')
        m = re.compile(r'"value_text":\s*"[^"]*"').search(raw, start)
        quote = norm_ws(raw[start:m.end()])
        block = json.loads(raw)
        entry = None
        for grp in block["summaries"].values():
            for e in grp:
                if e["pdgid"] == pid:
                    entry = e
        assert entry, pid
        cid = f"pdg-{pid}"
        if cid not in {c["id"] for c in self.cites}:
            self.cites.append({"id": cid, "source": PDG_SOURCE.format(pid=part),
                               "locator": f"pdgid {pid}, '{entry['description']}', {entry['pdg_values'][0].get('type')} "
                                          f"(value_text read from the summary JSON)",
                               "quote": quote, "file": rel, "sha256": sha(dst)})
        return cid, entry["pdg_values"][0]

    def arxiv(self, cid, aid, locator, quote):
        fname, source = ARXIV[aid]
        src = ARX / aid / "x" / fname
        rel = f"sources/arxiv/{aid}/{fname}"
        dst = self._copy(src, rel)
        assert norm_ws(quote) in norm_ws(src.read_text(errors="replace")), (cid, quote)
        self.cites.append({"id": cid, "source": source, "locator": locator, "quote": quote,
                           "file": rel, "sha256": sha(dst)})
        return cid

    def write(self, data):
        data = {"format": "heptapod-hadronic/1", "id": self.rid, "version": VERSION, **data,
                "citations": self.cites}
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "entry.json").write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def parse_text(t):
    """value, error+, error- from a PDG value_text."""
    m = re.fullmatch(r"\(?([-0-9.]+)(?:\+-([0-9.]+)|\+([0-9.]+)-([0-9.]+))\)?(?:E([-+]?\d+))?", t.replace(" ", ""))
    assert m, t
    scale = 10.0 ** int(m.group(5)) if m.group(5) else 1.0
    v = float(m.group(1)) * scale
    if m.group(2):
        e = float(m.group(2)) * scale
        return v, e, e
    return v, float(m.group(3)) * scale, float(m.group(4)) * scale


def r(x, n=12):
    return float(f"{x:.{n}g}")


# --------------------------------------------------------------------- PDG BR records

BRS = [
    ("pdg-pi0-gammagamma", "S009.1", "pi0 -> gamma gamma"),
    ("pdg-eta-gammagamma", "S014.1", "eta -> gamma gamma"),
    ("pdg-etaprime-gammagamma", "M002.6", "eta'(958) -> gamma gamma"),
    ("pdg-pi0-gammaee", "S009.2", "pi0 -> gamma e+ e-"),
    ("pdg-eta-gammaee", "S014.8", "eta -> gamma e+ e-"),
    ("pdg-eta-gammamumu", "S014.13", "eta -> gamma mu+ mu-"),
    ("pdg-etaprime-gammaee", "M002.28", "eta'(958) -> gamma e+ e-"),
    ("pdg-etaprime-gammamumu", "M002.20", "eta'(958) -> gamma mu+ mu-"),
    ("pdg-rho-ee", "M009.4", "rho(770)0 -> e+ e-"),
    ("pdg-omega-ee", "M001.7", "omega(782) -> e+ e-"),
    ("pdg-phi-ee", "M004.5", "phi(1020) -> e+ e-"),
    ("pdg-jpsi-ee", "M070.1", "J/psi(1S) -> e+ e-"),
    ("pdg-psi2s-ee", "M071.1", "psi(2S) -> e+ e-"),
    ("pdg-upsilon1s-ee", "M049.2", "Upsilon(1S) -> e+ e-"),
    ("pdg-omega-pi0gamma", "M001.3", "omega(782) -> pi0 gamma"),
    ("pdg-omega-pi0ee", "M001.14", "omega(782) -> pi0 e+ e-"),
    ("pdg-omega-pi0mumu", "M001.11", "omega(782) -> pi0 mu+ mu-"),
    ("pdg-phi-pi0gamma", "M004.7", "phi(1020) -> pi0 gamma"),
    ("pdg-phi-pi0ee", "M004.21", "phi(1020) -> pi0 e+ e-"),
]
# the particle summaries that carry the masses and widths (pdg_masses.json cites them here)
EXTRA_FILES = {"pdg-pi0-gammaee": ["S003"], "pdg-eta-gammamumu": ["S004"]}


def build_brs():
    for rid, pid, proc in BRS:
        b = Builder(rid)
        cid, pv = b.pdg(pid)
        v, ep, en = parse_text(pv["value_text"])
        par = {"value": r(v), "error": r(max(ep, en)), "cite": cid}
        notes = ("PDG 2026 value as quoted (value_text, rounded as the PDG quotes it); the unrounded fit value "
                 f"in the saved summary is {pv['value']}. The total width that converts it to a partial width is in "
                 "data/hadrons/pdg_masses.json.")
        if ep != en:
            par.update(error_positive=r(ep), error_negative=r(en))
            notes += (f" The PDG uncertainty is asymmetric (+{r(ep)} -{r(en)}); error is the larger side, "
                      "as records carry one symmetric sigma.")
        for extra in EXTRA_FILES.get(rid, []):
            b._copy(PDG_DIR / f"{extra}.json", f"sources/pdg/{extra}.json")
        b.write({"kind": "branching_fraction", "process": proc,
                 "parametrisation": {"form": "constant"},
                 "parameters": {"value": par},
                 "alternatives": [], "validation": [],
                 "notes": notes})


# --------------------------------------------------------------------- PDG masses

MASSES = [  # key, mass pdgid, width pdgid (or lifetime), particle file
    ("pi0", "S009M", "S009T", "pdg-pi0-gammagamma"),
    ("eta", "S014M", "S014W", "pdg-eta-gammagamma"),
    ("etaprime", "M002M", "M002W", "pdg-etaprime-gammagamma"),
    ("rho0", "M009M0", "M009W0", "pdg-rho-ee"),
    ("omega", "M001M", "M001W", "pdg-omega-ee"),
    ("phi", "M004M", "M004W", "pdg-phi-ee"),
    ("jpsi", "M070M", "M070W", "pdg-jpsi-ee"),
    ("psi2s", "M071M", "M071W", "pdg-psi2s-ee"),
    ("upsilon1s", "M049M", "M049W", "pdg-upsilon1s-ee"),
    ("e", "S003M", None, "pdg-pi0-gammaee"),
    ("mu", "S004M", None, "pdg-eta-gammamumu"),
]
UNIT = {"MeV": 1e-3, "keV": 1e-6, "GeV": 1.0, "eV": 1e-9}
HBAR_GEV_S = 6.582119569e-25          # exact in the 2019 SI (h and e fixed)


def build_masses():
    values, cites = {}, []
    for key, mid, wid, rid in MASSES:
        part = re.match(r"[SM]\d{3}", mid).group(0)
        rel = f"records/{rid}@{VERSION}/sources/pdg/{part}.json"
        f = REPO / "data" / "hadrons" / rel
        assert f.is_file(), f
        raw = f.read_text()
        block = json.loads(raw)
        props = {p["pdgid"]: p for p in block["summaries"]["properties"]}
        out = {}
        for pid, kind in ((mid, "mass"), (wid, "width")):
            if pid is None:
                continue
            pv = props[pid]["pdg_values"][0]
            v, ep, en = parse_text(pv["value_text"])
            start = raw.index(f'"pdgid": "{pid}"')
            m = re.compile(r'"unit":\s*"[^"]*"').search(raw, start)
            quote = norm_ws(raw[start:m.end()])
            cid = f"pdg-{pid}"
            cites.append({"id": cid, "source": PDG_SOURCE.format(pid=part),
                          "locator": f"pdgid {pid}, '{props[pid]['description']}', {pv.get('type')}",
                          "quote": quote, "file": rel, "sha256": sha(f)})
            if pid.endswith("T"):                       # pi0: mean life -> width
                out["lifetime_s"], out["lifetime_error_s"] = r(v), r(ep)
                out["width_gev"] = r(HBAR_GEV_S / v, 6)
                out["width_error_gev"] = r(HBAR_GEV_S / v * ep / v, 3)
                out["width_rationale"] = ("Gamma = hbar / tau with hbar = 6.582119569e-25 GeV s (exact in the "
                                          "2019 SI); tau from PDG S009T")
            else:
                s = UNIT[pv["unit"]]
                out[f"{kind}_gev"], out[f"{kind}_error_gev"] = r(v * s), r(max(ep, en) * s)
            out.setdefault("cite", []).append(cid)
        if key == "rho0":
            out["note"] = "neutral rho(770) mass and width from e+ e- (PDG M009M0, M009W0)"
        values[key] = out
    data = {"edition": "PDG 2026 (API edition 2026, data release 2026-05-30, CC BY 4.0)",
            "about": ("Masses and total widths (GeV) of the mesons used by the meson transition-form-factor and "
                      "branching-fraction records, and the lepton masses for the Kroll-Wada kinematics. Values are "
                      "the PDG value_text as quoted; each cite names a citation below, whose file is relative to "
                      "data/hadrons/ and is the PDG summary saved with a branching-fraction record."),
            "values": values, "citations": cites}
    (REPO / "data" / "hadrons" / "pdg_masses.json").write_text(json.dumps(data, indent=2) + "\n")
    return values


# --------------------------------------------------------------------- TFF records

def up(x, n=9):
    """x rounded up at n significant digits, so the domain contains the exact endpoint."""
    y = float(f"{x:.{n}g}")
    step = 10.0 ** (math.floor(math.log10(abs(x))) - n + 1)
    while y < x:
        y = float(f"{y + step:.{n}g}")
    return y


def domain(qmax, note):
    return {"name": "q2", "unit": "GeV^2", "min": 0.0, "max": up(qmax), "outside": "refuse", "domain_rationale": note}


def ps_dalitz(parent, lepton, bgg_rid, meas_cid, meas_pv, tol, why):
    v, ep, en = parse_text(meas_pv["value_text"])
    return {"quantity": f"BR({parent} -> gamma {lepton}+ {lepton}-)", "value": r(v), "error": r(max(ep, en)),
            "tolerance": tol, "tolerance_rationale": why, "cite": meas_cid, "test": TEST,
            "computation": {"kind": "pseudoscalar_dalitz", "parent": parent, "lepton": lepton,
                            "normalised_to": f"{bgg_rid}@{VERSION}"}}


def v_dalitz(parent, lepton, bg_rid, value, error, cite, tol, why, quantity=None):
    return {"quantity": quantity or f"BR({parent} -> pi0 {lepton}+ {lepton}-)", "value": value, "error": error,
            "tolerance": tol, "tolerance_rationale": why, "cite": cite, "test": TEST,
            "computation": {"kind": "vector_dalitz", "parent": parent, "daughter": "pi0", "lepton": lepton,
                            "normalised_to": f"{bg_rid}@{VERSION}"}}


TOL_NOTE = "tolerance is relative: |prediction - value| <= tolerance * value."


def build_tffs(M):
    mpi, meta, metap, mom, mphi = (M[k]["mass_gev"] for k in ("pi0", "eta", "etaprime", "omega", "phi"))
    pi_dom = domain(mpi ** 2, "the pi0 Dalitz region 0 <= q2 <= m_pi0^2 (PDG 2026 S009M); the low-energy "
                              "expansion is not used outside it")
    eta_dom = domain(meta ** 2, "the eta Dalitz region 0 <= q2 <= m_eta^2 (PDG 2026 S014M), where the pole fits "
                                "were made; the pole at 1/b lies above it")
    om_dom = domain((mom - mpi) ** 2, "the omega -> pi0 l+ l- region 0 <= q2 <= (m_omega - m_pi0)^2 (PDG 2026 "
                                      "M001M, S009M); the pole at 1/b lies above it")
    common_alt = {}

    # ---------------- pi0 ----------------
    pi_alts = [("pi0-tff", "dispersive slope and curvature (Hoferichter et al. 2014), the default"),
               ("pi0-tff-na62", "NA62 2017 measured slope, the most precise timelike measurement"),
               ("pi0-tff-pdg", "PDG 2026 average of the measured slope")]

    def alts(group, me):
        return [{"id": f"{i}@{VERSION}", "why": w} for i, w in group if i != me]

    def pi_validation(b, ratio=False):
        cg, _ = b.pdg("S009.1")
        cm, pv = b.pdg("S009.2")
        out = [ps_dalitz("pi0", "e", "pdg-pi0-gammagamma", cm, pv, 0.06,
                         "two standard deviations of the PDG 2026 value (3.0%); LO Kroll-Wada without radiative "
                         "corrections (the form-factor effect on the rate is 0.2%)")]
        return out

    b = Builder("pi0-tff")
    c1 = b.arxiv("hoferichter2014-slope", "1410.4691", "Abstract",
                 r"extract the slope of the form factor at vanishing momentum transfer $a_\pi=(30.7\pm0.6)\times 10^{-3}$")
    c2 = b.arxiv("hoferichter2014-curvature", "1410.4691", "Sec. 7, Summary and outlook (the value is Eq. (slope2) of Sec. 5)",
                 r"as well as for the curvature term, $b_\pi=(1.10\pm0.02)\times10^{-3}$.")
    c3 = b.arxiv("hoferichter2014-expansion", "1410.4691", "Sec. 6, Dalitz decay region, polynomial approximation of the TFF",
                 r"\frac{F_{\pi^0 \gamma^* \gamma}(q^2,0)}{F_{\pi \gamma \gamma}} \approx 1 + a_\pi \frac{q^2}{M_{\pi^0}^2} + b_\pi \frac{q^4}{M_{\pi^0}^4}.")
    c4 = b.arxiv("hoferichter2014-dalitz", "1410.4691", "Sec. 6, Eq. (dalitzdecaywidthours)",
                 r"\frac{\Gamma_{\pi^0 \rightarrow e^+ e^-\gamma}}{\Gamma_{\pi^0 \rightarrow 2\gamma}}  = "
                 "\n   (1.18754 \\pm 0.00005) \\cdot 10^{-2},")
    cm_slope, pv_slope = b.pdg("S009A")
    cmass, _ = b.pdg("S009M")
    val = pi_validation(b)
    val.insert(0, {"quantity": "Gamma(pi0 -> e+ e- gamma) / Gamma(pi0 -> gamma gamma)", "value": 1.18754e-2,
                   "error": 0.00005e-2, "tolerance": 2e-4,
                   "tolerance_rationale": "the source's own integral of the same expansion; agreement to 2e-4 "
                                          "checks the kernel, the masses and the form",
                   "cite": c4, "test": TEST,
                   "computation": {"kind": "pseudoscalar_dalitz_ratio", "parent": "pi0", "lepton": "e"}})
    v, e, _ = parse_text(pv_slope["value_text"])
    val.append({"quantity": "pi0 TFF slope a = m_pi0^2 F'(0)", "value": v, "error": e, "tolerance": 0.18,
                "tolerance_rationale": "two standard deviations of the PDG 2026 average; the dispersive value is "
                                       "0.9 sigma below it", "cite": cm_slope, "test": TEST,
                "computation": {"kind": "slope", "scale_gev": r(mpi, 8)}})
    b.write({"kind": "transition_ff", "process": "pi0 -> gamma* gamma (singly virtual, timelike)",
             "variable": pi_dom,
             "parametrisation": {"form": "rational", "scale": r(mpi, 8), "sign": 1},
             "parameters": {
                 "a_0": {"value": 1.0, "error": 0.0, "rationale": "normalisation F(0) = F_pi_gamma_gamma, as in the "
                         "source's expansion", "cite": c3},
                 "a_1": {"value": 0.0307, "error": 0.0006, "cite": [c1, c3]},
                 "a_2": {"value": 0.00110, "error": 0.00002, "cite": [c2, c3]}},
             "normalisation": {"value": 1.0, "rationale": "F(q2)/F(0); rates are normalised to BR(pi0 -> gamma "
                               f"gamma), record pdg-pi0-gammagamma@{VERSION}", "cite": c3},
             "alternatives": alts(pi_alts, "pi0-tff"),
             "validation": val,
             "notes": ("F(q2) = 1 + a_pi y + b_pi y^2 with y = q2/m_pi0^2 and the scale m_pi0 = PDG 2026 S009M "
                       f"(cited as {cmass}); this is the source's polynomial for the Dalitz region, so the record is "
                       "the dispersive TFF to second order, not the full dispersive band (Hoferichter et al. 2018, "
                       "whose ancillary band cannot be redistributed under the arXiv licence). The source gives no "
                       "correlation between a_pi and b_pi; they are treated as uncorrelated. Spacelike q2 is not "
                       "covered. " + TOL_NOTE)})

    for rid, aid, cid, loc, quote, a, ea, why in [
        ("pi0-tff-na62", "1612.08162", "na62-slope", "Sec. 5, Result",
         r"a = \left(3.68 \pm 0.51_{\text{stat}} \pm 0.25_{\text{syst}} \right)"
         "\n    \\times 10^{-2} = \\left( 3.68 \\pm 0.57 \\right) \\times 10^{-2},", 0.0368, 0.0057,
         "NA62 2017"),
    ]:
        b = Builder(rid)
        c = b.arxiv(cid, aid, loc, quote)
        cf = b.arxiv("na62-form", aid, "Introduction, definition of the slope",
                     r"is usually approximated by a linear expansion \(\mathcal{F}(x) = 1 + a x\), where \(a\) is the \emph{slope} parameter.")
        cx = b.arxiv("na62-x", aid, "Introduction, definition of the Dalitz variable x", r"x = \left( \frac{M_{e e}}{m_{\pi^0}} \right)^2")
        b.pdg("S009M")
        b.write({"kind": "transition_ff", "process": "pi0 -> gamma* gamma (singly virtual, timelike)",
                 "variable": pi_dom,
                 "parametrisation": {"form": "linear", "mass": r(mpi, 8)},
                 "parameters": {"a": {"value": a, "error": ea, "cite": [c, cf, cx]}},
                 "normalisation": {"value": 1.0, "rationale": "F(x) = 1 + a x, normalised to F(0) = 1; rates "
                                   f"normalised to pdg-pi0-gammagamma@{VERSION}", "cite": cf},
                 "alternatives": alts(pi_alts, rid),
                 "validation": pi_validation(b),
                 "notes": ("Linear form F = 1 + a q2/m_pi0^2 with m_pi0 = PDG 2026 S009M, as NA62 defines x. "
                           "Total error is the source's stat and syst in quadrature. " + TOL_NOTE)})

    b = Builder("pi0-tff-pdg")
    c, pv = b.pdg("S009A")
    b.pdg("S009M")
    v, e, _ = parse_text(pv["value_text"])
    b.write({"kind": "transition_ff", "process": "pi0 -> gamma* gamma (singly virtual, timelike)",
             "variable": pi_dom,
             "parametrisation": {"form": "linear", "mass": r(mpi, 8)},
             "parameters": {"a": {"value": v, "error": e, "cite": c}},
             "normalisation": {"value": 1.0, "rationale": "linear coefficient of F(x) = 1 + a x, x = q2/m_pi0^2; "
                               f"rates normalised to pdg-pi0-gammagamma@{VERSION}", "cite": c},
             "alternatives": alts(pi_alts, "pi0-tff-pdg"),
             "validation": pi_validation(b),
             "notes": ("PDG 2026 OUR AVERAGE of the linear coefficient, which mixes timelike (NA62, A2) and "
                       "extrapolated spacelike (CELLO) determinations. " + TOL_NOTE)})

    # ---------------- eta ----------------
    eta_alts = [("eta-tff", "PDG 2026 average of Lambda (includes A2, NA60 and BESIII), the default"),
                ("eta-tff-a2", "A2 2017, e+e- channel"),
                ("eta-tff-na60", "NA60 2016, mu+mu- channel"),
                ("eta-tff-besiii-2025", "BESIII 2025 combined with 2024, about 1.9 sigma below A2 and NA60")]
    ETA_TOL = ("LO Kroll-Wada without radiative corrections reproduces the PDG 2026 rates only to about 6% "
               "(e+e- about 5.5% low, mu+mu- 3-10% high depending on the slope; computed here), so the "
               "tolerance is 12%, wider than the 2-sigma experimental error (5.2% ee, 8.7% mumu)")

    def eta_validation(b):
        b.pdg("S014.1")
        out = []
        for lep, pid in (("e", "S014.8"), ("mu", "S014.13")):
            cm, pv = b.pdg(pid)
            out.append(ps_dalitz("eta", lep, "pdg-eta-gammagamma", cm, pv, 0.12, ETA_TOL))
        return out

    eta_specs = []
    b = Builder("eta-tff")
    c, pv = b.pdg("S014LAM")
    lam, el, _ = parse_text(pv["value_text"])
    bval, berr = 1 / lam ** 2, 2 * el / lam ** 3
    b.write({"kind": "transition_ff", "process": "eta -> gamma* gamma (singly virtual, timelike)",
             "variable": eta_dom,
             "parametrisation": {"form": "slope"},
             "parameters": {"b": {"value": r(bval, 5), "error": r(berr, 3), "cite": c,
                                  "rationale": f"b = Lambda^-2 from the PDG 2026 Lambda = {lam} +- {el} GeV; error "
                                               "propagated linearly, 2 dLambda / Lambda^3"}},
             "normalisation": {"value": 1.0, "rationale": "single pole F = 1/(1 - q2/Lambda^2), F(0) = 1; rates "
                               f"normalised to pdg-eta-gammagamma@{VERSION}", "cite": c},
             "alternatives": alts(eta_alts, "eta-tff"),
             "validation": eta_validation(b),
             "notes": ("PDG 2026 OUR AVERAGE of the pole parameter Lambda in eta -> l+ l- gamma. It averages "
                       "measurements in tension (BESIII 2025 against A2 2017 and NA60 2016, about 1.9 sigma); "
                       "carry the alternatives' spread as a systematic. " + TOL_NOTE)})

    for rid, cites_spec, bv, be, note in [
        ("eta-tff-a2", [("a2-eta-slope", "1609.04503", "Abstract",
                         r"$\Lambda^{-2}_{\eta}=(1.97\pm 0.11_{\mathrm{tot}})$~GeV$^{-2}$,"),
                        ("a2-pole-form", "1609.04503", "Sec. 1.1, Amplitudes for Dalitz decays, Eq. (Fm)",
                         r"F(m_{\ell\ell}) = (1-\frac{m^2_{\ell\ell}}{\Lambda^2})^{-1},")], 1.97, 0.11,
         "A2 2017 (eta -> e+ e- gamma), total uncertainty as quoted."),
        ("eta-tff-na60", [("na60-slopes", "1608.07898", "Abstract",
                           r"Using the pole-parameterisation $|F(M)|^2 = (1 -M^2/\mathrm{\Lambda}^2)^{-2}$ we find"
                           "\n" r"$\mathrm{\Lambda}_\eta^{-2} = 1.934\ \pm\ 0.067$~(stat.) $\pm\ 0.050$~(syst.)~(GeV/$c^2$)$^{-2}$ and")],
         1.934, r(math.hypot(0.067, 0.050), 3),
         "NA60 2016 (p-A, eta -> mu+ mu- gamma); stat and syst combined in quadrature."),
        ("eta-tff-besiii-2025", [("besiii2025-macros", "2506.08576", "Preamble, macro definitions of the combined result",
                                  r"\newcommand{\ffEEComb}{1.707} \newcommand{\ffEEErrStaComb}{0.076_{\rm stat.}} \newcommand{\ffEEErrSysComb}{0.029_{\rm sys.}}"),
                                 ("besiii2025-combined", "2506.08576", "Abstract (macros defined in the preamble)",
                                  r"we determine $\Lambda^{-2}=\ffEEComb\pm\ffEEErrStaComb\pm\ffEEErrSysComb$ (GeV/$c^2$)$^{-2}$"),
                                 ("besiii2025-form", "2506.08576", "Sec. 1, Introduction, Eq. (eq_TFF)",
                                  r"F(q^2)=\frac{1}{1-q^2/\Lambda^2}.")],
         1.707, r(math.hypot(0.076, 0.029), 3),
         "BESIII 2025, eta' -> pi+ pi- eta, eta -> gamma e+ e-, combined with the BESIII 2024 J/psi -> gamma eta "
         "sample; stat and syst combined in quadrature. No HEPData record at the time of writing."),
    ]:
        b = Builder(rid)
        cs = [b.arxiv(*spec) for spec in cites_spec]
        b.write({"kind": "transition_ff", "process": "eta -> gamma* gamma (singly virtual, timelike)",
                 "variable": eta_dom,
                 "parametrisation": {"form": "slope"},
                 "parameters": {"b": {"value": bv, "error": be, "cite": cs}},
                 "normalisation": {"value": 1.0, "rationale": "single pole, F(0) = 1; rates normalised to "
                                   f"pdg-eta-gammagamma@{VERSION}", "cite": cs[-1]},
                 "alternatives": alts(eta_alts, rid),
                 "validation": eta_validation(b),
                 "notes": note + " " + TOL_NOTE})

    # ---------------- eta' ----------------
    etap_alts = [("etaprime-tff", "BESIII 2024 multipole (Breit-Wigner) fit, whose slope 1/(Lambda^2+gamma^2) = "
                  "1.524 GeV^-2 is the measurement that dominates the PDG average; the default"),
                 ("etaprime-tff-pdg-slope", "PDG 2026 slope as a single pole, valid only below 0.36 GeV^2"),
                 ("etaprime-tff-dispersive", "dispersive slope (Holz et al. 2022, arXiv v3), 1.431(23) GeV^-2, "
                  "about 2 sigma below the PDG slope; single pole, valid only below 0.36 GeV^2")]
    LOW = 0.36
    low_dom = {"name": "q2", "unit": "GeV^2", "min": 0.0, "max": LOW, "outside": "refuse",
               "domain_rationale": ("a single pole with b near 1.5 GeV^-2 diverges at q2 = 1/b (0.65-0.70 GeV^2), "
                                    "inside the eta' Dalitz region (m_eta'^2 = 0.917 GeV^2), and BESIII 2024 reports "
                                    "that the single-pole model does not describe the eta' data; up to 0.36 GeV^2 "
                                    "(sqrt(q2) = 0.6 GeV) the PDG-slope pole agrees with the BESIII multipole fit "
                                    "to 4% in |F|^2 (computed here)")}
    b = Builder("etaprime-tff")
    cbw = b.arxiv("besiii2024-multipole", "2401.09136", "Sec. 1, Introduction, multipole parametrisation",
                  r"\left|F(q^2)\right|^{2}=\frac{\Lambda^2(\Lambda^2+\gamma^2)}{(\Lambda^2-q^2)^2+\Lambda^2\gamma^2},")
    cres = b.arxiv("besiii2024-result", "2401.09136", "Sec. 8, Summary (stat and syst)",
                   r"The parameters $\Lambda_{\eta}$, $\Lambda_{\eta'}$, and $\gamma_{\eta'}$ are determined to be "
                   r"$(0.749 \pm 0.027 \pm 0.008)~ {\rm GeV}/c^{2}$, $(0.802 \pm 0.007\pm 0.008)~ {\rm GeV}/c^{2}$ "
                   r"and $(0.113\pm0.010\pm0.002)~ {\rm GeV}/c^{2}$, respectively")
    b.arxiv("besiii2024-singlepole", "2401.09136", "Sec. 5, Form factor measurement",
            r"For the $\eta^\prime$ case, the single-pole model does not describe the data well.")
    cslope, pvs = b.pdg("M002FFL")
    b.pdg("M002.6")
    L, eL, G, eG = 0.802, math.hypot(0.007, 0.008), 0.113, math.hypot(0.010, 0.002)
    val = []
    for lep, pid, tol in (("e", "M002.28", 0.07), ("mu", "M002.20", 0.50)):
        cm, pv = b.pdg(pid)
        vv, ee, _ = parse_text(pv["value_text"])
        val.append(ps_dalitz("etaprime", lep, "pdg-etaprime-gammagamma", cm, pv, tol,
                             f"two standard deviations of the PDG 2026 value ({100 * 2 * ee / vv:.1f}%), rounded up; "
                             "LO Kroll-Wada"))
    sv, se, _ = parse_text(pvs["value_text"])
    val.append({"quantity": "eta' TFF slope b = dF/dq2 at 0 (GeV^-2)", "value": sv, "error": se, "tolerance": 0.06,
                "tolerance_rationale": "two standard deviations of the PDG 2026 average (5.2%), rounded up",
                "cite": cslope, "test": TEST, "computation": {"kind": "slope", "scale_gev": 1.0}})
    b.write({"kind": "transition_ff", "process": "eta'(958) -> gamma* gamma (singly virtual, timelike)",
             "variable": domain(metap ** 2, "the eta' Dalitz region 0 <= q2 <= m_eta'^2 (PDG 2026 M002M), where "
                                            "BESIII fitted the multipole form"),
             "parametrisation": {"form": "vmd"},
             "parameters": {
                 "c_1": {"value": r(math.sqrt(1 + G ** 2 / L ** 2), 15), "error": 0.0,
                         "rationale": "c_1 = sqrt(1 + gamma^2/Lambda^2) so that |F|^2 = c_1^2 Lambda^4 / ((Lambda^2 "
                                      "- q2)^2 + Lambda^2 gamma^2) equals the BESIII form and |F(0)| = 1; fixed by "
                                      "the central Lambda and gamma", "cite": cbw},
                 "m_1": {"value": L, "error": r(eL, 3), "cite": [cres, cbw],
                         "rationale": "m_1 = Lambda_eta'; stat and syst in quadrature"},
                 "Gamma_1": {"value": G, "error": r(eG, 3), "cite": [cres, cbw],
                             "rationale": "Gamma_1 = gamma_eta'; stat and syst in quadrature"}},
             "normalisation": {"value": 1.0, "rationale": "|F(0)| = 1 through c_1; rates normalised to "
                               f"pdg-etaprime-gammagamma@{VERSION}", "cite": cbw},
             "alternatives": alts(etap_alts, "etaprime-tff"),
             "validation": val,
             "notes": ("The vmd form F = c_1 m_1^2 / (m_1^2 - q2 - i m_1 Gamma_1) with m_1 = Lambda, Gamma_1 = gamma "
                       "reproduces BESIII's |F|^2 exactly; F is complex, only |F|^2 is physical here. Its slope "
                       "1/(Lambda^2 + gamma^2) = 1.524 GeV^-2 equals the BESIII 2024 slope that dominates the PDG "
                       "average 1.53(4). Chosen as the default instead of a PDG single pole because the pole lies "
                       "inside the Dalitz region. The source gives no Lambda-gamma correlation; treated as "
                       "uncorrelated, and c_1 is not varied, so |F(0)| departs from 1 by under 0.1% within one "
                       "sigma. " + TOL_NOTE)})

    b = Builder("etaprime-tff-pdg-slope")
    c, pv = b.pdg("M002FFL")
    v, e, _ = parse_text(pv["value_text"])
    b.write({"kind": "transition_ff", "process": "eta'(958) -> gamma* gamma (singly virtual, timelike)",
             "variable": low_dom, "parametrisation": {"form": "slope"},
             "parameters": {"b": {"value": v, "error": e, "cite": c}},
             "normalisation": {"value": 1.0, "rationale": "single pole with the PDG slope, F(0) = 1; rates "
                               f"normalised to pdg-etaprime-gammagamma@{VERSION}", "cite": c},
             "alternatives": alts(etap_alts, "etaprime-tff-pdg-slope"), "validation": [],
             "notes": ("No validation entry: the measured eta' Dalitz rates integrate to m_eta'^2, beyond this "
                       "record's domain. Use it for P -> gamma X with m_X below 0.6 GeV, where it differs from the "
                       "default by under 4% in |F|^2.")})

    b = Builder("etaprime-tff-dispersive")
    c1 = b.arxiv("holz2022-slope", "2202.05846", "Abstract (arXiv v3, which supersedes the 1.455(24) of v1/v2 "
                 "quoted in LITERATURE.md)",
                 r"in particular we find the slope parameter $b_{\eta'}=1.431(23)\GeV^{-2}$.")
    c2 = b.arxiv("holz2022-def", "2202.05846", "Sec. 4, Predicting eta' -> l+ l- gamma, definition of the slope",
                 r"F_{\eta' \gamma^* \gamma^*}(s,0) = F_{\eta' \gamma \gamma} \big(1 + b_{\eta'} s + \Order\big(s^2\big)\big).")
    b.write({"kind": "transition_ff", "process": "eta'(958) -> gamma* gamma (singly virtual, timelike)",
             "variable": low_dom, "parametrisation": {"form": "slope"},
             "parameters": {"b": {"value": 1.431, "error": 0.023, "cite": [c1, c2]}},
             "normalisation": {"value": 1.0, "rationale": "F(s,0)/F(0,0); rates normalised to "
                               f"pdg-etaprime-gammagamma@{VERSION}", "cite": c2},
             "alternatives": alts(etap_alts, "etaprime-tff-dispersive"), "validation": [],
             "notes": ("Only the dispersive slope is used, as a single pole; the full dispersive TFF (with the "
                       "omega and rho line shapes) is not machine-readable. arXiv v3 (comment: 'tension in "
                       "epsilon_rho-omega resolved by including higher orders in e^2') gives 1.431(23) GeV^-2; the "
                       "1.455(24) in LITERATURE.md is the earlier abstract. No validation entry, for the domain "
                       "reason given in etaprime-tff-pdg-slope.")})

    # ---------------- omega -> pi0 ----------------
    om_alts = [("omega-pi0-tff", "NA60 2016 pole (mu+mu-), the most precise measurement; the default"),
               ("omega-pi0-tff-a2", "A2 2017 pole (e+e-), the only e+e- shape measurement, 1 sigma lower slope"),
               ("omega-pi0-tff-vmd", "VMD expectation (rho pole, Landsberg via A2); far below the mu+mu- data "
                "near the endpoint (the omega TFF puzzle)")]

    def om_ee(b, tol=0.16):
        b.pdg("M001.3")
        cm, pv = b.pdg("M001.14")
        v, e, _ = parse_text(pv["value_text"])
        return v_dalitz("omega", "e", "pdg-omega-pi0gamma", r(v), r(e), cm, tol,
                        f"two standard deviations of the PDG 2026 value ({100 * 2 * e / v:.1f}%); LO Landsberg formula")

    b = Builder("omega-pi0-tff")
    cs = b.arxiv("na60-slopes", "1608.07898", "Abstract",
                 r"Using the pole-parameterisation $|F(M)|^2 = (1 -M^2/\mathrm{\Lambda}^2)^{-2}$ we find"
                 "\n" r"$\mathrm{\Lambda}_\eta^{-2} = 1.934\ \pm\ 0.067$~(stat.) $\pm\ 0.050$~(syst.)~(GeV/$c^2$)$^{-2}$ and"
                 "\n" r"$\mathrm{\Lambda}_\omega^{-2} = 2.223\ \pm\ 0.026$~(stat.) $\pm\ 0.037$~(syst.)~(GeV/$c^2$)$^{-2}$.")
    ci = b.arxiv("na60-integral", "1608.07898", "Sec. 3.2, The omega -> mu+ mu- pi0 branching ratio: integral of the fitted form factor",
                 r"leads to a value of $BR(\omega \to \mu^+\mu^-\pi^0) = (1.018 \pm 0.051) \times 10^{-4}$,")
    b.arxiv("na60-integral-input", "1608.07898", "Sec. 3.2, The omega -> mu+ mu- pi0 branching ratio: input to that integral",
            r"$BR(\omega \to \gamma\pi^0) = (8.28 \pm 0.28)\,\%$ according to the PDG")
    val = [om_ee(b)]
    val.append(v_dalitz("omega", "mu", "pdg-omega-pi0gamma", 1.018e-4, 0.051e-4, ci, 0.03,
                        "the source's own integral of this form factor (with BR(omega -> pi0 gamma) = 8.28%, against "
                        "8.33% here, +0.6%); checks the kernel and the form",
                        quantity="BR(omega -> pi0 mu+ mu-) from integrating the NA60 form factor"))
    cm, pv = b.pdg("M001.11")
    v, e, _ = parse_text(pv["value_text"])
    val.append(v_dalitz("omega", "mu", "pdg-omega-pi0gamma", r(v), r(e), cm, 0.27,
                        "two standard deviations of the PDG 2026 value (26.9%), rounded up; the integral is 24% low, "
                        "1.8 sigma (the NA60 paper reports the same 2-sigma-level difference against its own direct "
                        "BR of 1.41e-4)"))
    b.write({"kind": "transition_ff", "process": "omega(782) -> pi0 gamma* (timelike)",
             "variable": om_dom, "parametrisation": {"form": "slope"},
             "parameters": {"b": {"value": 2.223, "error": r(math.hypot(0.026, 0.037), 3), "cite": cs,
                                  "rationale": "b = Lambda_omega^-2; stat and syst in quadrature"}},
             "normalisation": {"value": 1.0, "rationale": "pole |F|^2 = (1 - q2/Lambda^2)^-2, F(0) = 1; rates "
                               f"normalised to pdg-omega-pi0gamma@{VERSION}", "cite": cs},
             "alternatives": alts(om_alts, "omega-pi0-tff"), "validation": val,
             "notes": ("The omega TFF puzzle: the mu+mu- data (NA60, Lepton-G) rise far above VMD and the "
                       "dispersive prediction (Schneider et al. 2012) near the endpoint, while A2 (e+e-) is lower "
                       "and closer to theory. Near q2_max the alternatives differ by tens of percent in |F|^2; "
                       "quote the spread. The dispersive omega TFF is not carried as a record (not machine-readable "
                       "here). " + TOL_NOTE)})

    b = Builder("omega-pi0-tff-a2")
    cs = b.arxiv("a2-omega-slope", "1609.04503", "Abstract",
                 r"$\Lambda^{-2}_{\omega\pi^0}=(1.99\pm 0.21_{\mathrm{tot}})$~GeV$^{-2}$,")
    cf = b.arxiv("a2-pole-form", "1609.04503", "Sec. 1.1, Amplitudes for Dalitz decays, Eq. (Fm)",
                 r"F(m_{\ell\ell}) = (1-\frac{m^2_{\ell\ell}}{\Lambda^2})^{-1},")
    b.write({"kind": "transition_ff", "process": "omega(782) -> pi0 gamma* (timelike)",
             "variable": om_dom, "parametrisation": {"form": "slope"},
             "parameters": {"b": {"value": 1.99, "error": 0.21, "cite": [cs, cf]}},
             "normalisation": {"value": 1.0, "rationale": "single pole, F(0) = 1; rates normalised to "
                               f"pdg-omega-pi0gamma@{VERSION}", "cite": cf},
             "alternatives": alts(om_alts, "omega-pi0-tff-a2"), "validation": [om_ee(b)],
             "notes": ("A2 2017, omega -> pi0 e+ e-. Not validated against BR(omega -> pi0 mu+ mu-): integrated it "
                       "gives 0.88e-4 against the PDG 1.34(18)e-4 (computed here), the omega TFF puzzle. " + TOL_NOTE)})

    b = Builder("omega-pi0-tff-vmd")
    cv = b.arxiv("a2-vmd", "1609.04503", "Sec. 1.1, Amplitudes for Dalitz decays: VMD expectation quoting Landsberg 1985",
                 r"Using a quark model for the corresponding couplings would yield the TFF slope "
                 r"$\Lambda^{-2}_{\eta} = 1.80$~GeV$^{-2}$ and $\Lambda^{-2}_{\omega\pi^0} = 1.68$~GeV$^{-2}$~\cite{Landsberg},")
    ci2 = b.arxiv("a2-vmd-isospin", "1609.04503", "Sec. 1.1, Amplitudes for Dalitz decays: why the rho dominates",
                  r"The nearness of $\Lambda_{\omega\pi^0}$ to the $\rho$ mass comes from isospin conservation")
    cf = b.arxiv("a2-pole-form", "1609.04503", "Sec. 1.1, Amplitudes for Dalitz decays, Eq. (Fm)",
                 r"F(m_{\ell\ell}) = (1-\frac{m^2_{\ell\ell}}{\Lambda^2})^{-1},")
    b.write({"kind": "transition_ff", "process": "omega(782) -> pi0 gamma* (timelike)",
             "variable": om_dom, "parametrisation": {"form": "slope"},
             "parameters": {"b": {"value": 1.68, "error": 0.0, "cite": [cv, ci2, cf],
                                  "rationale": "a model value; no uncertainty is given"}},
             "normalisation": {"value": 1.0, "rationale": "single pole, F(0) = 1; rates normalised to "
                               f"pdg-omega-pi0gamma@{VERSION}", "cite": cf},
             "alternatives": alts(om_alts, "omega-pi0-tff-vmd"), "validation": [om_ee(b)],
             "notes": ("Simple VMD (narrow rho, omega, phi with quark-model couplings) as quoted by A2 2017 from "
                       "Landsberg 1985 (Landsberg has no arXiv source; the number is read from A2's TeX). "
                       "Integrated it gives BR(omega -> pi0 mu+ mu-) = 0.76e-4 against the PDG 1.34(18)e-4 "
                       "(computed here): the omega TFF puzzle. " + TOL_NOTE)})

    # ---------------- phi -> pi0 ----------------
    b = Builder("phi-pi0-tff")
    cs = b.arxiv("kloe2-slope", "1601.06565", "Sec. 3.1, Measurement of |F|^2: one-pole fit",
                 r"By fitting our data according to \eqref{eq:1pole}, we get $b_{\phi \pi^0} = (2.02 \pm 0.11)$ GeV$^{-2}$,")
    cf = b.arxiv("kloe2-pole", "1601.06565", "Sec. 3.1, Measurement of |F|^2, Eq. (1pole)", r"F (q^2) = \frac1{1 - q^2/\Lambda^2},")
    b.arxiv("kloe2-table-last", "1601.06565", "Sec. 3.1, Table of |F|^2 (tab:TFF), bin 14",
            r"14  &  $500 \div 550$    & 525  & 526.0 &\, 8.49 $\pm$ 4.27 \, \\")
    b.pdg("M004.7")
    b.pdg("M004.21")
    b.write({"kind": "transition_ff", "process": "phi(1020) -> pi0 gamma* (timelike)",
             "variable": {"name": "q2", "unit": "GeV^2", "min": 0.0, "max": 0.3025, "outside": "refuse",
                          "domain_rationale": ("the pole at 1/b = 0.495 GeV^2 (sqrt(q2) = 0.70 GeV) lies inside the "
                                               "phi -> pi0 l+ l- region (q2_max = 0.783 GeV^2), so the one-pole form "
                                               "is used only up to sqrt(q2) = 0.55 GeV, the lower edge of KLOE-2's "
                                               "last (550-700 MeV) bin")},
             "parametrisation": {"form": "slope"},
             "parameters": {"b": {"value": 2.02, "error": 0.11, "cite": [cs, cf]}},
             "normalisation": {"value": 1.0, "rationale": "one pole, F(0) = 1; rates normalised to "
                               f"pdg-phi-pi0gamma@{VERSION}", "cite": cf},
             "alternatives": [], "validation": [],
             "notes": ("KLOE-2 2016 one-pole slope. No validation entry: the measured BR(phi -> pi0 e+ e-) needs "
                       "the full q2 range, beyond the domain. Computed here (LO Landsberg, PDG 2026 BR(phi -> pi0 "
                       "gamma)): with F = 1 the rate up to sqrt(q2) = 700 MeV is 1.20e-5, equal to KLOE-2's measured "
                       "1.19(5)(+5-10)e-5, while integrating KLOE-2's tabulated |F|^2 gives 1.63e-5; the published "
                       "shape and partial BR are not consistent at LO. The dispersive prediction (Schneider et al. "
                       "2012, b = 2.52-2.68 GeV^-2) is not carried. The table is normalised to |F|^2 = 1 in the "
                       "first bin.")})


if __name__ == "__main__":
    build_brs()
    M = build_masses()
    build_tffs(M)
    print("ok")
