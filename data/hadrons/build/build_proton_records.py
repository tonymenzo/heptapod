"""Build the proton form-factor records from the fetched sources (run with -I)."""
import hashlib, json, math, shutil, sys
from pathlib import Path
import numpy as np

SCR = Path(sys.argv[1])            # scratchpad
OUT = Path(sys.argv[2])            # data/hadrons/records
SRC = SCR / "src"
YE_SUPP = SCR / "ye_supp/un/supplemental_materials"

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

class Builder:
    def __init__(self, rid):
        self.dir = OUT / f"{rid}@1.0.0"
        (self.dir / "sources").mkdir(parents=True, exist_ok=True)
        self.cits = []
    def file(self, src, name):
        dst = self.dir / "sources" / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        return f"sources/{name}"
    def cite(self, cid, source, locator, quote, rel):
        raw = (self.dir / rel).read_text(errors="replace")
        norm = lambda s: " ".join(s.split())
        assert norm(quote) in norm(raw), (cid, quote[:80])
        src_s = f"{source['texkey']}, arXiv:{source['arxiv']}, DOI {source['doi']}"
        self.cits.append({"id": cid, "source": src_s, "locator": locator, "quote": quote,
                          "file": rel, "sha256": sha(self.dir / rel)})
        return cid
    def write(self, entry):
        entry["citations"] = self.cits
        (self.dir / "entry.json").write_text(json.dumps(entry, indent=1, ensure_ascii=False) + "\n")

YE = {"texkey": "Ye:2017gyb", "arxiv": "1707.09063", "doi": "10.1016/j.physletb.2017.11.023"}
BORAH = {"texkey": "Borah:2020gte", "arxiv": "2003.13640", "doi": "10.1103/PhysRevD.102.074012"}
FKM = {"texkey": "Faessler:2009tn", "arxiv": "0910.5589", "doi": "10.1103/PhysRevC.82.038201"}
FAR = {"texkey": "Foroughi-Abari:2021zbm", "arxiv": "2108.05900", "doi": "10.1103/PhysRevD.105.095045"}
DNV = {"texkey": "deNiverville:2016rqh", "arxiv": "1609.01770", "doi": "10.1103/PhysRevD.95.035006"}
BB = {"texkey": "Blumlein:2013cua", "arxiv": "1311.3870", "doi": "10.1016/j.physletb.2014.02.029"}

getff_lines = (YE_SUPP / "GetFF.py").read_text().splitlines()
def ye_line(tag):
    return next(l.strip() for l in getff_lines if l.strip().startswith(tag))
def ye_coefs(tag):
    l = ye_line(tag)
    return [float(x) for x in l.split("[", 2)[2].split("]")[0].split(",")]

# ---------------------------------------------------------------- Ye 2018
MU_P_YE = 2.79284356
for which in ("ge", "gm"):
    b = Builder(f"proton-{which}-spacelike")
    tex = b.file(SRC / "1707.09063/x/paper_v2.tex", "arxiv/1707.09063/paper_v2.tex")
    py = b.file(YE_SUPP / "GetFF.py", "journal/PLB777-8-supplement/GetFF.py")
    zexp = b.cite("ye-zexp", YE, "arXiv:1707.09063v2 source, Sec. 'Global fit procedure', Eq. (zexp) and text below it",
                  "where $G$ stands for $G_E^p$, $G_E^n$, $G_M^p/\\mu_p$ or $G_M^n/\\mu_n$, and $t_{\\rm cut}=4 m_\\pi^2$.", tex)
    t0 = b.cite("ye-t0", YE, "arXiv:1707.09063v2 source, Sec. 'Global fit procedure'",
                "We choose a fixed value of $t_0=-0.7$~GeV$^2$ for all four", tex)
    tc = b.cite("ye-tcut-value", YE, "PLB 777 (2018) 8, Supplemental Material, GetFF.py (z-expansion evaluation)",
                "tcut = 0.0779191396", py)
    norm = b.cite("ye-normalisation", YE, "PLB 777 (2018) 8, Supplemental Material, GetFF.py header comment",
                  "GEp(0) = 1, GMp(0) = 2.79284356", py)
    if which == "ge":
        coefs = ye_coefs("GN_Coef_Fit[0]")
        cc = b.cite("ye-coefs-gep", YE, "PLB 777 (2018) 8, Supplemental Material, GetFF.py, array GN_Coef_Fit[0] (GEp), a_0..a_12",
                    ye_line("GN_Coef_Fit[0]"), py)
        rad = b.cite("ye-radius-e", YE, "arXiv:1707.09063v2 source, Sec. 'Global fit procedure' (radius constraint)",
                     "We take instead the CODATA consensus central value $r_E^p=0.879$~fm", tex)
        rad2 = b.cite("ye-radius-forced", YE, "arXiv:1707.09063v2 source, Sec. 'Global fit procedure'",
                      "For $r_E^p$, $r_M^p$ and $r_M^n$, we force the fit to reproduce the consensus central value", tex)
        params = {f"a_{k}": {"value": c, "cite": cc} for k, c in enumerate(coefs)}
        entry = {
            "format": "heptapod-hadronic/1", "id": "proton-ge-spacelike", "version": "1.0.0",
            "kind": "elastic_ff", "process": "p -> p gamma* (spacelike), Sachs electric form factor G_E^p(q2), q2 = -Q2 <= 0",
            "variable": {"name": "q2", "unit": "GeV^2", "min": -30.0, "max": 0.0, "outside": "refuse"},
            "parametrisation": {"form": "z_expansion", "t_cut": 0.0779191396, "t0": -0.7},
            "parameters": params,
            "normalisation": {"value": 1.0, "cite": norm},
            "alternatives": [{"id": "proton-ge-spacelike-borah2020@1.0.0",
                              "why": "low-Q2 fit (Q2 <= 1 GeV^2) with the muonic-hydrogen radius 0.84087(39) fm and dispersive TPE; Ye 2018 forces the CODATA ep radius 0.879 fm"}],
            "validation": [
                {"quantity": "r_E^p = sqrt(-6 dG_E/dQ2 at 0) in fm", "value": 0.879, "error": 0.0, "tolerance": 0.001, "tolerance_rationale": "the fit is forced to the 0.879 fm central value; 0.001 fm allows for rounding of the derivative",
                 "cite": [rad, rad2], "test": "tools/hadrons/tests/test_bremsstrahlung.py::test_spacelike_records_reproduce_validation"},
                {"quantity": "G_E^p(0)", "value": 1.0, "error": 0.0, "tolerance": 1e-9, "tolerance_rationale": "normalisation enforced by a sum rule in the fit",
                 "cite": norm, "test": "tools/hadrons/tests/test_bremsstrahlung.py::test_spacelike_records_reproduce_validation"},
            ],
            "notes": ("Global fit (Ye, Arrington, Hill, Lee 2018) with TPE corrections; G = sum_k a_k z^k, "
                      "z = (sqrt(t_cut + Q2) - sqrt(t_cut - t0))/(sqrt(t_cut + Q2) + sqrt(t_cut - t0)) [ye-zexp, ye-t0], "
                      "which is the z_expansion form at x = q2 = -Q2 without a pole. t_cut = 0.0779191396 GeV^2 is the "
                      "value in the supplement's GetFF.py [ye-tcut-value] (4 m_pi^2 with the charged-pion mass). "
                      "Data up to Q2 ~ 30 GeV^2; the record refuses Q2 > 30 GeV^2. Uncertainties: the source gives no "
                      "coefficient covariance, only a parametrised total band log10(dG/G_D) (GetFF.py, parL/parM/parH) "
                      "that is not a FORM of heptapod-hadronic/1, so parameter errors are omitted and evaluate() "
                      "returns zero uncertainty; use the band in the saved GetFF.py, or the Borah 2020 alternative, "
                      "for an uncertainty. The fit forces r_E^p = 0.879 fm (not the muonic-hydrogen radius). "
                      "Licence: Elsevier supplementary material (terms not checked); coefficients transcribed, "
                      "file kept as the citation source."),
        }
    else:
        coefs = ye_coefs("GN_Coef_Fit[1]")
        cc = b.cite("ye-coefs-gmp", YE, "PLB 777 (2018) 8, Supplemental Material, GetFF.py, array GN_Coef_Fit[1] (GMp), a_0..a_12 of G_M^p/mu_p",
                    ye_line("GN_Coef_Fit[1]"), py)
        div = b.cite("ye-gm-divided", YE, "PLB 777 (2018) 8, Supplemental Material, GetFF.py",
                     "#Note that the GN_Coef_Fit has been divided by mu_p or mu_n for GMp and GMn", py)
        rad = b.cite("ye-radius-m", YE, "arXiv:1707.09063v2 source, Sec. 'Global fit procedure' (radius constraint)",
                     "For the magnetic radii we take PDG consensus central values~\\cite{pdg16}, $r_M^n = 0.864$~fm and $r_M^p = 0.851$~fm.", tex)
        rad2 = b.cite("ye-radius-forced", YE, "arXiv:1707.09063v2 source, Sec. 'Global fit procedure'",
                      "For $r_E^p$, $r_M^p$ and $r_M^n$, we force the fit to reproduce the consensus central value", tex)
        params = {f"a_{k}": {"value": MU_P_YE * c, "cite": [cc, norm, div],
                             "rationale": f"mu_p x a_{k} with mu_p = 2.79284356 and a_{k} = {c!r} (G_M^p/mu_p coefficient in GetFF.py)"}
                  for k, c in enumerate(coefs)}
        entry = {
            "format": "heptapod-hadronic/1", "id": "proton-gm-spacelike", "version": "1.0.0",
            "kind": "elastic_ff", "process": "p -> p gamma* (spacelike), Sachs magnetic form factor G_M^p(q2) (G_M^p(0) = mu_p), q2 = -Q2 <= 0",
            "variable": {"name": "q2", "unit": "GeV^2", "min": -30.0, "max": 0.0, "outside": "refuse"},
            "parametrisation": {"form": "z_expansion", "t_cut": 0.0779191396, "t0": -0.7},
            "parameters": params,
            "normalisation": {"value": MU_P_YE, "cite": norm},
            "alternatives": [{"id": "proton-gm-spacelike-borah2020@1.0.0",
                              "why": "low-Q2 fit (Q2 <= 1 GeV^2) with a free magnetic radius (r_M = 0.739(41) fm); Ye 2018 forces r_M = 0.851 fm"}],
            "validation": [
                {"quantity": "G_M^p(0) = mu_p (nuclear magnetons)", "value": MU_P_YE, "error": 0.0, "tolerance": 1e-8, "tolerance_rationale": "normalisation enforced in the fit; the coefficients are given to 12 digits",
                 "cite": norm, "test": "tools/hadrons/tests/test_bremsstrahlung.py::test_spacelike_records_reproduce_validation"},
                {"quantity": "r_M^p = sqrt(-6 dG_M/dQ2 / G_M at 0) in fm", "value": 0.851, "error": 0.0, "tolerance": 0.001, "tolerance_rationale": "the fit is forced to the 0.851 fm central value; 0.001 fm allows for rounding",
                 "cite": [rad, rad2], "test": "tools/hadrons/tests/test_bremsstrahlung.py::test_spacelike_records_reproduce_validation"},
            ],
            "notes": ("As proton-ge-spacelike@1.0.0, for G_M^p. The source lists the coefficients of G_M^p/mu_p "
                      "[ye-gm-divided]; the record's coefficients are those times mu_p = 2.79284356 [ye-normalisation], so "
                      "the record evaluates to G_M^p itself. No coefficient covariance in the source (see the G_E record)."),
        }
    b.write(entry)

# ---------------------------------------------------------------- Borah 2020
bx = SRC / "2003.13640/x"
lines = (bx / "proton_coefs_kmax8.dat").read_text().splitlines()
TC_B, T0_B, MU_P_B = 4 * 0.13957 ** 2, -0.21, 2.7928473508
z0 = (math.sqrt(TC_B) - math.sqrt(TC_B - T0_B)) / (math.sqrt(TC_B) + math.sqrt(TC_B - T0_B))

def borah_full(free, g0):
    idx = [0, 5, 6, 7, 8]
    rows, rhs = [[z0 ** k for k in idx]], [g0 - sum(free[k - 1] * z0 ** k for k in range(1, 5))]
    for n in range(4):
        f = lambda k: math.prod(range(k - n + 1, k + 1)) if k >= n else 0
        rows.append([f(k) for k in idx]); rhs.append(-sum(f(k) * free[k - 1] for k in range(1, 5)))
    x = np.linalg.solve(np.array(rows, float), np.array(rhs))
    return [float(x[0])] + list(free) + [float(v) for v in x[1:]]

for which, li, g0 in (("ge", 0, 1.0), ("gm", 1, MU_P_B)):
    b = Builder(f"proton-{which}-spacelike-borah2020")
    tex = b.file(bx / "vector_ff_arXiv_v2.tex", "arxiv/2003.13640/vector_ff_arXiv_v2.tex")
    sup = b.file(bx / "supplementary_material.tex", "arxiv/2003.13640/supplementary_material.tex")
    dat = b.file(bx / "proton_coefs_kmax8.dat", "arxiv/2003.13640/proton_coefs_kmax8.dat")
    cov = b.file(bx / "proton_cov.dat", "arxiv/2003.13640/proton_cov.dat")
    free = [float(x) for x in lines[li].split()]
    full = borah_full(free, g0)
    zq = b.cite("borah-zexp", BORAH, "arXiv:2003.13640v2 source, Eq. (zexp)",
                "G_E^N(Q^2) = \\sum_{k=0}^{k_{\\max}} a_k z(Q^2)^k \\,, \\quad G_M^N(Q^2) = G_M(0) \\sum_{k=0}^{k_{\\max}} b_k z(Q^2)^k \\,,", tex)
    sr = b.cite("borah-sumrules", BORAH, "arXiv:2003.13640v2 source, sum rules below Eq. (t0opt)",
                "\\sum_{k=n}^\\infty k(k-1) \\cdots (k-n+1) a_k = 0 \\,, \\qquad n = 0,1,2,3 \\,.", tex)
    tab = b.cite("borah-settings", BORAH, "arXiv:2003.13640v2 source, Table tab:zexpchoices",
                 "$G_E^p, G_M^p$ & $4m_\\pi^2$ & $-0.21$ & $4$ & 5 \\\\", tex)
    mpi = b.cite("borah-mpi", BORAH, "arXiv:2003.13640v2 source, caption of Table tab:zexpchoices",
                 "we use the charged pion mass $m_\\pi = 0.13957$~GeV for the evaluation of $t_{\\rm cut}$.", tex)
    how = b.cite("borah-free-coefs", BORAH, "arXiv:2003.13640v2 supplementary_material.tex",
                 "we choose the 4 coefficients not determined by sum rules as $a_1, \\ldots, a_4$, with $a_0$ and $a_5, \\ldots, a_8$ determined by the normalization $G(0)$ and the sum rules in Eq.~(6).", sup)
    fmt = b.cite("borah-dat-format", BORAH, "arXiv:2003.13640v2 supplementary_material.tex",
                 "\\item \\texttt{proton\\char`_coefs\\char`_kmax8.dat}: the first line lists $a_1^p, \\ldots, a_4^p$, the second line lists $\\tilde{b}_1^p, \\ldots, \\tilde{b}_4^p$ correspodning to Eq.~(13).", sup)
    dl = b.cite(f"borah-dat-{which}", BORAH, f"arXiv:2003.13640v2 ancillary proton_coefs_kmax8.dat, line {li + 1}",
                lines[li], dat)
    cv = b.cite("borah-cov", BORAH, "arXiv:2003.13640v2 ancillary proton_cov.dat, first row of the 8x8 covariance (a_1..a_4, b~_1..b~_4)",
                (bx / "proton_cov.dat").read_text().splitlines()[0], cov)
    if which == "ge":
        rad = b.cite("borah-radii", BORAH, "arXiv:2003.13640v2 source, Table radii0, row 'p'",
                     "$p$ & $0.84089(39) $ & $0.739(41) $", tex)
        nm = b.cite("borah-ge0", BORAH, "arXiv:2003.13640v2 source, Sec. 2.1",
                    "Charge conservation requires that $G_E^p(0)=1$ and $G_E^n(0)=0$.", tex)
    else:
        rad = b.cite("borah-radii", BORAH, "arXiv:2003.13640v2 source, Table radii0, row 'p'",
                     "$p$ & $0.84089(39) $ & $0.739(41) $", tex)
        nm = b.cite("borah-gm0", BORAH, "arXiv:2003.13640v2 source, Sec. 2.1",
                    "$G_M^p(0) \\equiv  \\mu_p/(e\\hbar/2M_p) = 2.7928473508(85)$", tex)
        sc = b.cite("borah-btilde", BORAH, "arXiv:2003.13640v2 supplementary_material.tex",
                    "i.e., the coefficients $\\tilde{b}_k$ are multiplied by $G_M^N(0)$ relative to the $b_k$ as defined in the middle of Eq.~(4).", sup)
    params = {}
    for k, c in enumerate(full):
        if 1 <= k <= 4:
            params[f"a_{k}"] = {"value": c, "cite": [dl, fmt] + ([sc] if which == "gm" else [])}
        else:
            params[f"a_{k}"] = {"value": c, "cite": [how, sr, nm],
                                "rationale": ("solved from the normalisation G(0) and the four sum rules (linear in a_0, a_5..a_8) "
                                              f"given a_1..a_4 of the .dat file, with t_cut = 4 (0.13957)^2, t0 = -0.21 GeV^2")}
    qty = "G_E^p" if which == "ge" else "G_M^p (G_M^p(0) = mu_p)"
    val = ([{"quantity": "r_E^p in fm", "value": 0.84089, "error": 0.00039, "tolerance": 0.0002, "tolerance_rationale": "the paper quotes 0.84089 to 5 digits; the computed sum-rule coefficients must reproduce it to that precision, well inside the 0.00039 fm error",
             "cite": rad, "test": "tools/hadrons/tests/test_bremsstrahlung.py::test_spacelike_records_reproduce_validation"},
            {"quantity": "G_E^p(0)", "value": 1.0, "error": 0.0, "tolerance": 1e-9, "tolerance_rationale": "normalisation imposed when solving for a_0", "cite": nm,
             "test": "tools/hadrons/tests/test_bremsstrahlung.py::test_spacelike_records_reproduce_validation"}]
           if which == "ge" else
           [{"quantity": "r_M^p in fm", "value": 0.739, "error": 0.041, "tolerance": 0.001, "tolerance_rationale": "the paper quotes 0.739 to 3 digits",
             "cite": rad, "test": "tools/hadrons/tests/test_bremsstrahlung.py::test_spacelike_records_reproduce_validation"},
            {"quantity": "G_M^p(0) = mu_p", "value": MU_P_B, "error": 8.5e-9, "tolerance": 1e-8, "tolerance_rationale": "normalisation imposed when solving for a_0", "cite": nm,
             "test": "tools/hadrons/tests/test_bremsstrahlung.py::test_spacelike_records_reproduce_validation"}])
    entry = {
        "format": "heptapod-hadronic/1", "id": f"proton-{which}-spacelike-borah2020", "version": "1.0.0",
        "kind": "elastic_ff", "process": f"p -> p gamma* (spacelike), {qty}, low-Q2 fit, q2 = -Q2 <= 0",
        "variable": {"name": "q2", "unit": "GeV^2", "min": -1.0, "max": 0.0, "outside": "refuse"},
        "parametrisation": {"form": "z_expansion", "t_cut": TC_B, "t0": T0_B},
        "parameters": params,
        "normalisation": {"value": g0, "cite": nm},
        "alternatives": [{"id": f"proton-{which}-spacelike@1.0.0",
                          "why": "default: Ye et al. 2018 global fit to Q2 ~ 30 GeV^2"}],
        "validation": val,
        "notes": ("Borah, Hill, Lee, Tomalak 2020, default proton fit (Mainz data, Q2 <= 1 GeV^2, muonic-hydrogen radius, "
                  "k_max = 8) [borah-settings, borah-mpi]. a_1..a_4 are transcribed from the ancillary .dat file (12 digits); "
                  "a_0 and a_5..a_8 are computed here from the normalisation and the sum rules, exactly as the supplement "
                  "says they are determined [borah-free-coefs]; the computation reproduces the paper's radii to 1e-5 fm. "
                  "Uncertainty: the source gives the 8x8 covariance of the free coefficients (saved, sources/arxiv/2003.13640/proton_cov.dat), "
                  "but the sum-rule coefficients depend on them linearly and heptapod-hadronic/1 propagates parameters "
                  "independently, so errors are omitted here rather than propagated wrongly; evaluate() returns zero "
                  "uncertainty. Valid for Q2 <= 1 GeV^2 (the fit range); the record refuses beyond."),
    }
    b.write(entry)

# ---------------------------------------------------------------- timelike F1^p (FKM eVMD, FAR coefficients)
b = Builder("proton-f1-timelike-vmd")
fkm = b.file(SRC / "0910.5589/x/phi.tex", "arxiv/0910.5589/phi.tex")
far = b.file(SRC / "2108.05900/x/pBrem.tex", "arxiv/2108.05900/pBrem.tex")
far5 = b.file(SRC / "2108.05900/x/Brem_Prob_Vector_Elastic_120GeV_0.5GeV_5mrad.pdf", "arxiv/2108.05900/Brem_Prob_Vector_Elastic_120GeV_0.5GeV_5mrad.pdf")
far1 = b.file(SRC / "2108.05900/x/DarkVector_CrossSection_Comparison_120GeV_50mrad.pdf", "arxiv/2108.05900/DarkVector_CrossSection_Comparison_120GeV_50mrad.pdf")
dnv = b.file(SRC / "1609.01770/x/NCpi12.tex", "arxiv/1609.01770/NCpi12.tex")
dnvf = b.file(SRC / "1609.01770/x/brem_form.pdf", "arxiv/1609.01770/brem_form.pdf")
bb = b.file(SRC / "1311.3870/x/paper.tex", "arxiv/1311.3870/paper.tex")
c_far = b.cite("far-coefs", FAR, "arXiv:2108.05900 source, Sec. 'Time-like and off-shell form factors', below Eq. (TLFFVector)",
               "The fit parameters are $f_{\\rho}=\\{0.616,0.223,-0.339\\}$, and $f_{\\omega}=\\{1.011,-0.881,0.369\\}$, which account for mixing with $\\rho$ and $\\omega$ resonances.", far)
c_farf = b.cite("far-form", FAR, "arXiv:2108.05900 source, Eq. (TLFFVector)",
                "F_{1,V}^{p}(k_V^2)=\\sum_{\\rho,\\omega}\\frac{f_{\\rho,\\omega}m_{\\rho,\\omega}^2}{m_{\\rho,\\omega}^2-k_V^2-im_{\\rho,\\omega}\\Gamma_{\\rho,\\omega}}.", far)
c_m = b.cite("fkm-masses", FKM, "arXiv:0910.5589 source, Sec. 2 (space-like fit)",
             "With the choice $m_\\rho=m_\\omega=0.770$ GeV, $m_{\\rho^\\prime}=m_{\\omega^\\prime}=1.250$ GeV, $m_{\\rho^{\\prime\\prime}}=m_{\\omega^{\\prime\\prime}}=1.450$ GeV", fkm)
c_g = b.cite("fkm-widths", FKM, "arXiv:0910.5589 source, Sec. 3 (time-like region)",
             "We took $\\Gamma_\\rho=0.150$ GeV, $\\Gamma_\\omega=0.0085$ GeV, $\\Gamma_{\\rho^\\prime} = \\Gamma_{\\omega^\\prime} =0.300$ GeV, $\\Gamma_{\\rho^{\\prime\\prime}} = \\Gamma_{\\omega^{\\prime\\prime}} = 0.500$ GeV.", fkm)
c_c = b.cite("fkm-cpn", FKM, "arXiv:0910.5589 source, Sec. 2",
             "They were fitted and are equal to  $c^p=0.463$ GeV$^{-2}$ and $c^n=-0.297$ GeV$^{-2}$.", fkm)
c_mult = b.cite("fkm-multiplicative", FKM, "arXiv:0910.5589 source, Eq. (4)",
                "F_1^N(Q^2) = \\frac{F_1^N(0)+c^N Q^2}{(1+\\frac{Q^2}{m^2_V})(1+\\frac{Q^2}{m^2_{V^\\prime}})(1+\\frac{Q^2}{m^2_{V^{\\prime\\prime}}})},", fkm)
c_iso = b.cite("fkm-isospin", FKM, "arXiv:0910.5589 source, Eq. (5)",
               "F_{1,2}^\\rho(Q^2) = \\frac{F_{1,2}^p(Q^2)-F_{1,2}^n(Q^2)}{2},~~~F_{1,2}^\\omega(Q^2) = \\frac{F_{1,2}^p(Q^2)+F_{1,2}^n(Q^2)}{2}~", fkm)
c_n = b.cite("fkm-norm", FKM, "arXiv:0910.5589 source, Eq. (2)",
             "F_1^p(0) = 1,~~~F_2^p(0) = 1.79,~~~F_1^n(0) = 0,~~~F_2^n(0) = -1.92~.", fkm)
c_dnv = b.cite("dnv-fig", DNV, "arXiv:1609.01770 source, figure brem_form.pdf (saved: sources/arxiv/1609.01770/brem_form.pdf), caption; "
               "read by extracting the vector path of the curve (axes: q2 linear 0..1 GeV^2, |F_{1,p}| logarithmic 1..100)",
               "The timelike form factor $F_{1,p}(q^2)$ from \\cite{Faessler:2009tn}. The resonant enhancement around the $\\rho/\\omega$ region is not fully resolved in the fit.", dnv)
c_dnvb = b.cite("dnv-baryonic", DNV, "arXiv:1609.01770 source, bremsstrahlung section",
                "For the baryonic portal, we retain only the isoscalar components", dnv)
c_f5 = b.cite("far-fig5", FAR, "arXiv:2108.05900 source, Fig. diffsplitVector, top-left panel (saved: sources/arxiv/2108.05900/Brem_Prob_Vector_Elastic_120GeV_0.5GeV_5mrad.pdf); "
              "curves read from the vector paths: grey dashed 'Modified W.W. Approx.', red dash-dotted 'Quasi-real Approx. ISR'",
              "The splitting probability for the proton to emit a dark vector with $m_V=0.5~\\gev$ as a function of energy (left) and radiated angle (right), corresponding to beam energies $E_{\\rm beam}=120~\\gev$ and $\\sqrt{s}=14~\\tev$.", far)
c_f5b = b.cite("far-fig5-ff", FAR, "arXiv:2108.05900 source, Sec. 'Results and comparisons'",
               "The form factor at the radiation vertex, as defined in Eq.~(\\ref{FormFactor}), is used in all approaches except for the modified WW approximation, where following \\cite{Feng:2017uoz} we use only a time-like form factor but restrict the transverse momentum of the radiated dark vector, $p_T < 1~\\gev$.", far)
c_f1 = b.cite("far-fig1", FAR, "arXiv:2108.05900 source, Fig. Production120GeV, left panel (saved: sources/arxiv/2108.05900/DarkVector_CrossSection_Comparison_120GeV_50mrad.pdf), grey dashed curve",
              "In the vector case, the dashed grey curve uses the modified WW approximation of \\cite{Blumlein:2013cua} with a cut on transverse momentum $p_T<1~\\gev$", far)
c_bb = b.cite("bb-splitting", BB, "arXiv:1311.3870 source, Eq. (MAT1) and (MAT1pt)",
              "The $p_\\perp^2$-integral in (\\ref{eq:MAT1}) is regularized by both masses $m_{\\gamma'}$ and $M$ individually. It is given by", bb)
fr, fo = [0.616, 0.223, -0.339], [1.011, -0.881, 0.369]
ms = [0.770, 1.250, 1.450]
gr, go = [0.150, 0.300, 0.500], [0.0085, 0.300, 0.500]
params = {}
for i in range(3):
    params[f"c_{i+1}"] = {"value": fr[i], "cite": c_far}
    params[f"m_{i+1}"] = {"value": ms[i], "cite": c_m}
    params[f"Gamma_{i+1}"] = {"value": gr[i], "cite": c_g}
for i in range(3):
    params[f"c_{i+4}"] = {"value": fo[i], "cite": c_far}
    params[f"m_{i+4}"] = {"value": ms[i], "cite": c_m}
    params[f"Gamma_{i+4}"] = {"value": go[i], "cite": c_g}
# order parameters c, m, Gamma per index for readability
params = {k: params[k] for i in range(1, 7) for k in (f"c_{i}", f"m_{i}", f"Gamma_{i}")}
T = "tools/hadrons/tests/test_bremsstrahlung.py::"
entry = {
    "format": "heptapod-hadronic/1", "id": "proton-f1-timelike-vmd", "version": "1.0.0",
    "kind": "timelike_ff",
    "process": "p -> p V* (timelike), Dirac form factor F_1^p(q2) = F^rho + F^omega, extended VMD below the N Nbar threshold",
    "variable": {"name": "q2", "unit": "GeV^2", "min": 0.0, "max": 4.0, "outside": "refuse"},
    "parametrisation": {"form": "vmd", "isospin": {"isovector": [1, 2, 3], "isoscalar": [4, 5, 6]}},
    "parameters": params,
    "normalisation": {"value": 1.0, "cite": c_n},
    "alternatives": [],
    "validation": [
        {"quantity": "|F_1^p(0)| (the coefficients sum to 0.999; the constant widths in the denominators give F(0) = 1.009 - 0.013i)",
         "value": 1.0, "error": 0.0, "tolerance": 0.01, "tolerance_rationale": "the printed coefficients sum to 0.999 and the constant widths shift F(0) by 0.9%; this is the model as written, not a fit error",
         "cite": c_n, "test": T + "test_timelike_record_normalisation_and_fkm_partial_fractions"},
        {"quantity": "each coefficient c_i equals the residue of FKM's multiplicative form, (1/2)(1 - c m_i^2) prod_{j != i} m_j^2/(m_j^2 - m_i^2), "
                     "c = c^p - c^n (rho) or c^p + c^n (omega); value: c_1", "value": 0.616, "error": 0.0, "tolerance": 0.002, "tolerance_rationale": "the printed coefficients have three decimals",
         "cite": [c_c, c_mult, c_iso, c_m], "test": T + "test_timelike_record_normalisation_and_fkm_partial_fractions"},
        {"quantity": "|F_1^p(q2)| over 0 < q2 < 1 GeV^2 (1282 points) against the curve of deNiverville et al. 2017, tolerance relative "
                     "(value: the curve's peak, at q2 = 0.5930 GeV^2)",
         "value": 94.48, "error": 0.0, "tolerance": 0.01, "tolerance_rationale": "line width and axis calibration of the vector figure; the curve and the record agree to 0.1% at every point",
         "cite": c_dnv, "test": T + "test_timelike_record_reproduces_deniverville_curve"},
        {"quantity": "proton bremsstrahlung dP/(dE_V dcos theta_V)/eps^2 at E_beam = 120 GeV, m_V = 0.5 GeV, theta_V = 5 mrad, the modified-WW "
                     "(Blumlein-Brunner) curve of FAR 2022 at its 20 points, 10 < E_V < 105 GeV, tolerance relative "
                     "(value: the curve at E_V = 54.56 GeV); computed by tools/hadrons/bremsstrahlung.py with this record, "
                     "splitting blumlein_brunner and cross_section far2022_total",
         "value": 1.450, "error": 0.0, "tolerance": 0.03, "tolerance_rationale": "FAR 2022 do not tabulate the curve; 3% covers the figure reading and the O(m/E) choices of the reduced invariant and kinematics, the largest observed deviation is 1.4%",
         "cite": [c_f5, c_f5b, c_bb], "test": T + "test_flux_reproduces_far2022_splitting_curve"},
        {"quantity": "sigma(p p -> V X)/eps^2 in mb for E_beam = 120 GeV, theta_V < 50 mrad, pT < 1 GeV, modified-WW curve of FAR 2022 Fig. 1, "
                     "0.25 < m_V < 2 GeV (all 45 drawn points), tolerance relative (value: the curve at its peak, m_V = 0.770 GeV); the z range of the figure is not "
                     "stated, the tool's 20% validity conditions are used",
         "value": 1530.0, "error": 0.0, "tolerance": 0.10, "tolerance_rationale": "the z range and grid of the figure are not stated; with the 20% validity conditions the deviation is -9% at 0.25 GeV, -3% at the peak and within +8% above 1.2 GeV",
         "cite": [c_f1, c_bb], "test": T + "test_flux_reproduces_far2022_cross_section_curve"},
    ],
    "notes": ("Faessler, Krivoruchenko, Martemyanov 2010 extended VMD: rho, rho', rho'' and omega, omega', omega'' with "
              "degenerate masses [fkm-masses] and the widths of [fkm-widths]; the per-resonance coefficients are those written "
              "out in Foroughi-Abari and Ritz 2022 [far-coefs] (the residues of FKM's multiplicative form, checked in the "
              "validation). Parameters 1-3 are the isovector (rho) family and 4-6 the isoscalar (omega) family "
              "(parametrisation.isospin); F^rho and F^omega are the matrix elements of (ubar u - dbar d)/2 and "
              "(ubar u + dbar d)/6, each normalised to 1/2 at q2 = 0 [fkm-isospin, fkm-norm], so a vector with quark "
              "couplings g_u, g_d couples to the proton with (g_u - g_d) F^rho + 3 (g_u + g_d) F^omega [dnv-baryonic for "
              "the baryonic case]. The fit does not resolve rho and omega (deNiverville 2017 [dnv-fig]); no phi family; "
              "no data-driven uncertainty exists below the N Nbar threshold (data_availability.md, D), so parameter errors "
              "are omitted. Domain 0 <= q2 <= 4 GeV^2 (m_V <= 2 GeV, the range of the bremsstrahlung studies); refused "
              "outside. The FAR figure files and the Blumlein-Brunner source are kept for the bremsstrahlung validation "
              "entry, which uses this record."),
}
b.write(entry)
print("ok")
