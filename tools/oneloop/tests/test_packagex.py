"""
# test_packagex.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

ComputeLoopIntegral (FeynCalc TID + Package-X LoopRefine) against textbook
closed forms and against LoopTools. Needs Mathematica with FeynCalc and
packagex_path; the LoopTools comparisons need looptools_path too. Each
test runs Mathematica once, serially.

References:
  [Denner]  A. Denner, Fortschr. Phys. 41 (1993) 307 [arXiv:0709.1075], sect. 4.
  [Djouadi] A. Djouadi, Phys. Rept. 457 (2008) 1 [hep-ph/0503172], eq. (2.18).
  [BD]      W. Beenakker, A. Denner, Nucl. Phys. B338 (1990) 349 (soft C0).
  [PaX]     H. Patel, CPC 197 (2015) 276 [arXiv:1503.01469].
"""

import json
import math
from pathlib import Path

import pytest
import sympy as sp

from tools.oneloop.looptools import Settings
from tools.oneloop.pvexpr import PVExpr, evaluate_closed_form, from_mathematica, parse
from tools.oneloop.tests.test_pvexpr import b0_feynman, f_tau


def compute(packagex, tmp_path, **kw):
    from tools.oneloop import ComputeLoopIntegral
    ws, path = packagex
    out = json.loads(ComputeLoopIntegral(base_directory=str(tmp_path), wolframscript_path=ws,
                                         packagex_path=path, **kw)._run())
    assert out.get("status") == "ok", out
    return out


def closed(out, key="closed_form"):
    """The closed form (or the finite part) in full, from the result file."""
    full = json.loads(Path(out["file"]).read_text())
    return parse(full["closed_form"]["sympy"] if key == "closed_form" else full[key])


def test_b0_closed_form_three_regions(packagex, tmp_path):
    """numerator 1, two propagators: B0(pp; m0^2, m1^2), checked below, near and
    above threshold against the Feynman-parameter integral [Denner]. Pins the
    i pi^2 that FeynCalc's TID carries, and Package-X's DiscB [PaX]."""
    out = compute(packagex, tmp_path, propagators=[["q", "m0"], ["q + p", "m1"]],
                  invariants={"p.p": "pp"})
    assert out["uv_pole"] == "1" and out["ir_poles"] == {"eps^-1": "0", "eps^-2": "0"}
    fin = closed(out, "finite")
    for pp in (1.1, 3.999, 7.9):
        v = evaluate_closed_form(fin, {"pp": pp, "m0": 1.5, "m1": 0.5, "mu2": 1.0})
        assert abs(v - b0_feynman(pp, 2.25, 0.25)) < 1e-10


def test_c0_h_to_gamma_gamma(packagex, tmp_path):
    """C0(0, 0, mh^2; mt^2, mt^2, mt^2) = -(2/mh^2) f(tau) [Djouadi], below and
    above the top threshold."""
    out = compute(packagex, tmp_path, propagators=[["q", "mt"], ["q + p1", "mt"], ["q + p1 + p2", "mt"]],
                  invariants={"p1.p1": "0", "p2.p2": "0", "p1.p2": "mh^2/2"})
    e = closed(out)
    for mh in (1.5, 3.1):
        v = evaluate_closed_form(e, {"mh": mh, "mt": 1.0, "mu2": 1.0})
        assert abs(v - (-2 / mh ** 2) * f_tau(4 / mh ** 2)) < 1e-12


def test_rank_two_triangle_against_looptools(packagex, looptools, tmp_path):
    """int (q.p1)(q.p2) / (D0 D1 D2), propagators q, q+p1, q+p1+p2 with three
    masses, three ways:
      - the closed form (TID, then Package-X);
      - the PV decomposition (pvexpr) evaluated by LoopTools;
      - LoopTools' own tensor coefficients, contracted by hand in the k_i basis
        (k1 = p1, k2 = p1+p2): (p1.p2) C00 + sum_ij (p1.k_i)(p2.k_j) C_ij.
    The third is independent of TID and of the PaVe -> LoopTools mapping."""
    s1, s2, s12 = 0.3, 0.7, 2.5          # p1^2, p2^2, (p1+p2)^2: physical, below thresholds
    m0, m1, m2 = 1.4, 1.2, 1.7
    p1p2 = (s12 - s1 - s2) / 2
    out = compute(packagex, tmp_path, numerator="SPD[q, p1] SPD[q, p2]",
                  propagators=[["q", "m0"], ["q + p1", "m1"], ["q + p1 + p2", "m2"]],
                  invariants={"p1.p1": "s1", "p2.p2": "s2", "p1.p2": "p12"})
    pt = {"s1": s1, "s2": s2, "p12": p1p2, "m0": m0, "m1": m1, "m2": m2, "mu2": 1.0}
    cf = evaluate_closed_form(closed(out, "finite"), pt)

    pv = PVExpr.read(out["pv_decomposition"]["file"])
    via_pv = looptools.evaluate(pv, pt)

    args = [s1, s2, s12, m0 ** 2, m1 ** 2, m2 ** 2]
    names = ["C00", "C11", "C12", "C22"]
    c = dict(zip(names, (v.finite for v in looptools.integrals(
        [{"function": n, "args": args} for n in names]))))
    p1k = [s1, s1 + p1p2]                       # p1.k1, p1.k2
    p2k = [p1p2, p1p2 + s2]                     # p2.k1, p2.k2
    by_hand = p1p2 * c["C00"] + sum(p1k[i] * p2k[j] * c[f"C{min(i, j) + 1}{max(i, j) + 1}"]
                                    for i in range(2) for j in range(2))
    assert abs(via_pv.finite - by_hand) < 1e-12
    assert abs(cf - by_hand) < 1e-10
    # UV pole: p1.p2 * C00's 1/4, exact
    assert sp.simplify(parse(out["uv_pole"]) - sp.Symbol("p12") / 4) == 0


def test_rank_two_triangle_against_feynhelpers(packagex, tmp_path):
    """The same integral through FeynHelpers' PaXEvaluate, an independent
    implementation of the PaVe -> Package-X conversion. Skips unless
    packagex_path is FeynHelpers' copy of OneLoop.m."""
    ws, path = packagex
    fh = Path(path).resolve()
    fh = fh.parent if fh.name == "OneLoop.m" else fh
    fh = fh.parents[1]
    if not (fh / "FeynHelpers.m").is_file():
        pytest.skip("packagex_path is not inside FeynHelpers")
    from tools.wolfram.wolfram_runner import WolframRunner
    code = f'''$FeynCalcStartupMessages = False; Needs["FeynCalc`"];
With[{{root = "{fh.parents[1]}", f = "{fh / 'FeynHelpers.m'}"}},
  BeginPackage["FeynCalc`"]; FCDeclareHeader[f]; Block[{{$FeynCalcDirectory = root}}, Get[f]]; EndPackage[]];
FCClearScalarProducts[]; SPD[p1, p1] = s1; SPD[p2, p2] = s2; SPD[p1, p2] = p12;
r = PaXEvaluate[TID[SPD[q, p1] SPD[q, p2] FAD[{{q, m0}}, {{q + p1, m1}}, {{q + p1 + p2, m2}}], q, ToPaVe -> True]/(I Pi^2),
  PaXSubstituteEpsilon -> False, PaXC0Expand -> True];
r = r /. PaXEpsilonBar -> Eps /. {{PaXDiscB -> DiscB, PaXKallenLambda -> KallenLambda}};
Print["SYMBOLIC_RESULT[r]: ", ToString[r, InputForm]];
'''
    script = tmp_path / "fh.wl"
    script.write_text(code)
    res = WolframRunner(ws, timeout_sec=300).run_script(str(script))
    fhv = from_mathematica(res.parsed_results["symbolic"]["r"], replacements={"ScaleMu": "Mu"})
    out = compute(packagex, tmp_path, numerator="SPD[q, p1] SPD[q, p2]",
                  propagators=[["q", "m0"], ["q + p1", "m1"], ["q + p1 + p2", "m2"]],
                  invariants={"p1.p1": "s1", "p2.p2": "s2", "p1.p2": "p12"}, expand_c0=True)
    pt = {"s1": 0.3, "s2": 0.7, "p12": 0.75, "m0": 1.4, "m1": 1.2, "m2": 1.7, "mu2": 1.0}
    ours = evaluate_closed_form(closed(out, "finite"), pt)
    theirs = evaluate_closed_form(sp.expand(fhv).coeff(sp.Symbol("Delta"), 0), pt)
    assert abs(ours - theirs) < 1e-10


def test_series_of_c0(packagex, tmp_path):
    """LoopRefineSeries of C0(0, 0, mh^2; mt, mt, mt) to mh^4: the Taylor series
    of -(2/mh^2) arcsin^2(mh/(2 mt)) [Djouadi], arcsin^2 x = x^2 + x^4/3 + 8x^6/45,
    i.e. -1/(2 mt^2) - mh^2/(24 mt^4) - mh^4/(180 mt^6)."""
    out = compute(packagex, tmp_path, propagators=[["q", "mt"], ["q + p1", "mt"], ["q + p1 + p2", "mt"]],
                  invariants={"p1.p1": "0", "p2.p2": "0", "p1.p2": "mh^2/2"},
                  series={"variable": "mh", "point": "0", "order": 4})
    mh, mt = sp.symbols("mh mt", positive=True)
    expected = -1 / (2 * mt ** 2) - mh ** 2 / (24 * mt ** 4) - mh ** 4 / (180 * mt ** 6)
    got = closed(out).subs({sp.Symbol("mh"): mh, sp.Symbol("mt"): mt})
    assert sp.simplify(got - expected) == 0


def test_four_point_returns_its_decomposition(packagex, tmp_path):
    out = compute(packagex, tmp_path, propagators=[["q", "m"], ["q + p1", "m"], ["q + p1 + p2", "m"],
                                                   ["q + p1 + p2 + p3", "m"]], name="box")
    # the decomposition is a result: "ok" with a note, not "refused"
    assert out["status"] == "ok" and out["closed_form"] is None and "EvaluateOneLoopNumeric" in out["note"]
    assert PVExpr.read(out["pv_decomposition"]["file"]).functions_present() == ["D0"]


def test_soft_c0_ir_pole_and_finite_part(packagex, looptools, tmp_path):
    """The soft C0 (photon between on-shell legs, p1^2 = (p1+p2)^2 = m^2, p2^2 = s)
    in dimensional regularisation: its 1/eps pole is -x log x/(m^2 (1 - x^2))
    [BD], all of it IR; its finite part agrees with LoopTools' at lambda^2 = 0,
    so Package-X's and LoopTools' IR conventions coincide for single poles."""
    m2, s = 1.3, -2.7
    out = compute(packagex, tmp_path, propagators=[["q", "0"], ["q + p1", "m"], ["q + p1 + p2", "m"]],
                  invariants={"p1.p1": "m^2", "p2.p2": "ss", "p1.p2": "-ss/2"}, expand_c0=True)
    assert out["uv_pole"] == "0"
    pt = {"m": math.sqrt(m2), "ss": s, "mu2": 1.0}
    beta = math.sqrt(1 - 4 * m2 / s)
    x = (beta - 1) / (beta + 1)
    ir = evaluate_closed_form(parse(out["ir_poles"]["eps^-1"]), pt)
    assert abs(ir - (-x * math.log(x) / (m2 * (1 - x * x)))) < 1e-12
    lt = looptools.integrals([{"function": "C0", "args": [m2, s, m2, 0, m2, m2]}], Settings(lam=0.0))[0]
    assert abs(evaluate_closed_form(closed(out, "finite"), pt) - lt.finite) < 1e-10


def test_bad_input_is_refused(packagex, tmp_path):
    from tools.oneloop import ComputeLoopIntegral
    ws, path = packagex
    out = ComputeLoopIntegral(base_directory=str(tmp_path), wolframscript_path=ws, packagex_path=path,
                              propagators=[["p1", "m"]])._run()
    assert "loop momentum" in out


def test_series_in_several_scales_and_the_cache(packagex, tmp_path):
    """series scale [p1, p2]: both -> lambda p, to first order in lambda:
    B0(p1; M^2, M^2) + B0(p2; M^2, M^2) = 2 (Delta - log(M^2/mu^2))
    + (p1 + p2)/(6 M^2) + O(lambda^2) [Denner, (4.23) expanded]. The second
    call is answered from the cache."""
    from tools.oneloop import EvaluateOneLoop
    ws, path = packagex
    f = PVExpr.from_sympy(sp.sympify("B0(p1, M**2, M**2) + B0(p2, M**2, M**2)", locals={"B0": sp.Function("B0")})).write(
        tmp_path / "b0.pvexpr.json")

    def run():
        return json.loads(EvaluateOneLoop(base_directory=str(tmp_path), wolframscript_path=ws, packagex_path=path,
                                          pvexpr_file=f, series={"scale": ["p1", "p2"], "order": 1},
                                          name="b0heavy")._run())
    out = run()
    assert out["status"] == "ok" and out["cached"] is False, out
    fin = parse(json.loads(Path(out["file"]).read_text())["finite"])
    assert "hplam" not in str(fin)
    for pt in ({"p1": 30.0, "p2": 50.0, "M": 400.0, "mu2": 7.0}, {"p1": -80.0, "p2": 3.0, "M": 250.0, "mu2": 1.0}):
        ref = -2 * math.log(pt["M"] ** 2 / pt["mu2"]) + (pt["p1"] + pt["p2"]) / (6 * pt["M"] ** 2)
        assert abs(evaluate_closed_form(fin, pt) - ref) < 1e-12 * abs(ref)
    again = run()
    assert again["cached"] is True and again["finite"] == out["finite"]
    bad = EvaluateOneLoop(base_directory=str(tmp_path), wolframscript_path=ws, packagex_path=path, pvexpr_file=f,
                          series={"scale": ["mq"], "order": 1})._run()
    assert "not symbols of this pvexpr" in bad
