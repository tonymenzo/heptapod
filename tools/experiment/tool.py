"""
# tool.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Experiment descriptions, the crude screen and limits from yields:
CheckExperimentTool, ScreenExperimentTool, LimitFromYieldsTool.
"""

import json
import os
from typing import Any, Dict, List, Optional

from orchestral.tools.base.tool import BaseTool
from orchestral.tools.base.field_utils import RuntimeField, StateField


class _Paths(BaseTool):
    base_directory: str = StateField(
        default=".", description="Base directory for safe path resolution"
    )

    def _inside(self, rel):
        base = os.path.realpath(self.base_directory)
        full = os.path.realpath(os.path.join(base, rel))
        if full != base and not full.startswith(base + os.sep):
            return None
        return full


class CheckExperimentTool(_Paths):
    """
    Check an experiment description (heptapod-experiment/1): the fields, the
    efficiency and resolution tables' shapes, the regions' volumes, that
    every object, trigger, region and background cites a source listed in
    the citations or gives a rationale; the misidentification rates (from
    jet or e, to gamma or e, the rate in [0, 1] and its uncertainty, the
    working point, a cite and a rationale for each); and for its signatures (published or
    designed analyses), the cut vocabulary, the implementation and its
    backend, the published background per bin, and a calibration for each.
    With the description's directory, every file it names is checked against
    its SHA-256.

    Input:
        experiment: a shipped description, "<id>" or "<id>@<version>".
        experiment_path: your own description (entry.json, in its directory
            when it names files), relative to base_directory.

    Output (JSON): ok, the description's id@version, its signatures, and the
    problems found.
    """

    experiment: str = RuntimeField(default="", description="Shipped description: <id> or <id>@<version>")
    experiment_path: str = RuntimeField(default="", description="Your own description, relative to base_directory")
    experiments_path: Optional[str] = StateField(default=None, description="Data directory with experiments/ and backgrounds/")

    def _run(self) -> str:
        from . import format as fmt
        from . import library as lib

        if bool(self.experiment) == bool(self.experiment_path):
            return self.format_error(error="One Experiment", reason="give experiment or experiment_path")
        try:
            if self.experiment:
                path = str(lib.find_entry(self.experiment, self.experiments_path) / "entry.json")
            else:
                path = self._inside(self.experiment_path)
                if path is None:
                    return self.format_error(error="Access Denied", reason="the path escapes base_directory")
            with open(path) as fh:
                spec = json.load(fh)
        except (OSError, ValueError) as exc:
            return self.format_error(error="Read Failed", reason=str(exc))
        problems = fmt.check(spec, os.path.dirname(path))
        return json.dumps({"ok": not problems, "experiment": f"{spec.get('id')}@{spec.get('version')}",
                           "signatures": [x.get("id") for x in spec.get("signatures") or []],
                           "problems": problems})


class ScreenExperimentTool(_Paths):
    """
    Screen a signal against an experiment: in each of the experiment's
    regions, how much of the signal it would record in a final state, how
    much SM background shares that final state, and whether the signal is
    visible, invisible or marginal. A crude estimate, meant to be wrong by a
    stated factor; a marginal result is taken further with a published
    analysis or a detector simulation.

    The experiment is a description in the format heptapod-experiment/1
    (CheckExperiment): its exposure, its objects with their thresholds,
    efficiencies and resolutions, its triggers, and its regions (prompt,
    displaced, far), each a decay volume with its own response. The same
    description serves every final state.

    HEPTAPOD ships descriptions of ATLAS, CMS, LHCb, Belle II, FASER and
    NA62 at their recorded exposures, each citing its sources; name one with
    `experiment` (call with neither experiment nor experiment_path to list
    them). Where the experiment has a background library (Standard Model
    samples for its common final states), the samples that serve the final
    state are taken from the background store, each checked against its
    SHA-256. Or give your own description with `experiment_path`, and your
    own samples with `backgrounds`. Your samples are added to the library's
    and pass the same steps; a final state the library does not serve is
    screened against your samples alone. Where the library's final states
    that serve the signal all require fewer of some object than the signal
    has (four muons for a six-muon signal), the result says that no library
    final state matches the signal's multiplicity
    (library.multiplicity_shortfall, the note and the regions' warnings):
    the samples were chosen for the smaller final state, and processes that
    make the signal's may be missing; supply them as your own samples.

    Events are screened in the experiment's laboratory frame. For unequal
    beams (Belle II), a file generated in the c.m. frame (equal beams, as
    MadGraph with ebeam1 = ebeam2) is boosted to it, turned first so that
    the description's beam 1 is along +z; signal_frame (and frame on a
    background sample) says what was done. A file with other beams is
    refused.

    For each region, and each proper decay length of a long-lived particle:
    truth-level objects with the region's response; the probability that the
    long-lived particles decay in the region's volume; the triggers; the final
    state at the experiment's thresholds (or those object_thresholds sets);
    the selection (mass windows and bounds, MET and HT bounds). The
    background passes the same steps: the simulated SM samples in the final
    state (prompt regions), or the region's stated background (displaced and
    far regions). In prompt regions, jets (and electrons) are misidentified
    as photons and electrons at the description's misidentification rates
    (its misidentification block, each rate with its working point, source
    and uncertainty): each event is weighted by the probability of each way
    its jets can supply the objects the final state lacks, so a gamma gamma
    + jets sample serves a four-photon final state without random sampling.
    Each background sample reports events_genuine and events_with_fakes,
    with the range of the latter when the rates move by their uncertainties
    (fakes_rel_unc), and each region background_fakes (the summed part, its
    fraction and range) and a warning. The rates are uncertain by factors of
    a few, so where the misidentified part dominates set background_rel_unc
    to cover it. A description without rates warns that such backgrounds
    are missing. The rates follow the identification working point chosen
    per object (object_thresholds working_point), each with its own
    efficiency and rates. Where the final state can need two or more
    misidentified objects per event and no sample supplies (or resolves,
    with at least 10 selected events) the events that need that many, such
    as multijet for four photons, background_fakes.incomplete lists the
    counts, the region warns and is marked background_lower_bound: the
    estimate is small because it is unsimulated, not predicted small. A simulated sample with no selected event adds nothing to
    the background estimate (background_events); its 68% CL bound, which
    measures the sample's size and not the background, is reported apart
    (background_zero_count_bounds, rate_limits.with_zero_count_bounds). Published backgrounds enter as samples with "events".
    With `background_free=True` no background is counted and each region is
    marked `background_assumed_zero`: the zero-background bound, an optimistic
    estimate. Without it, a region with neither samples nor a stated
    background is an error.

    The rate limit (the threshold events over the exposure and the
    efficiency) does not depend on the couplings, so one screen per mass and
    lifetime serves a whole coupling scan: a point is visible where its rate
    exceeds the limit.

    A first-pass reach estimate for a signature:
      - selection: a window per resonance in the decay chain, with pairing
        among like objects, and one on the parent, e.g. for a parent of
        mass M decaying to two states of mass m, one to (a, a) and one to
        (b, b): [{"id": "x1", "objects": {"a": 2}, "mass_gev": m},
        {"id": "x2", "objects": {"b": 2}, "mass_gev": m},
        {"id": "parent", "of": ["x1", "x2"], "mass_gev": M}]; add upper
        bounds where the signal has no peak (a visible mass below m, MET
        below a value) rather than leaving the background unbounded.
      - backgrounds: the main backgrounds of the final state as your own
        samples where the library lacks them (or lacks the final state),
        each normalised to its cross section with the source cited.
      - the result: read rate_limits.with_uncertainty and
        rate_limits.stat_only together (the stated uncertainty dominates
        when S/B at the statistics-only limit is below it, and the region
        warns), background_zero_count_bounds and
        rate_limits.with_zero_count_bounds (the limit if the samples with no
        selected event were at their bounds), and statistics_limited, the
        zero-count bounds and the samples with few selected events;
        rate_limits.resolved_* is the limit without the few-count samples,
        and statistics_limited's samples say how many events would resolve
        them.
      - a check of size: set an open published result for a similar final
        state beside the estimate; a screen far from it in either direction
        has a missing cut, background or efficiency to find.

    Input:
        experiment: a shipped description, "<id>" (its latest version) or
            "<id>@<version>".
        experiment_path: your own description, relative to base_directory.
        signal_path: the signal events (HepMC3 or JSONL with store "full";
            LHE when no long-lived particle needs a decay record).
        final_state: the minimum count of each object, e.g. {"mu": 4},
            {"gamma": 2}, {"l": 2, "jet": 2}, {"met": 1}.
        at_most: the maximum count of objects, for a low-multiplicity or
            vetoed selection, e.g. {"gamma": 1, "track": 0} with final_state
            {"gamma": 1, "miss": 1} for a single photon and nothing else, or
            {"track": 2} with {"mu": 2} for two muons and no other track.
        signal_rate: the theory's rate at the point (pb for a collider, or
            per count of the exposure: a branching ratio per produced
            parent); with it, the signal events, their ratio to the threshold
            and a class. Leave it out for the rate limit alone: a placeholder
            rate gives a class that means nothing.
        resonance: {"mass_gev", "objects" (default: the final state's),
            "width_gev", "window_sigma" (default 2)}: one window on the
            leading objects; a selection of one constraint with pairing
            "leading". Give resonance or selection, not both.
        selection: a list of constraints, all required. A mass constraint
            is {"id", "objects" (kinds with multiplicity: ["mu", "mu"] or
            {"mu": 2}), "of" (ids of earlier mass constraints whose objects
            it includes, for a parent), and either "mass_gev" (a window of
            window_sigma, default 2, times the mass resolution, with
            "width_gev"; "mass_resolution" replaces the relative resolution)
            or "min_gev" / "max_gev" (bounds)}. A quantity constraint is
            {"quantity": "met" or "ht", "min_gev", "max_gev"}. Each object
            is used once.
        pairing: "best" (default): an event passes when some assignment of
            its objects (the leading six of each kind) satisfies every
            constraint; "leading": each constraint takes the leading unused
            objects in turn.
        object_thresholds: replace an object's acceptance for this screen,
            e.g. {"gamma": {"pt_min": 15}, "b-jet": {"pt_min": 20,
            "abs_eta_max": 2.5}} (pt_min, p_min, e_min, abs_eta_max,
            abs_eta_min, eta_min, eta_max); efficiencies, resolutions and
            triggers stay the description's. Also "working_point": one of
            the object's identification working points (its efficiency and
            misidentification rates replace the default's, e.g. {"gamma":
            {"working_point": "loose"}}; a call with neither experiment nor
            experiment_path lists them, the default first), and
            "isolation": {"max_gev", "max_rel"}, the scalar pT sum of the
            visible particles within 0.3 of an e, mu or gamma at most
            max_gev + max_rel * pT (genuine objects only; a misidentified
            object's rate stands for its isolation). Recorded in the result.
        llp: {"pids": [...], "ctau_mm": [...], "require": "all" or "one"
            (default all)}: the long-lived particles and the proper decay
            lengths to screen.
        backgrounds: the SM samples in the final state, added to the
            library's for a shipped description: {"id", "path" (event
            file in a format the screen reads: HepMC3, JSONL, LHE or a
            truth-objects file), "cross_section_pb", "cite" (the source of
            the cross section), "k_factor", "n_events", "n_generated" (the
            events generated for the cross section, when the file keeps
            only part of them), "generator_cuts" (recorded), "reach"} for a
            simulated sample, or {"id", "events", "cite"} for a published
            one. Each is marked user-supplied in the composition. reach is
            {"mass_min_gev", "mass_max_gev"}, the invariant mass the
            products of the sample's hard scattering can have (a generated
            mass slice); a sample with no selected event counts at its 68%
            CL bound, or as zero when a mass constraint lies outside its
            reach.
        background_rel_unc: the relative background uncertainty (default
            0.3); the statistics-only limit is always given beside it.
        marginal_factor: the band around the threshold that is marginal
            (default 3).
        regions: screen only these region ids.
        n_events: read at most this many signal events.
        output_path: where to write the full result.

    Output (JSON): the experiment (id, version, the description's SHA-256)
    and, for a library, the final states used, its limitations and the
    backgrounds it quotes rather than simulates, and
    multiplicity_shortfall where no library final state matches the
    signal's multiplicity; signal_frame; for each region, the background
    estimate (background_events) and its composition (each sample library
    or user-supplied, with its SHA-256 or path, selected events and events
    per generated event; zero_count with bound_events_68, and few_count
    marked), background_zero_count_bounds (the summed 68% CL bounds of the
    samples with no selected event, not in the estimate), statistics_limited
    (the zero-count bounds and the samples with fewer than 10 selected
    events, each with the generated events that would resolve it, and
    whether they dominate), background_events_resolved, the threshold
    events with and without the uncertainty, with the zero-count bounds
    added and without the few-count samples (thresholds), the mass window (window_gev, for a resonance) and each
    constraint's range (selection_gev), the object thresholds changed,
    warnings, the triggers that fired, and per lifetime the efficiency, its
    statistical uncertainty, the threshold events, the rate limit (all the
    background, with the uncertainty) and rate_limits (with_uncertainty,
    stat_only, with_zero_count_bounds, resolved_with_uncertainty,
    resolved_stat_only), and with a
    signal rate the signal events, ratio, significance and class; the rules
    applied.
    """

    experiment: str = RuntimeField(default="", description="Shipped description: <id> or <id>@<version>")
    experiment_path: str = RuntimeField(default="", description="Your own description, relative to base_directory")
    signal_path: str = RuntimeField(default="", description="Signal events, relative to base_directory")
    final_state: Dict[str, int] = RuntimeField(default={}, description="Minimum count of each object, e.g. {'mu': 4}")
    at_most: Optional[Dict[str, int]] = RuntimeField(default=None, description="Maximum count of objects, e.g. {'gamma': 1, 'track': 0}")
    signal_rate: Optional[float] = RuntimeField(default=None, description="Signal rate: pb, or per count of the exposure")
    resonance: Optional[Dict] = RuntimeField(default=None, description="{'mass_gev', 'objects', 'width_gev', 'window_sigma'}")
    selection: Optional[List[Dict]] = RuntimeField(default=None, description="Constraints, all required: mass {'id', 'objects' (['mu','mu'] or {'mu': 2}), 'of' (earlier ids), 'mass_gev' (window; 'width_gev', 'window_sigma', 'mass_resolution') or 'min_gev'/'max_gev'}, or {'quantity': 'met'|'ht', 'min_gev', 'max_gev'}")
    pairing: str = RuntimeField(default="best", description="'best': some assignment of objects satisfies every constraint; 'leading': leading unused objects in turn")
    object_thresholds: Optional[Dict[str, Dict[str, Any]]] = RuntimeField(default=None, description="Acceptance, identification working point and isolation per object for this screen, e.g. {'gamma': {'pt_min': 15, 'working_point': 'loose', 'isolation': {'max_rel': 0.05}}}")
    llp: Optional[Dict] = RuntimeField(default=None, description="{'pids', 'ctau_mm', 'require'}")
    backgrounds: List[Dict] = RuntimeField(default=[], description="Your SM samples: {'id','path','cross_section_pb','cite','k_factor','n_generated','generator_cuts','reach'} or {'id','events','cite'}")
    background_rel_unc: float = RuntimeField(default=0.3, description="Relative background uncertainty; the stat-only limit is given beside it")
    background_free: bool = RuntimeField(default=False, description="Screen with zero background in every region, e.g. for an experiment without a background library or a deliberately background-free estimate; the result marks each region background_assumed_zero")
    marginal_factor: float = RuntimeField(default=3.0, description="Factor around the threshold that is marginal")
    regions: List[str] = RuntimeField(default=[], description="Screen only these regions")
    n_events: Optional[int] = RuntimeField(default=None, description="Read at most this many signal events")
    output_path: Optional[str] = RuntimeField(default=None, description="Where to write the result JSON")
    background_store: Optional[str] = StateField(default=None, description="Directory holding the libraries' event files")
    experiments_path: Optional[str] = StateField(default=None, description="Data directory with experiments/ and backgrounds/")

    def _run(self) -> str:
        from . import library as lib
        from . import screen as scr

        if not self.experiment and not self.experiment_path:
            try:
                return json.dumps({"experiments": [lib.summary(i, self.experiments_path)
                                                   for i in lib.available(self.experiments_path)]})
            except (OSError, ValueError) as exc:
                return self.format_error(error="List Failed", reason=str(exc))
        if self.experiment and self.experiment_path:
            return self.format_error(error="Two Experiments", reason="give experiment or experiment_path, not both")
        if not self.signal_path or not self.final_state:
            return self.format_error(error="Missing Input", reason="signal_path and final_state are required")
        paths = [self.signal_path] + ([self.experiment_path] if self.experiment_path else []) + [
            b["path"] for b in self.backgrounds if "path" in b]
        if any(self._inside(p) is None for p in paths):
            return self.format_error(error="Access Denied", reason="a path escapes base_directory")
        out_path = self._inside(self.output_path) if self.output_path else ""
        if out_path is None:
            return self.format_error(error="Access Denied", reason="output_path escapes base_directory")
        bkgs = [dict(b, path=self._inside(b["path"])) if "path" in b else dict(b) for b in self.backgrounds]
        head = {}
        try:
            if self.experiment:
                found = lib.resolve(self.experiment, self.final_state, self.background_store, self.experiments_path)
                spec = found.pop("spec")
                unserved = found["library"] is None or not found["library"]["final_states"]
                if bkgs and unserved:
                    found["note"] = (("the description has no background library" if found["library"] is None else
                                      "no library final state serves this final state")
                                     + ": the simulated background is your samples alone")
                bkgs = [dict(b, sample="library") for b in found["backgrounds"]] + bkgs
                head = found
            else:
                with open(self._inside(self.experiment_path)) as fh:
                    spec = json.load(fh)
                head = {"experiment": {"id": spec.get("id"), "version": spec.get("version"),
                                       "sha256": lib.sha256(self._inside(self.experiment_path)),
                                       "source": self.experiment_path}}
            out = scr.screen(spec, self._inside(self.signal_path), self.final_state,
                             signal_rate=self.signal_rate, resonance=self.resonance, llp=self.llp,
                             backgrounds=bkgs, background_rel_unc=self.background_rel_unc,
                             marginal_factor=self.marginal_factor, n_events=self.n_events,
                             regions=self.regions or None, background_free=self.background_free,
                             at_most=self.at_most, selection=self.selection, pairing=self.pairing,
                             object_thresholds=self.object_thresholds)
        except (OSError, ValueError, KeyError) as exc:
            return self.format_error(error="Screen Failed", reason=str(exc),
                                     suggestion="Check the description with CheckExperiment first")
        given = {b["id"]: b for b in self.backgrounds}
        stored = {b["id"]: b for b in head.get("backgrounds", [])}
        for r in out["regions"]:
            for c in r["background"]:
                if c.get("source") == "simulated":
                    if c["id"] in given:
                        c["path"] = given[c["id"]]["path"]
                    elif c["id"] in stored:
                        c["sha256"] = stored[c["id"]]["sha256"]
        short = (head.get("library") or {}).get("multiplicity_shortfall")
        if short:
            msg = lib.multiplicity_note(short, self.final_state)
            for r in out["regions"]:
                if any(c.get("sample") == "library" for c in r["background"]):
                    r["warnings"] = [msg] + r.get("warnings", [])
        head.pop("backgrounds", None)
        out = {**out, **head}
        if out_path:
            os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
            with open(out_path, "w") as fh:
                json.dump(out, fh, indent=1)
            out["output_path"] = self.output_path
        return json.dumps(out)


_LIMIT_USAGE = ('pass yields_path (a JSON file {"bins": [{"signal": s, "background": b, "background_rel_unc": k, '
                '"observed": n}, ...], "signal_rel_unc": 0.0, "cl": 0.95, "method": "auto"}), or bins (that list '
                'inline) with signal_rel_unc, cl and method as arguments; not both')


class LimitFromYieldsTool(_Paths):
    """
    Upper limit on a signal strength from binned signal and background
    yields: the median expected limit with its +-1 and +-2 sigma bands, and
    the observed limit when every bin has an observed count. CLs, at the
    confidence level given. With discovery, also the median discovery
    significance of the signal and the strengths that give 3 and 5 sigma.

    Give the yields as a JSON file (yields_path), kept with the run as the
    record of the inputs, or inline (bins, with signal_rel_unc, cl and
    method), recorded in the result. The file holds

        {"bins": [{"signal": s, "background": b, "background_rel_unc": 0.1,
                   "observed": n}, ...],
         "signal_rel_unc": 0.0, "cl": 0.95, "method": "auto"}

    `signal` is the yield at signal strength 1 (for example sigma x BF = 1 pb
    times luminosity times efficiency, so the limit is in pb). Uncertainties
    are log-normal, each a factor (1 + k)^t with t a unit Gaussian, so k = 0.3
    is a +1 sigma factor of 1.3 (a log width ln 1.3 = 0.26, median 1, not
    mean-preserving); each bin's background uncertainty is uncorrelated, the
    signal's is common to all bins. `method`: "asymptotic" (profile
    likelihood, arXiv:1007.1727, as a pyhf model fitted with iminuit),
    "counting" (one bin, exact Poisson,
    uncertainties integrated over: hybrid CLs), or "auto" (counting for one
    bin with fewer than 10 background events, otherwise asymptotic). The
    result names the method used and why (method_used, method_reason). A
    counting band is the limit at the count at that quantile of the
    background-only count distribution (expected_counts). An asymptotic
    result with a signal-bearing bin of fewer than 3 background events
    carries a warning: its limit is too strong.

    Input:
        yields_path: the yields JSON, relative to base_directory; or
        bins: the bins inline, with signal_rel_unc, cl, method (optional).
        output_path: where to write the result JSON (optional).
        discovery: also the discovery significance.

    Output (JSON): expected, expected_bands, observed (when given), method,
    method_used, method_reason, n_bins, expected_counts (counting), warning
    (when any), discovery (when asked), fit (asymptotic and discovery: the
    pyhf and iminuit versions and the fit status; a fit that fails is an
    error, never a limit), and the yields: the file with its SHA-256, or the
    inline input.
    """

    yields_path: str = RuntimeField(default="", description="Yields JSON file, relative to base_directory (or give bins)")
    bins: Optional[List[Dict[str, Any]]] = RuntimeField(
        default=None,
        description="Inline bins, in place of yields_path: [{signal, background, background_rel_unc, observed}, ...]")
    signal_rel_unc: Optional[float] = RuntimeField(default=None, description="With inline bins: relative signal uncertainty (default 0)")
    cl: Optional[float] = RuntimeField(default=None, description="With inline bins: confidence level (default 0.95)")
    method: Optional[str] = RuntimeField(default=None, description="With inline bins: auto (default), asymptotic or counting")
    output_path: Optional[str] = RuntimeField(default=None, description="Result JSON to write, relative to base_directory")
    discovery: bool = RuntimeField(default=False, description="Also the discovery significance")

    def _run(self) -> str:
        from . import library
        from . import limits

        inline_opts = {k: v for k, v in (("signal_rel_unc", self.signal_rel_unc), ("cl", self.cl),
                                         ("method", self.method)) if v is not None}
        if bool(self.yields_path) == (self.bins is not None):
            return self.format_error(error="Invalid Yields", reason=_LIMIT_USAGE)
        if self.yields_path and inline_opts:
            return self.format_error(error="Invalid Yields",
                                     reason=f"{', '.join(inline_opts)} go in the yields file with yields_path; " + _LIMIT_USAGE)
        src = self._inside(self.yields_path) if self.yields_path else ""
        dst = self._inside(self.output_path) if self.output_path else ""
        if src is None or dst is None:
            return self.format_error(error="Access Denied", reason="a path escapes base_directory")
        try:
            if src:
                with open(src) as fh:
                    spec = json.load(fh)
            else:
                spec = {"bins": self.bins, **inline_opts}
            if not isinstance(spec, dict) or not isinstance(spec.get("bins"), list) or not spec["bins"]:
                raise ValueError('the yields need a non-empty "bins" list; ' + _LIMIT_USAGE)
            for i, b in enumerate(spec["bins"]):
                if not isinstance(b, dict) or "signal" not in b or "background" not in b:
                    raise ValueError(f'bin {i} needs "signal" and "background" (and optionally '
                                     '"background_rel_unc", "observed")')
            out = limits.limits(spec["bins"], spec.get("signal_rel_unc", 0.0), spec.get("cl", 0.95),
                                spec.get("method", "auto"))
            if self.discovery:
                out["discovery"] = limits.discovery(spec["bins"], spec.get("signal_rel_unc", 0.0))
        except limits.FitFailed as exc:
            return self.format_error(error="Fit Failed", reason=str(exc))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            return self.format_error(error="Invalid Yields", reason=str(exc))
        out["yields"] = ({"path": self.yields_path, "sha256": library.sha256(src)} if src else {"inline": spec})
        if dst:
            os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
            with open(dst, "w") as fh:
                json.dump(out, fh, indent=1)
            out["output_path"] = self.output_path
        return json.dumps(out, indent=1)
