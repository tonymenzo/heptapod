"""
# sensitivity_tool.py is a part of the HEPTAPOD package.
# Copyright (C) 2026 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Published and designed analyses applied to events, and the sensitivity
records built from them: YieldsFromSignatureTool, BuildEfficiencyMapTool,
BuildBackgroundModelTool, BuildRateLimitTableTool, ExpectedEventsTool.
"""

import json
import os
from pathlib import Path
from typing import Dict, Optional

from orchestral.tools.base.field_utils import RuntimeField, StateField

from . import sensitivity
from .tool import _Paths


def _inside(base_directory, rel):
    base = os.path.realpath(base_directory)
    full = os.path.realpath(os.path.join(base, rel))
    if full != base and not full.startswith(base + os.sep):
        return None
    return full


class YieldsFromSignatureTool(_Paths):
    """
    Apply a signature of an experiment description (a published or designed
    analysis: its selection, categories and observable) to simulated events,
    and write the yield in each bin beside the signature's published
    background: the input of LimitFromYields, plus the acceptance x
    efficiency of every category. The implementation's hash is checked
    first.

    What events_path is depends on the implementation's backend: for python
    and selection (a declared heptapod-selection/1 file), the events the
    selection reads (a generator's complete record, HepMC3 or JSONL written
    with store "full", an LHE file for a parton-level estimate, or a Delphes
    ROOT file for a selection written for it); for rivet, the YODA file of a
    Rivet run of the signature's analysis on the events (RunRivet).

    The yield in a bin is signal_pb x the description's luminosity x its
    trigger efficiency x (weighted events in the bin) / n_generated, so a
    limit from these yields is in units of signal_pb. To limit sigma x BF of
    a production process when the sample also contains decay branching
    fractions, pass their product as signal_pb. For a background sample,
    pass role "background", its cross section as signal_pb, and the process
    as label; BuildBackgroundModel combines such files.

    Input:
        experiment: a shipped description, "<id>" or "<id>@<version>".
        experiment_dir: your own description's directory (entry.json and the
            files it names), relative to base_directory.
        signature: the signature id.
        events_path: the events or the YODA file (see above).
        output_path: the yields JSON to write.
        signal_pb: the cross section the sample represents, in pb (default 1).
        n_generated: events generated, when the file holds fewer.
        role, label: signal (default) or background, and the sample's name.

    Output (JSON): the description and signature, the events file and its
    SHA-256, acc_eff per category and in total, and the yields file.
    """

    experiment: str = RuntimeField(default="", description="Shipped description: <id> or <id>@<version>")
    experiment_dir: str = RuntimeField(default="", description="Your own description's directory, relative to base_directory")
    signature: str = RuntimeField(description="Signature id")
    events_path: str = RuntimeField(description="Events, or a Rivet YODA file, relative to base_directory")
    output_path: str = RuntimeField(description="Yields JSON to write, relative to base_directory")
    signal_pb: Optional[float] = RuntimeField(default=1.0, description="Cross section the sample represents, in pb")
    n_generated: Optional[int] = RuntimeField(default=None, description="Events generated, if the file holds fewer")
    role: Optional[str] = RuntimeField(default="signal", description="signal, or background for a background sample")
    label: Optional[str] = RuntimeField(default=None, description="The sample, e.g. the background process")
    experiments_path: Optional[str] = StateField(default=None, description="Data directory with experiments/ and backgrounds/")

    def _run(self) -> str:
        from . import library
        from . import signatures

        if bool(self.experiment) == bool(self.experiment_dir):
            return self.format_error(error="One Experiment", reason="give experiment or experiment_dir")
        events, out_path = self._inside(self.events_path), self._inside(self.output_path)
        try:
            d = (str(library.find_entry(self.experiment, self.experiments_path)) if self.experiment
                 else self._inside(self.experiment_dir))
        except ValueError as exc:
            return self.format_error(error="Unknown Experiment", reason=str(exc))
        if events is None or out_path is None or d is None:
            return self.format_error(error="Access Denied", reason="a path escapes base_directory")
        try:
            out = signatures.yields(d, self.signature, events, self.signal_pb if self.signal_pb is not None else 1.0,
                                    self.n_generated, self.role or "signal", self.label)
        except (OSError, ValueError, KeyError) as exc:
            return self.format_error(error="Yields Failed", reason=str(exc))
        out["events"] = self.events_path
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(json.dumps(out, indent=1) + "\n")
        summary = {k: out[k] for k in ("entry", "signature", "events", "events_sha256", "n_generated", "signal_pb",
                                       "acc_eff_total")}
        summary["acc_eff"] = {k: v["acc_eff"] for k, v in out["categories"].items()}
        summary["yields"] = self.output_path
        return json.dumps(summary, indent=1)


def _read_json(base, rel):
    path = _inside(base, rel)
    if path is None:
        raise ValueError(f"{rel} escapes base_directory")
    return json.loads(Path(path).read_text()), path


def _write_json(base, rel, obj):
    path = _inside(base, rel)
    if path is None:
        raise ValueError(f"{rel} escapes base_directory")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1) + '\n')


class BuildEfficiencyMapTool(_Paths):
    """
    Build an efficiency map (layer 1 of a sensitivity result): the efficiency per category and bin of one
    signal topology through a signature of an experiment description, on a grid of kinematic parameters, from
    the YieldsFromSignature files of the grid points. Independent of any theory, so every theory with the topology reuses it.

    The spec (a JSON file, kept with the record) names the topology - its roles, its rate as a product of
    observables in those roles, its kinematic parameters, and the sample that was simulated - the grid points
    with their yields files and tool-call logs, the provenance (detector, truth, quoted, geometric), and the
    calibration: status (passed, failed, uncalibrated), reference, and validity range in the kinematic
    parameters. Simulate each point with the decays of the topology forced, so the efficiency is per event of
    the topology and the rate carries the branching fractions.

    Input:
        spec_path: The spec JSON, relative to base_directory; yields paths in it are relative to the spec.
        output_path: The efficiency map to write.

    Output (JSON): id, experiment, signature, points, calibration.
    """

    spec_path: str = RuntimeField(description="Efficiency-map spec JSON, relative to base_directory")
    output_path: str = RuntimeField(description="Efficiency map JSON to write, relative to base_directory")

    def _run(self) -> str:
        try:
            spec, path = _read_json(self.base_directory, self.spec_path)
            out = sensitivity.efficiency_map(spec, base=Path(path).parent)
            _write_json(self.base_directory, self.output_path, out)
        except (OSError, ValueError, KeyError) as exc:
            return self.format_error(error="Efficiency Map Failed", reason=str(exc))
        return json.dumps({k: out[k] for k in ('id', 'experiment', 'signature', 'calibration')} | {'points': len(out['points']), 'record': self.output_path}, indent=1)


class BuildBackgroundModelTool(_Paths):
    """
    Build a background model for a signature at an exposure: the census of every process that can mimic the
    signature, and the estimate of each, so that a reader can see what was considered and why each was
    estimated or dismissed.

    The spec (a JSON file, kept with the record):
        {"experiment": "<id>@<version>", "signature", "luminosity_fb",
         "census": [{"process", "class": "irreducible" | "reducible" | "instrumental",
                     "why": "how it mimics the signature",
                     "source": "where it was identified: a published analysis's background table, a process census",
                     "estimate": "<component id>"  or  "dismissed": "<the reason, with its numbers>"}],
         "components": [{"id", "process", "class", "method": "simulated" | "published" | "quoted" | "assumed",
                         "yields": "<YieldsFromSignature file of the sample>"  (simulated),
                         "per_bin": {"<category>": [...]}, "cite" or "rationale"   (otherwise),
                         "cross_section_pb", "cross_section_source", "rel_unc", "rel_unc_source"}]}

    A simulated component is the sample through the same selection; a zero selected count is reported with
    its 68% CL bound, never as a silent zero. Reducible and instrumental backgrounds (fakes, non-prompt
    leptons, conversions) usually cannot be simulated reliably: quote them from an analysis with the same
    objects, scaled with a stated rationale. The record lists its findings (a census item neither estimated
    nor dismissed, a component without a source); a model with findings is refused by BuildRateLimitTable.

    Input:
        spec_path: The spec JSON, relative to base_directory; yields paths in it are relative to the spec.
        output_path: The background model to write.

    Output (JSON): id, ok, findings, the total per category, and the composition by component.
    """

    spec_path: str = RuntimeField(description="Background spec JSON, relative to base_directory")
    output_path: str = RuntimeField(description="Background model JSON to write, relative to base_directory")

    def _run(self) -> str:
        try:
            spec, path = _read_json(self.base_directory, self.spec_path)
            out = sensitivity.background_model(spec, base=Path(path).parent)
            _write_json(self.base_directory, self.output_path, out)
        except (OSError, ValueError, KeyError) as exc:
            return self.format_error(error="Background Failed", reason=str(exc))
        return json.dumps({k: out[k] for k in ('id', 'ok', 'findings', 'total', 'composition')} | {'record': self.output_path}, indent=1)


class BuildRateLimitTableTool(_Paths):
    """
    Build a rate-limit table (layer 2): at every grid point of an efficiency map, the expected limit on the topology's
    rate with its bands, the observed limit where the signature has observed counts at the description's exposure, and the
    rates giving a 3 and 5 sigma excess. Independent of any theory; a theory is excluded where its rate exceeds
    the limit.

    For a projection give luminosity_fb and status "projected": the signal scales with the luminosity, and the
    background by the luminosity ratio unless background_scale is given (for a new energy, give the ratio of
    background cross sections times the luminosity ratio).

    Input:
        efficiency_map_path: The efficiency map, relative to base_directory.
        output_path: The table to write.
        luminosity_fb, status, background_scale, background_rel_unc, signal_rel_unc, cl: as above.
        background_path: A background model (BuildBackgroundModel), required when the signature has no published
            background (a designed selection).

    Output (JSON): id, exposure, and the limits at each grid point.
    """

    efficiency_map_path: str = RuntimeField(description="Efficiency map JSON, relative to base_directory")
    output_path: str = RuntimeField(description="Rate-limit table JSON to write, relative to base_directory")
    luminosity_fb: Optional[float] = RuntimeField(default=None, description="Exposure; default the description's")
    status: Optional[str] = RuntimeField(default="published", description="published (the description's exposure) or projected")
    background_scale: Optional[float] = RuntimeField(default=None, description="Background scale; default the luminosity ratio")
    background_rel_unc: Optional[float] = RuntimeField(default=0.0, description="Uncorrelated relative background uncertainty per bin")
    signal_rel_unc: Optional[float] = RuntimeField(default=0.0, description="Relative signal uncertainty")
    cl: Optional[float] = RuntimeField(default=0.95, description="Confidence level")
    background_path: Optional[str] = RuntimeField(default=None, description="A background model, in place of the published background")

    def _run(self) -> str:
        try:
            resp, _ = _read_json(self.base_directory, self.efficiency_map_path)
            bkg = _read_json(self.base_directory, self.background_path)[0] if self.background_path else None
            out = sensitivity.rate_limit_table(resp, self.luminosity_fb, self.background_scale, self.status or 'published',
                                               self.cl or 0.95, self.background_rel_unc or 0.0, self.signal_rel_unc or 0.0,
                                               background=bkg)
            _write_json(self.base_directory, self.output_path, out)
        except (OSError, ValueError, KeyError) as exc:
            return self.format_error(error="Table Failed", reason=str(exc))
        return json.dumps({'id': out['id'], 'exposure': out['exposure'], 'record': self.output_path,
                           'points': [{'k': p['k'], 'expected': p.get('expected'), 'observed': p.get('observed'),
                                       'discovery_5sigma': p.get('discovery_5sigma')} for p in out['points']]}, indent=1)


class ExpectedEventsTool(_Paths):
    """
    Build a theory's expected events (layer 3): at each point of the theory's scan, the produced events (its
    rate times the exposure) and the selected events per category (times the efficiency map at the point's
    kinematic parameters, exact at a grid point, interpolated inside a rectilinear grid, and absent outside it).

    The rates file lists, for each theory point, its parameters, its kinematic parameters in the map's
    names, its rate in pb (the topology's product of observables, from the theory's own cross-section and decay
    records), and the ids of those records:
        [{"point": {...}, "k": {...}, "rate_pb": 0.0021, "sources": ["<record ids>"]}]

    Input:
        efficiency_map_path, rates_path, output_path: relative to base_directory.
        binding: The theory's particle for each role of the topology, e.g. {"V": "Zp", "X": "N1"}.
        model_id, luminosity_fb, status: optional.
        background_path: A background model; adds the background, S/B and the discovery significance per point.

    Output (JSON): id, and the produced and selected totals at each point.
    """

    efficiency_map_path: str = RuntimeField(description="Efficiency map JSON, relative to base_directory")
    rates_path: str = RuntimeField(description="Theory rates JSON, relative to base_directory")
    output_path: str = RuntimeField(description="Expected-events record JSON to write, relative to base_directory")
    binding: Dict[str, str] = RuntimeField(description="Theory particle for each topology role")
    model_id: Optional[str] = RuntimeField(default=None, description="The theory's model id")
    luminosity_fb: Optional[float] = RuntimeField(default=None, description="Exposure; default the description's")
    status: Optional[str] = RuntimeField(default="published", description="published or projected")
    background_path: Optional[str] = RuntimeField(default=None, description="A background model, for S/B and the significance")

    def _run(self) -> str:
        try:
            resp, _ = _read_json(self.base_directory, self.efficiency_map_path)
            rates, _ = _read_json(self.base_directory, self.rates_path)
            bkg = _read_json(self.base_directory, self.background_path)[0] if self.background_path else None
            out = sensitivity.expected_events(resp, rates, self.binding, self.model_id, self.luminosity_fb, self.status or 'published', bkg)
            _write_json(self.base_directory, self.output_path, out)
        except (OSError, ValueError, KeyError) as exc:
            return self.format_error(error="Expected Events Failed", reason=str(exc))
        return json.dumps({'id': out['id'], 'record': self.output_path,
                           'points': [{'point': p['point'], 'produced': p['produced'], 'selected_total': p.get('selected_total'),
                                       **({'background_total': p['background_total'], 's_over_b': p['s_over_b'], 'significance': p['significance']} if 'background_total' in p else {}),
                                       **({'reason': p['reason']} if 'reason' in p else {})} for p in out['points']]}, indent=1)
