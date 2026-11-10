"""
# conversions.py is a part of the HEPTAPOD package.
# Copyright (C) 2025 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.
"""
import json, os
from typing import Any, Dict, Optional

from orchestral.tools.base.tool import BaseTool
from orchestral.tools.base.field_utils import RuntimeField, StateField

import sys

SCHEMA_VERSION = "evtjsonl-1.0"

# numpy and tqdm are deferred to _run() so module import doesn't pull
# in numpy's ~12 s cold load (per heptapod toolkit startup profile).

# Configure tqdm to prevent multiple line printing
TQDM_CONFIG = {
    'file': sys.stderr,
    'ncols': 80,
    'leave': True,
    'dynamic_ncols': False
}

# ====================================================================== #
# ====================== JSONL \to Numpy tool ========================== #
# ====================================================================== #

class EventJSONLToNumpyTool(BaseTool):
    """
    Convert a JSONL event dataset into a zero-padded NumPy array.

    Each event is represented as an array of shape (N_particles, 5),
    with columns [px, py, pz, E, pid].
    The tool zero-pads shorter events to match the longest event.
    """
    # --------------------------- Runtime fields --------------------------- #
    jsonl_path: str = RuntimeField(description="Relative path to events.jsonl file")
    output_path: str = RuntimeField(description="Relative path to save .npy file (e.g. 'data/run/events.npy')")
    max_particles: int = RuntimeField(default=0, description="Optional cap on particles/event in the padded array (0 = use the observed maximum). Set a cap (e.g. 500) for large hadron-level showers to bound the dense array size; keeps the leading particles by input order.")
    # ---------------------------------------------------------------------- #

    # ---------------------------- State fields ---------------------------- #
    base_directory: str = StateField(default=".", description="Base directory for safe paths")
    # ---------------------------------------------------------------------- #

    def _setup(self):
        """Setup base directory and validate it exists."""
        self.base_directory = os.path.abspath(self.base_directory)
        if not os.path.exists(self.base_directory):
            raise ValueError(f"Base directory does not exist: {self.base_directory}")

    def _safe_path(self, rel: str) -> Optional[str]:
        """Ensures that the path is within the allowed base directory."""
        full = os.path.abspath(os.path.join(self.base_directory, rel))
        return full if full.startswith(self.base_directory) else None

    def _run(self) -> str:
        """Run the conversion from JSONL to NumPy array."""
        import numpy as np
        from tqdm import tqdm

        src = self._safe_path(self.jsonl_path)
        dst = self._safe_path(self.output_path)
        
        # Check for safe paths.
        if not src or not dst:
            return self.format_error(
                error="Access Denied",
                reason="jsonl_path or output_path escapes base_directory",
                suggestion="Use relative paths inside base_directory"
            )
        
        # Check if source JSONL exists.
        if not os.path.exists(src):
            return self.format_error(
                error="File Not Found",
                reason="JSONL file not found",
                context=f"path={self.jsonl_path}",
                suggestion="Provide a valid events.jsonl path"
            )
        
        # STREAMING two-pass conversion. Loading the whole JSONL into a list of
        # dicts (`[json.loads(line) for line in f]`) plus a list-of-lists plus the
        # dense array held ~3x the dataset in RAM and OOM-killed trials on a 50k
        # shower (~3.5 GB on disk -> >10 GB resident). Instead: pass 1 streams to
        # find n_events and max multiplicity; pass 2 pre-allocates a single zeroed
        # array and fills it row-by-row while streaming. Only the output array is
        # ever resident. An optional `max_particles` cap bounds even that (keeps
        # the leading-by-input-order particles; raise it if you need more).
        try:
            cap = int(self.max_particles) if int(self.max_particles or 0) > 0 else None
        except (TypeError, ValueError):
            cap = None

        try:
            n_events = 0
            max_len = 0
            with open(src, "r") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    parts = (json.loads(line).get("data", {}) or {}).get("particles") or []
                    n = len(parts) if cap is None else min(len(parts), cap)
                    if n > max_len:
                        max_len = n
                    n_events += 1
        except Exception as e:
            return self.format_error(error="Read Error", reason=str(e),
                                     context=f"path={src}", suggestion="Verify JSONL integrity")

        if n_events == 0 or max_len == 0:
            return self.format_error(
                error="Empty Dataset",
                reason="All events have zero particles",
                context=f"Processed {n_events} events, all with empty particle lists",
                suggestion="Check that the input JSONL contains events with particles")

        try:
            final_array = np.zeros((n_events, max_len, 5), dtype=np.float64)
            with open(src, "r") as f:
                i = 0
                for line in tqdm(f, total=n_events, desc="Processing events", unit="evt", **TQDM_CONFIG):
                    line = line.strip()
                    if not line:
                        continue
                    particles = (json.loads(line).get("data", {}) or {}).get("particles") or []
                    if cap is not None:
                        particles = particles[:cap]
                    for j, p in enumerate(particles):
                        final_array[i, j, 0] = p["px"]; final_array[i, j, 1] = p["py"]
                        final_array[i, j, 2] = p["pz"]; final_array[i, j, 3] = p["E"]
                        final_array[i, j, 4] = p["id"]
                    i += 1

            # Save to .npy file.
            # Strip .npy extension if present, as np.save() adds it automatically
            save_path = dst[:-4] if dst.endswith('.npy') else dst
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            np.save(save_path, final_array)

            result = {
                "status": "ok",
                "input_events": n_events,
                "max_particles": int(max_len),
                "output_shape": list(final_array.shape),
                "saved_path": os.path.relpath(dst, self.base_directory),
            }
            return json.dumps(result, separators=(",", ":"), ensure_ascii=False)
        except Exception as e:
            return self.format_error(
                error="Processing Error",
                reason=str(e),
                suggestion="Ensure file format matches schema evtjsonl-1.0"
            )
        
# ====================================================================== #
# ======================== LHE \to JSONL tool ========================== #
# ====================================================================== #

def _read_lhe_init(path: str) -> Optional[Dict[str, Any]]:
    """The <init> cross section (summed over processes) and weighting
    strategy (IDWTUP) of an LHE file, or None when it cannot be read."""
    try:
        from tools.events.lhe import read_init

        init = read_init(path)
    except Exception:
        return None
    return {
        "xsec_pb": sum(p["xsec_pb"] for p in init["processes"]),
        "idwtup": init["weighting_strategy"],
    }


def _particle_records(raw_parts, finals_only: bool, full_history: bool):
    """The JSONL particle list of one pylhe event. With full_history each
    particle also gets its status, lhe_index (0-based position in the full
    LHE record) and 0-based mothers (-1 for none): LHE counts mothers from
    1 with 0 for none, which would not match lhe_index or "i"."""
    indexed = [(k, p) for k, p in enumerate(raw_parts)
               if not finals_only or int(p.get("status", 0)) == 1]
    out = []
    for i_local, (lhe_index, p) in enumerate(indexed):
        rec = {
            "i": i_local,
            "id": int(p.get("id", 0)),
            "px": float(p.get("px", 0.0)),
            "py": float(p.get("py", 0.0)),
            "pz": float(p.get("pz", 0.0)),
            "E": float(p.get("e", 0.0)),
            "m": float(p.get("m", 0.0)),
        }
        if full_history:
            rec["status"] = int(p.get("status", 0))
            rec["lhe_index"] = lhe_index
            rec["mother1"] = int(p.get("mother1", 0)) - 1
            rec["mother2"] = int(p.get("mother2", 0)) - 1
        out.append(rec)
    return out


class _WeightTally:
    """Per-event weight fields for the JSONL rows, and their totals."""

    def __init__(self) -> None:
        self.sum_w = 0.0
        self.n_neg = 0
        self.names = None  # named-weight ids, from the first event with any

    def event_fields(self, ev: Dict[str, Any], named: bool = False) -> Dict[str, Any]:
        weight = float(ev["weight"])
        self.sum_w += weight
        self.n_neg += weight < 0
        out = {
            "weight": weight,
            "scale": float(ev["scale"]),
            "aqed": float(ev["aqed"]),
            "aqcd": float(ev["aqcd"]),
            "process_id": int(ev["proc_id"]),
        }
        if named and ev["weights"]:
            if self.names is None:
                self.names = list(ev["weights"])
            out["weights"] = list(ev["weights"].values())
        return out

    def result_fields(self, init: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        out = {
            "xsec_pb": init["xsec_pb"] if init else None,
            "idwtup": init["idwtup"] if init else None,
            "sum_weights": self.sum_w,
            "n_negative_weights": int(self.n_neg),
        }
        if self.names is not None:
            out["weight_names"] = self.names
        return out


class LHEToJSONLTool(BaseTool):
    """
    Convert a Les Houches event file (MadGraph, POWHEG-BOX, ...) into the
    JSONL (evtjsonl-1.0) schema.

    Reads the file with pylhe, through tools.events.lhe. Each row carries the
    event's own weight (XWGTUP) and scale (SCALUP): POWHEG and NLO MadGraph
    events have signed weights, and every histogram made from them must use
    the weight. To summarize files without converting them, use
    SummarizeLHETool or, for NLO/POWHEG samples, InspectLHETool.

    Input (runtime):
      - lhe_path: relative or absolute path to the LHE file (.gz ok)
                  If absolute, it must still live under base_directory or we refuse.
      - jsonl_path: output path for events.jsonl (relative to base_directory)
      - finals_only: keep only status==1 particles (default True)
      - full_history: include status, mother indices and each particle's
        position in the LHE record (default False)
      - named_weights: also write the event's named weights (<rwgt>/<wgt>,
        e.g. scale and PDF variations) as "weights" (default False)

    Output:
      JSON string:
      {
        "status": "ok",
        "events_jsonl": "<relative path>",
        "n_events": <int>,
        "xsec_pb": <float>,   # the <init> cross section (sum over processes)
        "idwtup": <int>,
        "sum_weights": <float>,
        "n_negative_weights": <int>,
        "weight_names": [...] # only with named_weights
      }

    Schema per line:
      {
        "schema": "evtjsonl-1.0",
        "event_id": <int>,
        "weight": <float>,        # XWGTUP
        "scale": <float>,         # SCALUP (POWHEG: hardness of its emission)
        "aqed": <float>, "aqcd": <float>,
        "process_id": <int>,      # IDPRUP
        "weights": [<float>],     # only with named_weights
        "finals_only": <bool>,
        "full_history": <bool>,
        "data": {
          "n_particles": <int>,
          "particles": [
             {
               "i": <int>,         # position in this (possibly filtered) list
               "id": <pdgId>,
               "status": <status>, # if full_history True
               "px": <float>,
               "py": <float>,
               "pz": <float>,
               "E":  <float>,
               "m":  <float>,
               "lhe_index": <int>, # if full_history: 0-based position in the
                                   # full LHE record (equals "i" unless
                                   # finals_only filtered the list)
               "mother1": <int>,   # if full_history: the mother's lhe_index,
               "mother2": <int>    # 0-based, -1 for none (LHE itself counts
                                   # from 1 with 0 for none)
             },
             ...
          ]
        }
      }
    """
    # --------------------------- Runtime fields --------------------------- #

    lhe_path: str = RuntimeField(description="Path to LHE file (.lhe or .lhe.gz)")
    jsonl_path: str = RuntimeField(description="Relative path to write events.jsonl")
    finals_only: bool = RuntimeField(default=True, description="Keep only status==1 particles")
    full_history: bool = RuntimeField(default=False, description="Include status, 0-based mother indices and the LHE record position (lhe_index)")
    named_weights: bool = RuntimeField(default=False, description="Also write each event's named weights (<rwgt> scale/PDF variations) as 'weights'")

    # ---------------------------------------------------------------------- #

    # ---------------------------- State fields ---------------------------- #
    
    base_directory: str = StateField(default=".", description="Base sandbox root")

    # ---------------------------------------------------------------------- #

    def _setup(self):
        """Set up the tool by resolving paths."""
        self.base_directory = os.path.abspath(self.base_directory)
        if not os.path.isdir(self.base_directory):
            raise ValueError(f"Base directory does not exist or is not a directory: {self.base_directory}")

    def _safe_path(self, rel_or_abs: str) -> Optional[str]:
        """Ensures that the path is within the allowed base directory."""
        if not rel_or_abs:
            return None
        # Resolve relative to base_directory
        full = os.path.abspath(os.path.join(self.base_directory, rel_or_abs))
        # Allow only if inside base_directory
        if full.startswith(self.base_directory + os.sep) or full == self.base_directory:
            return full
        return None


    def _run(self) -> str:
        """Run the tool."""
        from tqdm import tqdm

        try:
            self._setup()
        except Exception as e:
            return self.format_error(error="Path Error", reason=str(e))

        # Resolve in/out paths.
        src_lhe_abs = self._safe_path(self.lhe_path)
        dst_jsonl_abs = self._safe_path(self.jsonl_path)

        if src_lhe_abs is None:
            return self.format_error(
                error="Access Denied",
                reason="lhe_path is outside allowed base_directory",
                context=self.lhe_path,
                suggestion="Copy LHE under base_directory or adjust base_directory"
            )
        if dst_jsonl_abs is None:
            return self.format_error(
                error="Access Denied",
                reason="jsonl_path escapes base_directory",
                context=self.jsonl_path,
                suggestion="Use a relative output path inside base_directory"
            )

        if not os.path.exists(src_lhe_abs):
            return self.format_error(
                error="File Not Found",
                reason="LHE file not found",
                context=self.lhe_path
            )
        
        # Import pylhe.
        try:
            import pylhe  # noqa: F401
        except Exception as e:
            return self.format_error(
                error="Dependency Missing",
                reason="pylhe is not importable",
                suggestion="pip install pylhe",
                context=str(e)
            )

        # Read events through the reader shared with SummarizeLHETool, which uses the
        # interface pylhe 1.x and 2.x have in common.
        from tools.events.lhe import iter_events

        # The <init> block (cross section, weighting strategy).
        init = _read_lhe_init(src_lhe_abs)
        try:
            events_iter = iter_events(src_lhe_abs)
        except Exception as e:
            return self.format_error(
                error="Read Error",
                reason=f"Failed to parse LHE with pylhe: {e}",
                suggestion="Check file integrity"
            )

        # Prepare output directory.
        try:
            os.makedirs(os.path.dirname(dst_jsonl_abs), exist_ok=True)
        except Exception as e:
            return self.format_error(
                error="Write Error",
                reason=str(e),
                context=f"path={dst_jsonl_abs}",
                suggestion="Verify disk space and permissions"
            )

        # Stream convert -> JSONL.
        n_written = 0
        tally = _WeightTally()
        try:
            with open(dst_jsonl_abs, "w", encoding="utf-8") as outfp:
                for ev_id, ev in enumerate(tqdm(events_iter, desc="Converting LHE to JSONL", unit="evt", **TQDM_CONFIG)):
                    # ev["particles"]: dicts with id, status, mother1, mother2,
                    # px, py, pz, e and m (tools.events.lhe.iter_events).

                    particles_out = _particle_records(
                        ev["particles"], self.finals_only, self.full_history
                    )

                    row = {
                        "schema": SCHEMA_VERSION,
                        "event_id": ev_id,
                        **tally.event_fields(ev, self.named_weights),
                        "finals_only": bool(self.finals_only),
                        "full_history": bool(self.full_history),
                        "data": {
                            "n_particles": len(particles_out),
                            "particles": particles_out,
                        },
                    }

                    outfp.write(
                        json.dumps(row, separators=(",", ":"), ensure_ascii=False) + "\n"
                    )
                    n_written += 1
        except Exception as e:
            return self.format_error(
                error="Write Error",
                reason=str(e),
                context=f"path={dst_jsonl_abs}",
                suggestion="Check for disk space and file permissions"
            )

        result = {
            "status": "ok",
            "events_jsonl": os.path.relpath(dst_jsonl_abs, self.base_directory),
            "n_events": int(n_written),
            **tally.result_fields(init),
        }
        return json.dumps(result, separators=(",", ":"), ensure_ascii=False)

# ====================================================================== #
# ====================== Jets JSONL to Numpy tool ===================== #
# ====================================================================== #

class JetsJSONLToNumpyTool(BaseTool):
    """
    Convert a JSONL jets dataset into a zero-padded NumPy array.

    This tool handles the jets schema produced by JetClusterSlowJetTool.
    It can extract either jet-level four-momenta or constituent-level four-momenta.

    Input (runtime):
      - jsonl_path: relative path to jets.jsonl file
      - output_path: relative path to save .npy file (e.g. 'data/jets.npy')
      - extraction_mode: what to extract from the jets data
          * "jets" (default): extract jet four-momenta [px, py, pz, E, m]
          * "constituents": extract constituent four-momenta [px, py, pz, E, m] (flattened from all jets)
          * "jets_with_metadata": extract jets with additional columns [px, py, pz, E, m, pT, eta, phi]

    Output array shape:
      - (N_events, N_max_objects, N_features)
      - N_features = 5 for "jets" and "constituents" modes
      - N_features = 8 for "jets_with_metadata" mode

    Schema:
      Expected JSONL line format from JetClusterSlowJetTool:
      {
        "algorithm": "antikt",
        "R": 0.4,
        "ptmin": 20.0,
        "etamax": 5.0,
        "mass_option": 1,
        "n_jets": <int>,
        "jets": [
          {
            "index": <int>,
            "px": <float>, "py": <float>, "pz": <float>, "E": <float>, "m": <float>,
            "pT": <float>, "eta": <float>, "phi": <float>,
            "n_const": <int>,
            "constituents": [
              {"event_index": <int>, "px": <float>, "py": <float>, "pz": <float>, "E": <float>, "m": <float>},
              ...
            ]
          },
          ...
        ],
        "event_index": <int>
      }

    Output JSON:
      {
        "status": "ok",
        "extraction_mode": "<mode>",
        "input_events": <int>,
        "max_objects_per_event": <int>,
        "output_shape": [N_events, N_max_objects, N_features],
        "feature_columns": ["px", "py", "pz", "E", "m", ...],
        "saved_path": "<relative path>"
      }
    """
    # --------------------------- Runtime fields --------------------------- #
    jsonl_path: str = RuntimeField(description="Relative path to jets.jsonl file")
    output_path: str = RuntimeField(description="Relative path to save .npy file (e.g. 'data/jets.npy')")
    extraction_mode: str = RuntimeField(
        default="jets",
        description="Extraction mode: 'jets', 'constituents', or 'jets_with_metadata'"
    )
    # ---------------------------------------------------------------------- #

    # ---------------------------- State fields ---------------------------- #
    base_directory: str = StateField(default=".", description="Base directory for safe paths")
    # ---------------------------------------------------------------------- #

    def _setup(self):
        """Setup base directory and validate it exists."""
        self.base_directory = os.path.abspath(self.base_directory)
        if not os.path.exists(self.base_directory):
            raise ValueError(f"Base directory does not exist: {self.base_directory}")

    def _safe_path(self, rel: str) -> Optional[str]:
        """Ensures that the path is within the allowed base directory."""
        full = os.path.abspath(os.path.join(self.base_directory, rel))
        return full if full.startswith(self.base_directory) else None

    def _run(self) -> str:
        """Run the conversion from jets JSONL to NumPy array."""
        import numpy as np
        from tqdm import tqdm

        src = self._safe_path(self.jsonl_path)
        dst = self._safe_path(self.output_path)

        # Check for safe paths.
        if not src or not dst:
            return self.format_error(
                error="Access Denied",
                reason="jsonl_path or output_path escapes base_directory",
                suggestion="Use relative paths inside base_directory"
            )

        # Check if source JSONL exists.
        if not os.path.exists(src):
            return self.format_error(
                error="File Not Found",
                reason="Jets JSONL file not found",
                context=f"path={self.jsonl_path}",
                suggestion="Provide a valid jets.jsonl path"
            )

        # Validate extraction mode.
        valid_modes = ["jets", "constituents", "jets_with_metadata"]
        if self.extraction_mode not in valid_modes:
            return self.format_error(
                error="Invalid Parameter",
                reason=f"extraction_mode must be one of {valid_modes}",
                context=f"Got: {self.extraction_mode}",
                suggestion=f"Use one of: {', '.join(valid_modes)}"
            )

        # Read jets from JSONL.
        try:
            with open(src, "r") as f:
                events = [json.loads(line) for line in f]
        except Exception as e:
            return self.format_error(
                error="Read Error",
                reason=str(e),
                context=f"path={src}",
                suggestion="Verify JSONL integrity"
            )

        # Verify schema.
        if not events:
            return self.format_error(
                error="Empty File",
                reason="No events found in JSONL file",
                suggestion="Provide a file with at least one event"
            )

        first_event = events[0]
        if "data" not in first_event:
            return self.format_error(
                error="Schema Error",
                reason="JSONL file does not contain 'data' key",
                suggestion="Ensure file was created by JetClusterSlowJetTool with unified evtjsonl-1.0 schema"
            )
        if "jets" not in first_event["data"]:
            return self.format_error(
                error="Schema Error",
                reason="Event data does not contain 'jets' key",
                suggestion="Ensure file was created by JetClusterSlowJetTool"
            )

        # Process and convert jets to padded NumPy array.
        try:
            padded_events = []
            feature_columns = []

            if self.extraction_mode == "jets":
                # Extract jet four-momenta: [px, py, pz, E, m]
                feature_columns = ["px", "py", "pz", "E", "m"]
                for ev in tqdm(events, desc="Extracting jets", unit="evt", **TQDM_CONFIG):
                    jets = ev["data"].get("jets", [])
                    rows = [[j["px"], j["py"], j["pz"], j["E"], j["m"]] for j in jets]
                    padded_events.append(rows)

            elif self.extraction_mode == "constituents":
                # Extract constituent four-momenta: [px, py, pz, E, m]
                feature_columns = ["px", "py", "pz", "E", "m"]
                for ev in tqdm(events, desc="Extracting constituents", unit="evt", **TQDM_CONFIG):
                    # Flatten all constituents from all jets in this event
                    constituents = []
                    for jet in ev["data"].get("jets", []):
                        for const in jet.get("constituents", []):
                            constituents.append([
                                const["px"], const["py"], const["pz"],
                                const["E"], const["m"]
                            ])
                    padded_events.append(constituents)

            elif self.extraction_mode == "jets_with_metadata":
                # Extract jets with kinematic metadata: [px, py, pz, E, m, pT, eta, phi]
                feature_columns = ["px", "py", "pz", "E", "m", "pT", "eta", "phi"]
                for ev in tqdm(events, desc="Extracting jets with metadata", unit="evt", **TQDM_CONFIG):
                    jets = ev["data"].get("jets", [])
                    rows = [[
                        j["px"], j["py"], j["pz"], j["E"], j["m"],
                        j["pT"], j["eta"], j["phi"]
                    ] for j in jets]
                    padded_events.append(rows)

            # Calculate max length for padding.
            max_len = max(len(ev) for ev in padded_events) if padded_events else 0

            if max_len == 0:
                return self.format_error(
                    error="Empty Dataset",
                    reason="No jets or constituents found in any event",
                    suggestion="Check that the JSONL file contains valid jet data"
                )

            # Determine number of features.
            n_features = len(feature_columns)

            # Create final padded array.
            final_array = np.array([
                np.array(ev + [[0]*n_features]*(max_len - len(ev))) for ev in padded_events
            ])

            # Save to .npy file.
            # Strip .npy extension if present, as np.save() adds it automatically
            save_path = dst[:-4] if dst.endswith('.npy') else dst
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            np.save(save_path, final_array)

            result = {
                "status": "ok",
                "extraction_mode": self.extraction_mode,
                "input_events": len(events),
                "max_objects_per_event": int(max_len),
                "output_shape": list(final_array.shape),
                "feature_columns": feature_columns,
                "saved_path": os.path.relpath(dst, self.base_directory),
            }
            return json.dumps(result, separators=(",", ":"), ensure_ascii=False)
        except Exception as e:
            return self.format_error(
                error="Processing Error",
                reason=str(e),
                suggestion="Ensure file format matches jets JSONL schema"
            )