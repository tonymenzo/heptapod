"""
# pythia_check.py is a part of the HEPTAPOD package.
# Copyright (C) 2025 HEPTAPOD authors (see AUTHORS for details).
# HEPTAPOD is licensed under the GNU GPL v3 or later, see LICENSE for details.
# Please respect the MCnet Guidelines, see GUIDELINES for details.

Checks that ask the installed Pythia rather than a model of it.

The static checks in ``validate`` reimplement Pythia's reading rules, and a
reimplementation can drift from the release that will run the card. Two
questions are therefore put to Pythia itself:

``line_verdicts``
    Does Pythia accept each line of the card? Every line is passed to
    ``Pythia::readString`` in order, on a fresh instance, and its answer and
    any message it prints are recorded. This is exact for the installed
    version -- decay-channel lines, ``:new`` particles and braced vectors
    included -- and needs no ``init()``, so it is cheap.

``dry_run``
    Does the card initialise, and what configuration does Pythia end up
    holding? The effective values are read back from the settings database
    after ``init()``, and compared with what the card asked for: a tune
    applied after a setting silently resets it, and only this shows it. A
    few events are then generated, since a card can initialise and still fail
    every event (a forced decay channel that the resonance's width object
    closes).
"""

from __future__ import annotations

import contextlib
import os
import re
import tempfile
from typing import Any, Dict, List, Optional, Sequence

from .settings_db import _LIVE_MAPS, _format_value


def _diagnostics(text: str) -> List[str]:
    """Pythia's own error, abort and warning lines, de-duplicated, in order."""
    from .runtime import DIAGNOSTIC

    out: List[str] = []
    for line in text.splitlines():
        match = DIAGNOSTIC.search(line)
        if match:
            message = line[match.start() :].strip().rstrip(" |").strip()
        elif (
            "PYTHIA Error" in line
            or "PYTHIA Abort" in line
            or "PYTHIA Warning" in line
        ):
            message = line.strip()
        else:
            continue
        if message not in out:
            out.append(message)
    return out


class _Captured:
    """Redirect the C-level stdout/stderr into a file that can be read back
    in pieces, so each call's output can be attributed to that call."""

    def __init__(self) -> None:
        handle = tempfile.NamedTemporaryFile("w+", suffix=".log", delete=False)
        handle.close()
        self.path = handle.name
        self._offset = 0

    def __enter__(self) -> "_Captured":
        from .runtime import STDERR, STDOUT, FdSilence

        self._silence = FdSilence(STDOUT, STDERR, target=self.path)
        self._silence.__enter__()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._silence.__exit__(*exc)
        with contextlib.suppress(OSError):
            os.unlink(self.path)

    def read_new(self) -> str:
        """Everything written since the previous call."""
        from .runtime import flush_std_buffers

        flush_std_buffers()
        with open(self.path, "r", encoding="utf-8", errors="replace") as fh:
            fh.seek(self._offset)
            text = fh.read()
            self._offset = fh.tell()
        return text


def _new_pythia() -> Any:
    from .runtime import require_pythia

    return require_pythia().Pythia("", printBanner=False)


def line_verdicts(lines: Sequence[str]) -> Optional[List[Dict[str, Any]]]:
    """
    Feed each line to the installed Pythia's readString, in order.

    Parameters:
        lines: Card statements as Pythia should see them -- a braced value
            spanning several lines already joined, include directives
            already expanded

    Returns:
        {"lines": one {"accepted", "messages"} per line, "has_hard_process":
        Pythia's Settings::hasHardProc() after reading them}, or None when
        pythia8mc is not available
    """
    try:
        pythia = None
        with _Captured() as capture:
            pythia = _new_pythia()
            pythia.readString("Print:quiet = off")  # errors must print
            capture.read_new()  # drop the constructor's output
            verdicts = []
            for line in lines:
                accepted = bool(pythia.readString(line, True))
                verdicts.append(
                    {
                        "accepted": accepted,
                        "messages": _diagnostics(capture.read_new()),
                    }
                )
            has_hard_process = bool(pythia.settings.hasHardProc())
        return {"lines": verdicts, "has_hard_process": has_hard_process}
    except ImportError:
        return None


def effective_values(pythia: Any) -> Dict[str, Dict[str, str]]:
    """Every setting's current and default value, keyed by lowercase name."""
    out: Dict[str, Dict[str, str]] = {}
    for getter, kind in _LIVE_MAPS:
        for key, entry in getattr(pythia.settings, getter)("").items():
            out[key] = {
                "name": entry.name,
                "type": kind,
                "value": _format_value(entry.valNow, kind),
                "default": _format_value(entry.valDefault, kind),
            }
    return out


def _particle_masses(pythia: Any, card_text: str) -> Dict[int, Dict[str, float]]:
    """The mass, width and mass window Pythia holds for each particle the card sets."""
    import re

    out: Dict[int, Dict[str, float]] = {}
    for pid in sorted({abs(int(m.group(1))) for m in re.finditer(r"(?m)^\s*(-?\d+)\s*:", card_text)}):
        try:
            pd = pythia.particleData
            if not pd.isParticle(pid):
                continue
            out[pid] = {"m0": pd.m0(pid), "mWidth": pd.mWidth(pid), "mMin": pd.mMin(pid), "mMax": pd.mMax(pid)}
        except Exception:  # pragma: no cover - depends on the build
            continue
    return out


#: A Pythia message about a decay that could not be made.
_DECAY_MESSAGE = re.compile(
    r"no (?:open|allowed) decay channel|ResonanceDecays|decay channel", re.I
)
#: A card line that edits a particle's decay table.
_DECAY_EDIT = re.compile(
    r"(?im)^\s*(-?\d+)\s*:\s*(?:oneChannel|addChannel|onMode|offIfAny|onIfAny|"
    r"onIfAll|offIfAll|onIfMatch|offIfMatch|onPosIfAny|onNegIfAny|\d+\s*:)"
)
_MESSAGE_ID = re.compile(r"\bid\s*=\s*(-?\d+)")


def is_decay_failure(messages: Sequence[Any]) -> bool:
    """Whether any of Pythia's messages is about a decay it could not make."""
    return any(_DECAY_MESSAGE.search(str(m)) for m in messages)


def closed_resonances(
    pythia: Any, card_text: str, messages: Sequence[Any] = ()
) -> List[Dict[str, Any]]:
    """
    Particles whose decay channels the card edits and which an initialised
    Pythia treats as resonances with no open width at their mass.

    A resonance's partial widths are not the branching ratios the card
    writes: init() hands each resonance a width object (ResonanceH for a
    Higgs, ResonanceGeneric for a particle with no dedicated class, any new
    particle above 20 GeV included) that recomputes them at the running mass.
    ResonanceGeneric gives a channel with meMode below 100 zero width, and a
    dedicated class gives zero to a channel its couplings do not produce, so
    a forced channel can be closed although the card switched it on. The
    width object is asked directly, through ParticleData::isResonance and
    ResonanceWidths::widthOpen; where the build does not expose it, a
    resonance a message names ("... for id = 36") is reported with what is
    known.

    Returns:
        [{"id", "resonance" (the width class, or None), "open_width_GeV"
        (None if not computable), "low_me_mode": products of the channels left
        on with meMode below 100}]
    """
    named = {
        abs(int(m.group(1)))
        for msg in messages
        for m in _MESSAGE_ID.finditer(str(msg))
    }
    edited = sorted({abs(int(m.group(1))) for m in _DECAY_EDIT.finditer(card_text)})
    out: List[Dict[str, Any]] = []
    for pid in edited:
        try:
            pd = pythia.particleData
            if not pd.isParticle(pid) or not pd.isResonance(pid):
                continue
            entry = pd.particleDataEntryPtr(pid)
        except Exception:  # pragma: no cover - depends on the build
            continue
        resonance, width = None, None
        try:
            widths = entry.getResonancePtr()
            if widths is not None:
                resonance = type(widths).__name__
                width = float(widths.widthOpen(pid, float(entry.m0())))
        except Exception:  # pragma: no cover - depends on the build
            pass
        if width is None and pid not in named:
            continue
        if width is not None and width > 0:
            continue
        low = []
        try:
            for k in range(entry.sizeChannels()):
                channel = entry.channel(k)
                if channel.onMode() > 0 and channel.meMode() < 100:
                    low.append(
                        " ".join(
                            str(channel.product(j))
                            for j in range(channel.multiplicity())
                        )
                    )
        except Exception:  # pragma: no cover - depends on the build
            pass
        out.append(
            {
                "id": pid,
                "resonance": resonance,
                "open_width_GeV": width,
                "low_me_mode": low,
            }
        )
    return out


def closed_resonance_hint(found: Sequence[Dict[str, Any]]) -> Optional[str]:
    """What to change in the card for each particle closed_resonances found."""
    parts = []
    for r in found:
        pid = r["id"]
        what = f" ({r['resonance']})" if r.get("resonance") else ""
        width = (
            f"; its open width at m0 is {r['open_width_GeV']:g} GeV"
            if r.get("open_width_GeV") is not None
            else ""
        )
        text = (
            f"Pythia treats particle {pid} as a resonance{what} and recomputes its "
            f"partial widths at init, so the decay channels the card forces can be "
            f"closed{width}. "
        )
        if r.get("low_me_mode") and r.get("resonance") == "ResonanceGeneric":
            text += (
                "A generic resonance gives a channel with meMode below 100 zero width "
                f"({'; '.join(r['low_me_mode'])}): write the channel with meMode 100 "
                f"({pid}:oneChannel = 1 1.0 100 <products>), or "
            )
        text += (
            f"set {pid}:isResonance = off so the branching ratios are used as written, "
            "or define the state as a new id (<id>:new = <name> void 1 0 0 <m0> <width> "
            "<mMin> <mMax> 0, <id>:isResonance = off, then its channels). A new id above "
            "20 GeV is a resonance by default, so isResonance = off is what matters. "
            "Off a resonance, a channel to quarks or gluons needs meMode 91 "
            f"({pid}:oneChannel = 1 1.0 91 5 -5) for Pythia to shower and hadronise the pair."
        )
        parts.append(text)
    return " ".join(parts) or None


#: Quark (d..t) and gluon ids: the products a parton-shower decay needs meMode 91 for.
PARTONS = frozenset({1, 2, 3, 4, 5, 6, 21})
#: meModes for which ParticleDecays hands the products to the shower and string as partons.
PARTON_ME_MODES = frozenset({91, 92, 93})


def parton_decay_message(pid: int, products: Sequence[str]) -> str:
    """Why a non-resonance decaying to quarks or gluons with a meMode outside 91-93 is wrong, and the fix."""
    shown = "; ".join(products[:3]) + ("; ..." if len(products) > 3 else "")
    return (
        f"particle {pid} is not a resonance, and its channels to quarks or gluons ({shown}) have a meMode "
        f"outside 91-93. An ordinary particle decay does not shower or hadronise such products as a "
        f"colour-connected pair: Pythia turns them into hadrons directly, so no quarks or gluons from the "
        f"decay reach the event record and parton-based jet flavour (Delphes' b-tagging, truth b-labels from "
        f"partons) is lost. In a test, 30 GeV X -> b b~ at meMode 0 gave 0.6% of jets b-flavoured in Delphes, "
        f"against 53% at meMode 91. Write the channel with meMode 91 ({pid}:oneChannel = 1 1.0 91 5 -5), or "
        f"keep the particle a resonance (isResonance = on, with a width) and use meMode 100."
    )


def parton_decays(pythia: Any, card_text: str) -> List[Dict[str, Any]]:
    """Particles the card names that an initialised Pythia holds as non-resonances with an open channel to
    quarks or gluons whose meMode is outside 91-93.

    Returns [{"id", "channels": ["<meMode>: <products>", ...]}]."""
    out: List[Dict[str, Any]] = []
    for pid in sorted({abs(int(m.group(1))) for m in re.finditer(r"(?m)^\s*(-?\d+)\s*:", card_text)}):
        try:
            pd = pythia.particleData
            if not pd.isParticle(pid) or pd.isResonance(pid) or not pd.mayDecay(pid):
                continue
            entry = pd.particleDataEntryPtr(pid)
            bad = []
            for k in range(entry.sizeChannels()):
                channel = entry.channel(k)
                products = [channel.product(j) for j in range(channel.multiplicity())]
                if (channel.onMode() > 0 and channel.bRatio() > 0 and channel.meMode() not in PARTON_ME_MODES
                        and any(abs(int(x)) in PARTONS for x in products)):
                    bad.append(f"meMode {channel.meMode()}: " + " ".join(str(x) for x in products))
        except Exception:  # pragma: no cover - depends on the build
            continue
        if bad:
            out.append({"id": pid, "channels": bad})
    return out


#: Pythia's built-in Higgs-like states, the setting that fixes their CP for decay correlations, and its
#: default (xmldoc/HiggsProcesses.xml: HiggsH1:parity and HiggsH2:parity default to 1, pure CP-even;
#: HiggsA3:parity to 2, pure CP-odd). The setting shapes the tau spin correlations in X -> tau+ tau-
#: and the angular correlations in X -> W W, Z Z -> 4 fermions; it does not change any width.
HIGGS_PARITY = {25: ("HiggsH1:parity", 1), 35: ("HiggsH2:parity", 1), 36: ("HiggsA3:parity", 2)}
_PARITY_MEANING = {1: "pure CP-even", 2: "pure CP-odd"}
_PARTICLE_LINE = re.compile(r"^\s*(-?\d+)\s*:\s*(\w+)\s*=\s*(.*?)\s*$")
_SETTING_LINE = re.compile(r"^\s*(Higgs(?:H1|H2|A3):parity)\s*=", re.I)


def _strip_comment(line: str) -> str:
    return re.split(r"[!#]", line, 1)[0]


def parity_proxies(lines, pythia: Any = None) -> List[Dict[str, Any]]:
    """Built-in Higgs-like states (25, 35, 36) that a card uses as a stand-in, that decay to tau pairs,
    and whose parity setting the card leaves at its default.

    ``lines`` is the card as [(line_no, text)]. 35 and 36 count as stand-ins whenever the card sets any of
    their properties; 25 only when the card moves its mass more than 1 GeV from 125 GeV (otherwise it is
    the SM Higgs, for which the CP-even default is right). Whether a tau channel is open is read from the
    card's own channel lines, or from an initialised ``pythia`` when one is given.

    Returns [{"id", "setting", "default", "line"}]."""
    touched: Dict[int, int] = {}
    mass: Dict[int, float] = {}
    tau_open: Dict[int, bool] = {pid: True for pid in HIGGS_PARITY}   # every default table has tau+ tau-
    tau_listed: Dict[int, bool] = {pid: True for pid in HIGGS_PARITY}
    parity_set = set()
    for line_no, raw in lines:
        text = _strip_comment(raw)
        m = _SETTING_LINE.match(text)
        if m:
            parity_set.add(m.group(1).lower())
            continue
        m = _PARTICLE_LINE.match(text)
        if not m or abs(int(m.group(1))) not in HIGGS_PARITY:
            continue
        pid, prop, value = abs(int(m.group(1))), m.group(2).lower(), m.group(3)
        touched.setdefault(pid, line_no)
        words = value.split()
        ids = []
        for w in words:
            try:
                ids.append(abs(int(w)))
            except ValueError:
                pass
        if prop == "m0":
            try:
                mass[pid] = float(words[0])
            except (ValueError, IndexError):
                pass
        elif prop in ("onechannel", "addchannel"):
            try:
                on, products = int(words[0]), [abs(int(x)) for x in words[3:]]
            except (ValueError, IndexError):
                continue
            has_tau = 15 in products and on > 0
            if prop == "onechannel":
                tau_listed[pid] = 15 in products
                tau_open[pid] = has_tau
            else:
                tau_listed[pid] = tau_listed[pid] or 15 in products
                tau_open[pid] = tau_open[pid] or has_tau
        elif prop == "onmode" and words:
            if words[0].lower() in ("off", "0", "false", "no"):
                tau_open[pid] = False
            elif words[0].lower() in ("on", "1", "true", "yes"):
                tau_open[pid] = tau_listed[pid]
        elif prop in ("onifany", "onifall", "onifmatch") and 15 in ids:
            tau_open[pid] = tau_listed[pid]
        elif prop in ("offifany", "offifall", "offifmatch") and 15 in ids:
            tau_open[pid] = False
        elif prop == "maydecay" and words and words[0].lower() in ("off", "0", "false", "no"):
            tau_open[pid] = False
    out: List[Dict[str, Any]] = []
    for pid, first in sorted(touched.items()):
        setting, default = HIGGS_PARITY[pid]
        if setting.lower() in parity_set:
            continue
        if pid == 25 and abs(mass.get(25, 125.0) - 125.0) <= 1.0:
            continue
        taus = tau_open[pid]
        if pythia is not None:
            try:
                pd = pythia.particleData
                entry = pd.particleDataEntryPtr(pid)
                taus = pd.mayDecay(pid) and any(
                    entry.channel(k).onMode() > 0
                    and 15 in [abs(int(entry.channel(k).product(j)))
                               for j in range(entry.channel(k).multiplicity())]
                    for k in range(entry.sizeChannels()))
            except Exception:  # pragma: no cover - depends on the build
                pass
        if taus:
            out.append({"id": pid, "setting": setting, "default": default, "line": first})
    return out


def parity_message(pid: int, setting: str, default: int) -> str:
    """Why a Higgs-like stand-in decaying to taus needs its parity setting written, and the values."""
    return (
        f"particle {pid} decays to tau pairs and the card leaves {setting} at its default, {default} "
        f"({_PARITY_MEANING.get(default, 'see the Pythia manual')}). Pythia uses {setting} for the tau "
        f"spin correlations in {pid} -> tau+ tau- (and the angular correlations of its W W and Z Z decays), "
        f"so a stand-in for a new scalar decays as {_PARITY_MEANING.get(default, 'that')} whatever CP the "
        f"model gives it, and tau kinematics (visible pT, decay-product angles) follow. Write it on the card: "
        f"{setting} = 1 for a CP-even scalar, {setting} = 2 for a CP-odd one (a pseudoscalar or an ALP); "
        f"0 is isotropic, and 3 or 4 mix the two (with {setting.split(':')[0]}:etaParity or :phiParity)."
    )


def _generate_events(pythia: Any, n_events: int, max_seconds: float) -> Dict[str, Any]:
    """Generate up to n_events, stopping early once max_seconds have passed."""
    import time

    start = time.monotonic()
    accepted = failed = 0
    for _ in range(int(n_events)):
        if pythia.next():
            accepted += 1
        else:
            failed += 1
        if time.monotonic() - start > max_seconds:
            break
    return {
        "requested": int(n_events),
        "tried": accepted + failed,
        "accepted": accepted,
        "failed": failed,
        "seconds": round(time.monotonic() - start, 3),
    }


def dry_run(
    card_text: str, n_events: int = 0, max_seconds: float = 10.0
) -> Dict[str, Any]:
    """
    Initialise Pythia on a card and report what it holds afterwards; then,
    when n_events > 0, generate that many events (stopping at max_seconds)
    and report how many failed.

    init() alone does not show a card whose every event fails: a decay
    channel the card forces can be closed at the running mass, and Pythia
    only finds that when it decays the first resonance.

    The card is read exactly as written: nothing is forced after it. (An
    earlier version set Print:quiet = off to see Pythia's report, but setting
    that flag resets every Init:show* and Next:* setting, so the dry run
    altered the configuration it was reporting.) Pythia's messages come from
    stat(), which lists every error and warning even under Print:quiet.

    Returns:
        {"ran", "init_ok", "messages", "effective", "particles"} --
        "effective" maps each setting to its value after init -- plus, when
        events were generated, "events" ({"requested", "tried", "accepted",
        "failed", "seconds"}), "error_statistics" (stat()'s table, leading
        rows first) and "closed_resonances" (see closed_resonances); after a
        successful init, "parton_decays" when there are any (see parton_decays); or
        {"ran": False, "reason"} when pythia8mc is unavailable
    """
    try:
        from .runtime import require_pythia

        require_pythia()
    except ImportError as exc:
        return {
            "ran": False,
            "reason": str(exc),
            "suggestion": "Install pythia8mc to enable dry-run initialisation",
        }

    handle = tempfile.NamedTemporaryFile("w", suffix=".cmnd", delete=False)
    try:
        handle.write(card_text)
        handle.close()
        init_ok: Optional[bool] = None
        exception: Optional[str] = None
        events: Optional[Dict[str, Any]] = None
        with _Captured() as capture:
            pythia = _new_pythia()
            try:
                pythia.readFile(handle.name)
                init_ok = bool(pythia.init())
                if init_ok and n_events > 0:
                    events = _generate_events(pythia, n_events, max_seconds)
            except Exception as exc:  # pragma: no cover - depends on the build
                exception = f"{type(exc).__name__}: {exc}"
            pythia.stat()
            log = capture.read_new()
        messages = _diagnostics(log)
        out: Dict[str, Any] = {
            "ran": True,
            "init_ok": init_ok,
            "messages": messages,
            "effective": effective_values(pythia),
            "particles": _particle_masses(pythia, card_text),
        }
        if init_ok:
            found = parton_decays(pythia, card_text)
            if found:
                out["parton_decays"] = found
        if events is not None:
            from .runtime import error_statistics

            out["events"] = events
            out["error_statistics"] = error_statistics(log)
            if events["failed"] and is_decay_failure(messages):
                out["closed_resonances"] = closed_resonances(
                    pythia, card_text, messages
                )
        if exception:
            out["exception"] = exception
        return out
    finally:
        with contextlib.suppress(OSError):
            os.unlink(handle.name)
