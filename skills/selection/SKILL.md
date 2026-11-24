---
name: selection
bundle: selection
description: 'Write an analysis selection as a declared, justified file (heptapod-selection/1) and apply it to generated events with ApplySelection, for a cut flow, efficiencies, binned yields and expected events. Use whenever cuts are to be applied to truth-level or Delphes detector-level events: designing a selection for a signature no analysis covers, reproducing a published fiducial region, comparing signal and backgrounds cut by cut, or estimating how many events an experiment sees. Covers the truth-level objects behind it (TruthObjects), the reconstructed objects read from Delphes output, the format, how each cut is justified, and the checks before a number is trusted.'
---

# Selections: declared, justified, applied

A selection says which objects an analysis uses, the cuts an event must pass,
its categories and the observable binned in each, and why each object and cut
is what it is. Written as a file, it is read like a table of cuts, run the same
way every time, and its cut flow comes with it. `ApplySelection` applies it to
a generator's events through the truth-level objects of `tools.truth` (Rivet's
definitions: prompt dressed leptons, taus with their decay mode and visible
momentum, prompt photons, missing momentum, anti-kt jets with b labels), or
to the Delphes ROOT file that `DelphesFromHepMC` writes, through its
reconstructed objects.

## The workflow

1. **Generate with the complete record.** Pythia with `store: "full"`, written
   as HepMC3 (gzipped) or JSONL; an LHE file gives a parton-level estimate.
   `TruthObjects` on a few hundred events shows what the sample holds. For
   detector-level objects, run `DelphesFromHepMC` on the HepMC3 file and give
   `ApplySelection` the Delphes ROOT file itself (see Delphes output below).
2. **Write the selection** (format below), every object and cut with a `cite`
   to a source in the file's `sources` (with the quote) or a `rationale`: the
   background it removes, the trigger it needs, the acceptance it reflects.
3. **Apply it** to the signal and to every background with
   `ApplySelection(require_justification=True)`, with each sample's cross
   section and the exposure for expected events.
4. **Read the cut flow** beside the justifications: which cut removes which
   background, and what it costs the signal. Change a cut only for a stated
   reason, never by tuning on the signal alone.
5. **Check it** against a reference before trusting a number: a published
   fiducial cross section or yield with the same objects, applied to a
   Standard Model sample (a Rivet routine of the measurement, run on the same
   events, is the most direct).

## The format

```json
{"format": "heptapod-selection/1", "name": "three-leptons",
 "truth": {"R": 0.4},
 "objects": {"l": {"type": "l", "pt_min": 15, "abs_eta_max": 2.5,
                   "prompt": true, "from_tau": false, "cite": "leptons"}},
 "cuts": [
   {"name": "three leptons", "object": "l", "n_min": 3,
    "rationale": "the signature; removes Z+jets and tt"},
   {"name": "Z candidate", "ossf_pair": {"object": "l", "closest_to": 91.1876,
    "window": [81.1876, 101.1876], "as": "zl"}, "cite": "z-window"},
   {"name": "W lepton", "object": "zl_rest", "n_min": 1, "pt_min": 20,
    "cite": "leptons"},
   {"name": "mT(W)", "objects": ["zl_rest"], "mt_min": 30, "cite": "mt"}],
 "categories": [{"id": "SR", "cuts": [], "bins": {"edges": [0, 50, 100, 500]}}],
 "observable": {"quantity": "met"},
 "sources": [{"id": "leptons", "source": "arXiv:...", "locator": "Sec. 4",
              "quote": "the words that set the cut"}]}
```

**Objects** name a collection of one type (`e`, `mu`, `l`, `tau`, `tau_h`,
`gamma`, `jet`, `b-jet`) and the cuts every member passes: `pt_min`,
`pt_max`, `abs_eta_max`, `eta_exclude` (|eta| ranges), `iso_max` (relative,
cone `iso_cone`, default 0.3), `charge`, `prompt`, `from_tau`, `decay` and
`prongs` (taus), `keep_leading`.

**Cuts**, in order:

| Cut | Meaning |
|---|---|
| `{"object": n, "n_min": a, "n_max": b, ...}` | how many members of n (with further member cuts inline) |
| `{"objects": [a, b], "mass_min"/"mass_max"/"mass_window"}` | invariant mass of the leading member of each (a repeated name takes the next member; one name means all its members) |
| `{"objects": [a, b], "same_flavour": true, "charge": "opposite"}` | flavour and charge of a pair |
| `{"objects": [a, b], "delta_r_min": x}`, `{"within": a, ...}`, `{"between": [a, b], ...}` | separation, of a pair or of every pair |
| `{"met_min": x}`, `{"met_max": x}` | missing pT |
| `{"ht_min": x, "ht_max": y, "object": "jet"}` | scalar pT sum of a collection (default the jets) |
| `{"ht_min": x, "objects": ["mu", "jet"], "met": true}` | S_T, the scalar pT sum over several collections (each object once), plus the missing pT with `met` |
| `{"objects": [a], "mt_min": x}` | transverse mass of a's leading member with the missing momentum |
| `{"ossf_pair": {"object", "closest_to", "window", "as": z}}` | requires an opposite-sign same-flavour pair in the window; the one closest to `closest_to` becomes `z`, the rest of the object's members `z_rest` |
| `{"ossf_veto": {"object", "window"}}` | rejects any opposite-sign same-flavour pair in the window |
| `{"pair": {"object", "charge", "flavour", "window", "closest_to", "as": z}}`, `{"pair_veto": {...}}` | the same for a pair with `charge` `opposite`, `same` or `any` and `flavour` `same` or `any` (a same-sign ee veto near m_Z, any pair below 12 GeV); a `null` window end is open, a veto with no window rejects every such pair |

**Categories** are tried in order; an event goes to the first whose cuts it
passes, and its `observable` (`met`, `pt`, `mass`, `ht`, `mt`, `count`, with
`objects` read as the cuts read them; `ht` sums all of them, with `"met": true`
for S_T) fills the category's `bins`.

## Delphes output

Given a Delphes ROOT file (the tree `Delphes`), `ApplySelection` reads the
reconstructed objects instead of building truth ones. `e`, `mu` and `l` are
the `Electron` and `Muon` branches, `gamma` the `Photon` branch, `jet` the
`Jet` branch, `b-jet` the jets with the b-tag bit set, `tau_h` the tau-tagged
jets, `met` is `MissingET` and the event weight `Event.Weight`. `iso_max`
cuts on the `IsolationVar` Delphes records for each electron, muon and photon
(the pT sum in the detector card's isolation cone over the object's pT). The
cone is the card's, so `iso_cone` is refused, and so are the truth-only
`prompt`, `from_tau`, `decay`, `prongs` and the type `tau`. A `"delphes"` block
sets `"isolation": "IsolationVarRhoCorr"` for the pile-up corrected variable
and `"btag_bit"` for another b-tag working point (default 0). The JSONL of
`DelphesROOTToJSONL` drops the isolation and the weights and is refused; give
the ROOT file. The stock cards already apply an isolation cut to the muons and
electrons they store, so a looser `iso_max` there changes nothing.

What the format cannot express (a cut defined by a multivariate score, a
pairing that needs a fit) is not approximated silently: write it as a script on
`tools.truth.objects`, or say in the selection's description what was
approximated.

## Justification

Every object and cut carries `cite` (ids in `sources`, each with the source,
the locator and the verbatim quote) or `rationale`. `ApplySelection` lists them
beside each step of the cut flow, and with `require_justification` refuses a
selection where one is missing. A designed selection is always run that way.
Prefer, in order: a cut of a published analysis with the same objects (quote
it); the trigger thresholds of the data-taking period; an object performance
paper (identification and isolation working points, and the range where their
efficiencies are measured); and a rationale from the background, with the
numbers from the cut flow.

## Pitfalls

- **Weighted samples.** MadGraph's LHE weights carry the cross section, and
  showered events keep them. Every efficiency here is a weighted sum over the
  total weight; a hand count of events is not.
- **Taus.** `tau_h` is the visible momentum of a hadronic tau; a leptonic
  tau's lepton is an `e` or `mu` with `from_tau` true. A tau requirement at
  truth level needs the experiment's identification efficiency applied
  (`Response` in `tools.truth.objects`) before it means anything.
- **Truth level is optimistic.** No fakes, no non-prompt leptons from the
  detector, no resolution tails unless resolution tables are applied. Quote
  instrumental backgrounds from an analysis with the same objects.
- **The order matters** for the cut flow, not for the final efficiency: put
  the cuts in the order a reader should see what each removes.
