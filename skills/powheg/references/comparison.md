# Comparing with plain Pythia

Shower an LO sample with the same `6:m0`, `6:mWidth`, `24:m0` and the same
Rivet analyses, then plot both:

```
RivetPlotTool(yoda_paths=["nlo/rivet.yoda", "lo/rivet.yoda"],
              labels=["POWHEG hvq + Py8", "Py8 LO"], analyses=["MC_TTBAR"],
              normalize="area", output_dir="cmp/shape")
```

- For an `MC_` analysis there is no data, so `ratio_reference` (default: the
  first label) is the ratio denominator.
- Draw it twice, with `normalize="none"` (cross sections) and with `"area"`
  (shapes). The NLO/LO σ ratio is about 1.33 for hvq against Pythia's LO
  gg+qq̄ → tt̄.
- Keep legend labels short: long ones are truncated in the plot.
- If you merge per-seed YODAs yourself, run `rivet-merge -e`. Without `-e`,
  rivet-merge treats the files as different processes and sums their cross
  sections: 16 times too large for 16 seeds ([P6](pitfalls/P6-merge-xsec.md)).
