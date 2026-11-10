# P4: Pythia8Rivet.h with Rivet 4

**Symptom.** `no matching constructor for initialization of
'Rivet::AnalysisHandler'` when compiling a main program with
`Pythia8Plugins/Pythia8Rivet.h` from Pythia 8.312 against Rivet 4.x.

**Cause.** That header calls `new Rivet::AnalysisHandler(rname)`; Rivet 4
removed the run-name constructor. Also, `pythia8-config --cxxflags` adds
`-std=c++11`, which Rivet 4 headers reject.

**Fix.** Put `-std=c++17` after the Pythia flags. Drive Rivet yourself
(`Pythia8ToHepMC::fillNextEvent`, then `AnalysisHandler::init/analyze`,
`finalize()`, `writeData()`), or use the tool's `rivet_analyses`.
