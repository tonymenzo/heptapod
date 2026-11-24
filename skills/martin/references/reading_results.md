# Reading a MaRTIn result

`RunMartin` returns the summed result (`diasum`) as FORM prints it,
bracketed in `ep`, and the paths of the FORM (`.sav`) and Mathematica
(`.m`) files. The objects below are what that expression is made of.

## Normalisation

- The sum of diagrams, with the Feynman rules' factors of i: for a two-point
  function of a gauge boson, i Π^{μν} contracted with ε_μ ε*_ν; for a
  vertex, i Γ between external wavefunctions.
- 1/(16π²) per loop is included, so expect `pi^-2` at one loop.
  Dimensional regularisation in d = 4 − 2ε, with ε written `ep`.
- `eM(M)` = (μ/M)^{2ε}, from integrating with mass M. For poles set it to 1
  (`id eM(M?) = 1;`). For finite parts, expand it (MaRTIn manual, FOLD5):

  ```
  id eM(M?) = 1 - 2*ep*Log(M) + 2*ep*Log(mu)
                + 2*ep^2*Log(M)^2 + 2*ep^2*Log(mu)^2 - 4*ep^2*Log(mu)*Log(M);
  ```

- `mIRA`: the auxiliary mass of the infrared rearrangement (`uv`). Its
  terms are not physical; IRA's counterterms remove them. `eM(mIRA)` is
  already set to 1.

Worked normalisation, from the leptoquark test. The top loop in the gluon
self-energy, `uv`:

```
+ ep^-1 * ( + 1/24*ee(fg,su3col,b2,mom,q1,lorentz,q1)*eestar(fg,su3col,b2,mom,q1,lorentz,q1)*i_*pi^-2*G^2
            - 1/24*ee(fg,su3col,b2,mom,q1,lorentz,mu2)*eestar(fg,su3col,b2,mom,q1,lorentz,mu2)*q1.q1*i_*pi^-2*G^2
            + 1/8*ee(...,mu2)*eestar(...,mu2)*i_*pi^-2*mIRA^2*G^2 )
```

That is i(q²g^{μν} − q^μq^ν)Π ε_με*_ν with Π = −g²T_F/(12π²ε) and
T_F = ½, plus an IRA artifact.

## External legs

| Object | Meaning |
|---|---|
| `USp(f, su3col, j1, mom, q)` | u(q) of an incoming fermion f, colour j1 (no colour arguments for leptons) |
| `UbarSp(f, ..., mom, q)` | ū(q) of an outgoing fermion |
| `VSp`, `VbarSp` | v, v̄ of antifermions |
| `DIRAC(n, ...)` | the Dirac string of fermion line n between its spinors: `DIRAC(1,one)` is 1, `DIRAC(1,mu3)` is γ^{μ3}, `DIRAC(1,q1)` is q̸₁, `G5` is γ5. Spinors and `DIRAC` do not commute. |
| `ee(V, [su3col, b,] mom, q, lorentz, mu)` | ε^μ(q) of an incoming vector; `eestar` for an outgoing one. A momentum in the last slot, `ee(...,lorentz,q1)`, is ε·q₁. |
| `pol(S, mom, q, in/out)` | an external scalar (factor 1, kept as a label) |

External colour indices: `j`/`J` for fundamental and `b` for adjoint,
numbered by leg. A fundamental delta between external quarks is already
contracted into the spinors' indices.

## Colour

`docolour` reduces everything to `nc` (N) and contracted deltas. To get
C_F and C_A, use `id nc = 2*CF + 1/nc;` in FOLD5. With the `PRECOLOUR`
f^{abc} projection (three external gluons), the colour factor
f^{abc}f^{abc} = N(N² − 1) appears as `nc^3 - nc`.

## Names in a model written from a UFO

- **Fields:** `f` + the UFO name with `~ + -` spelled `bar p m`. For
  example `t~` → `ftbar`, `W+` → `fWp`, `a` → `fa`, `ghG` → `fghG`.
  Ghost and Goldstone names follow the UFO's own.
- **Couplings:** expressions in the UFO's parameters. A UFO parameter
  whose name MaRTIn already uses is renamed: `ee` → `eex`, because `ee` is
  MaRTIn's polarisation vector. `WriteMartinModel` reports every rename in
  `symbols`.
- **sqrt(2)** is a symbol `sqrt2` with `sqrt2^2 = 2`. MaRTIn's own models
  write `sqrt_(2)`; `CompareMartinResults` identifies the two.
- **Internal UFO parameters** stay symbolic: Yukawas `yt`, CKM entries
  `CKM3x3`, and products like `I2x33`. MadGraph's `parameters.py` defines
  them: e.g. `yt = √2 ymt/vev` and `I2x33 = yt·CKM3x3*`. Note that `ymt` is
  its own input (the Yukawa mass), not `MT`. Substitute them to get numbers
  or to compare with another model; set `ymt = MT` explicitly if that is
  what you mean.
