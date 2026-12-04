# MaRTIn's Standard Model, as a test fixture

`sm.prop.lag`, `sm.vrtx.lag` and `model_SM` are copied unchanged from
MaRTIn's `user_template/models/` at commit 21b1b15
(https://gitlab.com/manstam/martin). They are part of MaRTIn, copyright
Joachim Brod, Emmanuel Stamou and coauthors, licensed under the GNU GPL v3
like heptapod; see each file's header and MaRTIn's COPYING.

They are the reference a correct model is held to: the linter must pass
them without errors, and must fail copies of them with one mistake made.
