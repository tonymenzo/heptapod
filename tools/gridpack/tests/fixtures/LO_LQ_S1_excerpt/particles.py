# This file was automatically created by FeynRules 2.3.29
# Mathematica version: 8.0 for Mac OS X x86 (64-bit) (October 5, 2011)
# Date: Fri 9 Feb 2018 16:12:13


from __future__ import division
from object_library import all_particles, Particle
import parameters as Param

import propagators as Prop
t = Particle(pdg_code = 6,
             name = 't',
             antiname = 't~',
             spin = 2,
             color = 3,
             mass = Param.MT,
             width = Param.WT,
             texname = 't',
             antitexname = 't~',
             charge = 2/3,
             GhostNumber = 0,
             LeptonNumber = 0,
             Y = 0)

t__tilde__ = t.anti()
S1m13 = Particle(pdg_code = 9000005,
                 name = 'S1m13',
                 antiname = 'S1m13*',
                 spin = 1,
                 color = 3,
                 mass = Param.MS1,
                 width = Param.WS1,
                 texname = 'S1m13',
                 antitexname = 'S1m13*',
                 charge = -1/3,
                 GhostNumber = 0,
                 LeptonNumber = 1,
                 Y = 0)

S1m13__star__ = S1m13.anti()
