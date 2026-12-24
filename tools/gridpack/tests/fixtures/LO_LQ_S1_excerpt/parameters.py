# This file was automatically created by FeynRules 2.3.29
# Mathematica version: 8.0 for Mac OS X x86 (64-bit) (October 5, 2011)
# Date: Fri 9 Feb 2018 16:12:13



from object_library import all_parameters, Parameter


from function_library import complexconjugate, re, im, csc, sec, acsc, asec, cot

# User-defined parameters.
MS1 = Parameter(name = 'MS1',
                nature = 'external',
                type = 'real',
                value = 650.,
                texname = '\\text{MS1}',
                lhablock = 'LQPARAM',
                lhacode = [ 1 ])
MT = Parameter(name = 'MT',
               nature = 'external',
               type = 'real',
               value = 172,
               texname = '\\text{MT}',
               lhablock = 'MASS',
               lhacode = [ 6 ])

WS1 = Parameter(name = 'WS1',
                nature = 'internal',
                type = 'real',
                value = '(MS1*(2*abs(yLL1x1)**2 + 2*abs(yLL1x2)**2 + 2*abs(yLL1x3)**2 + 2*abs(yLL2x1)**2 + 2*abs(yLL2x2)**2 + 2*abs(yLL2x3)**2 + abs(yLL3x1)**2 + abs(yLL3x2)**2 + abs(yLL3x3)**2 + abs(yRR1x1)**2 + abs(yRR1x2)**2 + abs(yRR1x3)**2 + abs(yRR2x1)**2 + abs(yRR2x2)**2 + abs(yRR2x3)**2) + ((MS1**2 - ymt**2)**2*(abs(yLL3x1)**2 + abs(yLL3x2)**2 + abs(yLL3x3)**2 + abs(yRR3x1)**2 + abs(yRR3x2)**2 + abs(yRR3x3)**2))/MS1**3)/(16.*cmath.pi)',
                texname = '\\text{WS1}')
