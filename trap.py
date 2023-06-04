import time
import numpy as np
import math
from test_data import cases

from VoltageGeneration import import_unit_potentials, findControlVoltages, parse_out, sort_constraints

# set once ##########
grid_path = r'C:\Users\Agustin Valdes\Desktop\UROP\Quanta\Shuttling\ITVG\AngleTrap'
grid_name = "AngleTrap_Skinny_Subsample_Full_Potential"
electrode_grouping = tuple([(x,) for x in range(1, 21)])
rf_electrodes = tuple([21])
amu = 1.66053904e-27  # in kg
m = 40* amu
v_rf = 0
scale = 1e-6

fit_ranges = tuple(x/scale for x in [5e-6, 10e-6, 5e-6])
rf_axis = 'y'
trap_length_scale = 5e-6 / scale
rf_omega = 2*np.pi*46e6 # will want to adjust later by separating from compute pseudopot

start_time = time.time()
unit_potentials, spaces = import_unit_potentials(
    grid_path, grid_name, rf_electrodes, v_rf, m,
    rf_omega, scale, verbose=False)

#probably could clean this up!

upots = [x for x in range(len(unit_potentials)+1)]
for k in unit_potentials.keys():
    upots[k] = unit_potentials[k]

unit_potentials = tuple(upots)


spaces = tuple([tuple(array) for array in spaces])

print("Imported grid files in {:.2f} s".format(time.time() - start_time))

electrode_ordering = [
    "S6", "S7", "S8", "S9", "S10", "S11", "S12", "S13", "S14",
    "S24", "S25",
    "N6", "N7", "N8", "N9", "N10", "N11", "N12", "N13", "N14",
] 
#####################


R = (0, 0, 50) # point to place potential / location of ion
trap_freq = 2e6
shims = (0,0,0)

yycons = 0.5 * m * (2 * np.pi * trap_freq)**2 * (1e-6)**2 / 1.602e-19  # 1/2 m omega^2
xxcons = -4 * yycons
zzcons = 3 * yycons

T = np.radians(15) #tilt angle in radians 
xzcons = math.tan(2*T)*(xxcons + zzcons)/2 
 
constraints = [('x', shims[0]), ('y', shims[1]), ('z', shims[2]), ('xy', 0), ('xz', xzcons), ('yy', yycons), ('yz', 0)]

constraints = tuple(sort_constraints(constraints, max([len(tups[0]) for tups in constraints])))

volts, ls_coeffs = findControlVoltages([R], electrode_grouping,
                                     spaces, fit_ranges, unit_potentials, mass = 40*amu, cons=[constraints], prnt = True)


i = 1
for case in cases:
     start = time.time()
     out = findControlVoltages((case['R'],), electrode_grouping, spaces, fit_ranges, unit_potentials, mass = 40*amu, cons=tuple([constraints]))
    
     print("Voltages computed in {:.2f} s".format(time.time() - start))
 
     if out[0] == case['result'][0]:
        print(f"Case {i} passed; R = {case['R']}")
     else:
        print(f"Case {i} failed. Produced {out}, not {case['result']}")
     i+=1


'''
add back in (OOP)
- ndsp requires class (only need to import grid files ones, trap and species specific stuff)


- new file itvg(cooler name).py
-- class with name of new version
 ---- init (stuff that can be done once
 ----- arguments for those things
 ------ config file (json, yml) that it reads from instead of cl arguments list
-- find voltages method taking in args for find control voltages function


---3 methods 
----init
-----parse json file
----readout: what parameters was i given?
---- voltagegeneration fnc

caching

-read up on what's cacheable (list ->tuples for ex)
-- make sure that nothing breaks when converting to tuples
--- timing... a few milliseconds should be fine
----- 1/10 of a second is kinda slow
'''