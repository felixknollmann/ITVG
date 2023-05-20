import time
import matplotlib.pyplot as plt
import numpy as np
import math
from VoltageGeneration import *
from test_data import *

grid_path = r'C:\Users\Agustin Valdes\Desktop\UROP\Quanta\Shuttling\ITVG\AngleTrap'
grid_name = "AngleTrap_Skinny_Subsample_Full_Potential"
electrode_grouping = [[x] for x in range(1, 21)]
rf_electrodes = [21]
order = 4
f_cons = [('x', 0), ('y', 0), ('z', 0)]
custom_fit = None
rf_omega = 2*np.pi*46e6
m = 40* amu
v_rf = [0]
scale = 1e-6
fit_ranges = [5e-6, 10e-6, 5e-6]
rf_axis = 'y'

start_time = time.time()

if len(rf_electrodes) == 0:
        raise ValueError("Need at least one rf electrode!")
elif len(rf_electrodes) > 1:
    raise NotImplementedError("Only one rf electrode supported!")

rf_electrodes = tuple(rf_electrodes)
v_rf = v_rf[0]
trap_length_scale = 5e-6 / scale

unit_potentials, spaces = import_unit_potentials(
    grid_path, grid_name, rf_electrodes, v_rf, m,
    rf_omega, scale, verbose=False)

xs, ys, zs = spaces

fit_ranges = np.array(fit_ranges) / scale

if rf_axis not in ['x', 'y', 'z']:
    raise ValueError('rf axis not x, y, or z')
if rf_axis != 'y':
    raise NotImplementedError('support for non-y axes not yet built')

default_constraints = f_cons
if custom_fit is None:
    fit_functions = generate_fit_functions(order=order)
else:
    fit_functions = createCustomFit(custom_fit, f_cons)
fit_functions['const'] = lambda R: 1  # DC offset

# TODO: rename or otherwise make clearer
function_map = {k: ind for (ind, k) in enumerate(fit_functions.keys())}
Fvec = [fit_functions[k] for k in fit_functions.keys()]
evalFvec = lambda Rin: [Fs(Rin)*np.ones(np.shape(Rin)[1]) for Fs in Fvec]
coeff_cache = {}
prev_voltages = None


electrode_ordering = [
    "S6", "S7", "S8", "S9", "S10", "S11", "S12", "S13", "S14",
    "S24", "S25",
    "N6", "N7", "N8", "N9", "N10", "N11", "N12", "N13", "N14",

] #not including rf

R = [0, 0, 50] # point to place potential / location of ion

yycons = 0.5 * m * (2 * np.pi * 2e6)**2 * (1e-6)**2 / 1.602e-19  # 1/2 m omega^2
xxcons = -4 * yycons
zzcons = 3 * yycons

T = np.radians(15) #tilt angle in radians 
xzcons = math.tan(2*T)*(xxcons + zzcons)/2 
 
constraints = [('x', 0), ('y', 0), ('z', 0), ('xy', 0), ('xz', xzcons), ('yy', yycons), ('yz', 0)]

i = 1
for case in cases:     
     out = findControlVoltages([case['R']], electrode_grouping, fit_functions, function_map, coeff_cache,
                                    spaces, fit_ranges, unit_potentials, Fvec, mass = 40*amu, cons=[constraints])
     if out == case['result']:
        print(f'Case {i} passed.')
     else:
        print(f"Case {i} failed. Produced {out}, not {case['result']}")
     i+=1
     
