'''

Messing around with ITVG

D. Reens

9/27/2021

Generated voltages for trapping between two fingers. 




'''

import time

#import matplotlib.pyplot as plt
import numpy as np
import scipy

import VoltageGeneration

from pprint import pprint as pp

#print(VoltageGeneration.VoltageGeneration.__init__.__doc__)

pathllst = r'N:\Programs\Ions Share\TrapFiles\LL Standard Traps\GridFiles'
namellst = "AngleTrap_Skinny_Subsample_Full_Potential"

pathbear = r'N:\Programs\Ions Share\TrapFiles\Fourbearer\gridfiles'
namebear = "fourbearer"

path = pathbear
name = namebear

default_constraints = [('x', 0), ('y', 0), ('z', 0)]

grouping_offset = [[1,2,3],[4,5],[6,7,8,9],[10],[11],[12,13,14,15],[16,17],[18,19,20]]
grouping_standard = [[1,2,3,4],[5],[6,7,8,9],[10],[11],[12,13,14,15],[16],[17,18,19,20]]
grouping_doublewell = [[1],[2],[3],[4,5],[6],[7],[8,9],[10],[11],[12,13],[14],[15],[16,17],[18],[19],[20]]

grouping_fourbear4well = [[i] for i in range(1,52) if i not in [13,39,50]] # All separate, exclude joined wirebonds

start_time = time.time()
vg = VoltageGeneration.VoltageGeneration(
    path,
    name,
    grouping_fourbear4well,
    [51],
    order=4,
    f_cons=default_constraints,
    rf_omega=2*np.pi*37.7e6,
    v_rf=[50],
    scale=1e-6,
)
print("Imported grid files in {:.2f} s".format(time.time() - start_time))

amu = 1.66053904e-27  # kg
m_ion = 88 * amu  # for Sr88
ax_freq = 1.3e6

yycons = 0.5 * m_ion * (2 * np.pi * ax_freq)**2 * (1e-6)**2 / 1.602e-19  # 1/2 m omega^2
xxcons = -2 * yycons
zzcons = 1 * yycons

constraints = [('yy', yycons), ('xx', xxcons), ('zz', zzcons), ('xy', 0), ('yz', 0), ('xz', 0)]
constraints = [constraints]*4

R = [[0, 300, 50],[0, -300, 50],[0,900,50],[0,-900,50]]

def genvolts(pos):
    t = time.time()
    app_voltages = vg.findControlVoltages([pos], cons=[constraints])
    print("Perpendicular Voltages:") 
    pp(app_voltages)
    print("\nTime taken: {:.3f} s".format(time.time()-t))




def genvoltstilt(pos,tilt,**fcvopts):
    t = time.time()
    xxt, xzt, zzt = VoltageGeneration.rotate_coeffs(np.radians(tilt), xxcons, 0, zzcons)
    constraints = [('yy', yycons), ('xx', xxt), ('zz', zzt), ('xz', xzt), ('xy', 0), ('yz', 0)]
    tilted_voltages = vg.findControlVoltages(pos, cons=[constraints]*4, **fcvopts)
    return tilted_voltages
    #print("Tilted Voltages: %s")
    #pp(tilted_voltages)
    #ungrouped_voltages = vg.ungroup_configuration(tilted_voltages)
    #print("ungrouped tilted voltages:")
    #pp(ungrouped_voltages)
    #print("Time taken: {:.3f} s".format(time.time()-t))
tilted_voltages = genvoltstilt(R,20)

def printvolts(vvv,fbear=False):
    vv = vvv.tolist()
    if fbear:
        vv[11:12] *= 2
        vv[37:38] *= 2
        vv[48:49] *= 2
    out = "["
    for t in vv:
        out += "%.2f, " %(t)
    out = out[:-2] + "]"
    print(out)
    
printvolts(tilted_voltages,fbear=True)

def switchvolts(vv):
    return [vv[i] for i in [0,1,2,7,6,5,4,3]]






