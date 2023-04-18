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

default_constraints = []#('x', 100), ('y', 0), ('z', 0)]

grouping_offset = [[1,2,3],[4,5],[6,7,8,9],[10],[11],[12,13,14,15],[16,17],[18,19,20]]
grouping_standard = [[1,2,3,4],[5],[6,7,8,9],[10],[11],[12,13,14,15],[16],[17,18,19,20]]
grouping_doublewell = [[1],[2],[3],[4,5],[6],[7],[8,9],[10],[11],[12,13],[14],[15],[16,17],[18],[19],[20]]

grouping_fourbear4well = [[i] for i in range(1,52) if i not in [13,39,48,50]] # All separate, exclude joined wirebonds and ground plane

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
xxcons = -0.2 * yycons
zzcons = -0.8 * yycons

constraints = [('yy', yycons), ('xx', xxcons), ('zz', zzcons), ('xy', 0), ('yz', 0), ('xz', 0)]
constraints = [constraints]*4

R = [[0,-900,49.35],[0, -300, 49.35],[0, 300, 49.35],[0,900,49.35]]

def genvolts(pos):
    t = time.time()
    app_voltages = vg.findControlVoltages([pos], cons=[constraints])
    print("Perpendicular Voltages:") 
    pp(app_voltages)
    print("\nTime taken: {:.3f} s".format(time.time()-t))

def genConstraints4Traps(tilt):
    xxt, xzt, zzt = VoltageGeneration.rotate_coeffs(np.radians(tilt), xxcons, 0, zzcons)
    constraints = [('xx', xxt), ('xz', xzt), ('yz', 0), ('zz', zzt)]
    constraints = [('x',0),('y',0),('z',0)] + constraints
    constraints = [[c for c in constraints] for d in range(4)]
    return constraints

def genConstraintMatrixFewest(tilt):
    # Constrain zz's to be the same but unspecified.
    constraintsZZ = [[('zz',0)]]*4
    CmatZZs = vg.generateCMatrix(R,constraintsZZ)
    for i in range(3):
        CmatZZs[i+1] -= CmatZZs[0]
    
    CmatZZs = CmatZZs[1:]
    
    # Constrain first derivatives, trap strengths, alignment with RF null 
    constraints = [('xy',0),('yy', yycons),('yz',0)]
    constraints = [('x',0),('y',0),('z',0)] + constraints
    constraints = [[c for c in constraints] for d in range(4)]
    Cmat = vg.generateCMatrix(R,constraints)
    tcs = vg.target_coeff_conversion(R,constraints)
    
    # Constrain tilts.
    # # Oh hey it factorizes!
    # # x=c-a, y=2b, z = cot(T)
    # # (x+yz)^2 = x^2+y^2
    # # 2xyz + y^2z^2 = y^2
    # # 2xz = y(1-z^2)
    # # 2x = y(1/z - z)
    rows = []
    for r in [-900,-300,300,900]:
        CmatXZ = vg.generateCMatrix([[0,r,49.35]],[[('xx',0),('xz',0),('zz',0)]])
        x = CmatXZ[2]-CmatXZ[0]
        y = 2*CmatXZ[1]
        zz = 1/np.tan(tilt*np.pi/180)
        z = 1/zz-zz
        rows += [y*z-2*x]
    
    # Now put the matrix together.
    fullMat = np.concatenate((Cmat,CmatZZs,rows))
    tcs2 = np.concatenate((tcs,[[0]]*7))
    return np.linalg.lstsq(fullMat, tcs2)

genConstraintMatrixFewest(10)[0]




    return constraints

def genvoltstilt(pos,tilt,futz,**fcvopts):
    t = time.time()
    xxt, xzt, zzt = VoltageGeneration.rotate_coeffs(np.radians(tilt), xxcons, 0, zzcons)
    constraints = [('yy', yycons), ('xx', xxt), ('zz', zzt), ('xz', xzt), ('xy', 0), ('yz', 0),('yyy',0),('yyz',0)]
    constraints = [('x',0),('y',0),('z',0)] + constraints
    constraints = [[c for c in constraints] for d in range(4)]
    constraints[1] += [('xyy',0)]
    constraints[2] += [('xyy',0)]
    constraints[3][1] = ('y',futz)
    print(constraints)
    tilted_voltages = vg.findControlVoltages(pos, cons=constraints, **fcvopts)
    return tilted_voltages
    #print("Tilted Voltages: %s")
    #pp(tilted_voltages)
    #ungrouped_voltages = vg.ungroup_configuration(tilted_voltages)
    #print("ungrouped tilted voltages:")
    #pp(ungrouped_voltages)
    #print("Time taken: {:.3f} s".format(time.time()-t))

#tilted_voltages2 = genvoltstilt(R,10,1e-4,epss=1e-5)
#tilted_voltages1 = genvoltstilt(R,10,-1e-4,epss=1e-5)
#a = tilted_voltages2 - tilted_voltages1
#biggest = np.array(a)
#biggest[abs(a)<max(abs(a))/2]=0
#biggest

def genshims(pos,dir,zone,**fcvopts):
    constraints = shimConstraints(dir,zone,1e-4)
    Cmat = vg.generateCMatrix(pos,constraints)
    tcs =     vg.target_coeff_conversion(R, constraints)
    shim_voltages = np.linalg.lstsq(Cmat, tcs)
    return shim_voltages[0]

def simpleSolve(pos,constraints):
    Cmat = vg.generateCMatrix(pos,constraints)
    tcs = vg.target_coeff_conversion(pos,constraints)
    return np.linalg.lstsq(Cmat, tcs)[0]

def shimConstraints(dir,zone,shimval):
    constraints =  [('x',0),   ('y',0),   ('z',0)  ]
    #constraints += [('yy', 0), ('xx', 0), ('zz', 0)]
    #constraints += [('xz', 0), ('xy', 0), ('yz', 0)]
    #constraints += [('yyy',0), ('yyyy',0)]
    constraints = [[c for c in constraints] for _ in range(4)]
    #constraints += [[d for d in [('x',0),('y',0),('z',0)]] for _ in range(3)]
    #constraints[5] += [('yy',0)]
    #constraints[1] += [('xxxx',0)]
    #constraints[2] += [('xxxx',0)]
    constraints[zone-1][int(vg.encode_string(dir))-1] = (dir,shimval)
    return constraints

if True:
    if [51] in vg.electrode_grouping:
        vg.electrode_grouping.remove([51])
    x1 = genshims(R,'x',1)
    x2 = genshims(R,'x',2)
    x3 = genshims(R,'x',3)
    x4 = genshims(R,'x',4)
    y1 = genshims(R,'y',1)
    y2 = genshims(R,'y',2)
    y3 = genshims(R,'y',3)
    y4 = genshims(R,'y',4)
    z1 = genshims(R,'z',1)
    z2 = genshims(R,'z',2)
    z3 = genshims(R,'z',3)
    z4 = genshims(R,'z',4)

def printvolts(vvv,fbear=False):
    vv = np.squeeze(vvv).tolist()
    if fbear:
        vv[11:12] *= 2
        vv[37:38] *= 2
        vv[47:47] = [0]
        vv[48:49] *= 2
    out = "["
    for t in vv:
        out += "%.4f\n" %(t)
    out = out[:-2] + "]"
    print(out)

if True:
    cc = genConstraints4Traps(10)
    vv = simpleSolve(R,cc)
    printvolts(vv,fbear=True)


def printAllShims():
    out = ""
    for i in range(len(x1)+4):
        for dir in ['x','y','z']:
            for zone in range(1,5,1):
                vv = np.squeeze(globals()[f"{dir}{zone}"]).tolist()
                vv[11:12] *= 2
                vv[37:38] *= 2
                vv[47:47] = [0]
                vv[48:49] *= 2
                out += f"{vv[i]:.6f},"
        out = out[:-1] + "\n"
    print(out)

#printAllShims()



#printvolts(tilted_voltages,fbear=True)

def switchvolts(vv):
    return [vv[i] for i in [0,1,2,7,6,5,4,3]]