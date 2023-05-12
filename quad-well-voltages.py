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

grouping_fourbear4well = [[i] for i in range(1,52) if i not in [13,39,48,50]] # All separate, exclude joined wirebonds and ground plane and RF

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

R = [[0,-900,49.35],[0, -300, 49.35],[0, 300, 49.35],[0,900,49.35]]

vg.electrode_grouping = vg.electrode_grouping[:-1]

#vg.generateCMatrix(R,[[('xx',0)]]*4).dot(genConstraintMatrixFewest(30)[0]) 
def directInvert(tilt):

    # Constrain zz's to be the same but unspecified.
    constraintsZZ = [[('zz',0)]]*4
    CmatZZs = vg.generateCMatrix(R,constraintsZZ)
    for i in range(3):
        CmatZZs[i+1] -= CmatZZs[0]
    CmatZZs = CmatZZs[1:]
    
    # Constrain first derivatives, trap strengths, alignment with RF null 
    constraints = [('xy',0),('yy', yycons),('yz',0)]
    constraints = [('x',0),('y',0),('z',0)] + constraints
    constraints = [[c for c in constraints] for _ in range(4)]
    Cmat = vg.generateCMatrix(R,constraints)
    tcs, _ = vg.target_coeff_conversion(R,constraints)
    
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

def genshims(pos,dir,zone,cs = ['x','y','z']):
    constraints = shimConstraints(dir,zone,1e-4,cs)
    Cmat = vg.generateCMatrix(pos,constraints)
    tcs, _ = vg.target_coeff_conversion(R, constraints)
    shim_voltages = np.linalg.lstsq(Cmat, tcs)
    return shim_voltages[0]

def simpleSolve(pos,constraints):
    Cmat = vg.generateCMatrix(pos,constraints)
    tcs, _ = vg.target_coeff_conversion(pos,constraints)
    return np.linalg.lstsq(Cmat, tcs)[0]

def shimConstraints(dir,zone,shimval,cs):
    constraints = []
    for c in cs:
        constraints += [(c,0)]
    constraints = [[c for c in constraints] for _ in range(4)]
    constraints[zone-1][int(vg.encode_string(dir))-1] = (dir,shimval)
    return constraints

def checkTerm(voltageset,terms):
    return vg.generateCMatrix(R,[[(term,0) for term in terms]]*4).dot(voltageset)


if False:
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

def get2MCstandard(type,zone):
    if type=='main':
        vv = [4.135, -23.594, 4.135,  3.137, -24.681,  3.137, -0.666, -1.693]
    elif type=='xshim':
        vv = [0.252,   0.279, 0.252, -0.252,  -0.279, -0.252, -0.072,  0.072]
    elif type=='yshim':
        vv = [0.1, 0.0, -0.1, 0.1, 0.0, -0.1, 0.0, 0.0]
    elif type=='zshim':
        vv = [0.118,   0.126, 0.118,  0.118,  0.126,  0.118,  0.016,  0.016]
    else:
        print('unrecognized type')
        vv = [0]*8
    if zone==1:
        map = [1,1,1,2,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,8,7,9,9,9,9,9,9,9,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,6,5,4,4,9,4,4,9,9,9,9,9,9,9]
    elif zone==2:
        map = [1,1,1,1,1,1,1,1,2,3,3,3,3,3,3,3,3,3,3,3,3,3,3,8,7,9,9,9,9,9,9,9,6,6,6,6,6,6,6,6,6,6,6,6,6,6,5,4,4,4,4,4,4,4,9,4,4,9,9,9,9,9,9,9]
    elif zone==3:
        map = [1,1,1,1,1,1,1,1,1,1,1,1,1,1,2,3,3,3,3,3,3,3,3,8,7,9,9,9,9,9,9,9,6,6,6,6,6,6,6,6,5,4,4,4,4,4,4,4,4,4,4,4,4,4,9,4,4,9,9,9,9,9,9,9]
    else:
        map = [1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,2,3,3,3,8,7,9,9,9,9,9,9,9,6,6,6,5,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,9,4,4,9,9,9,9,9,9,9]
        if not zone==4:
            print('only four zones supported')
    goodspots = [i[0] for i in vg.electrode_grouping]
    goodspots = [i for i in goodspots if i<26] + [i+7 for i in goodspots if i>25]
    reducedmap = [map[i-1] for i in goodspots]
    loadmap = [vv[m-1] for m in reducedmap]
    return loadmap
    




printvolts(directInvert(30)[0],fbear=True)



