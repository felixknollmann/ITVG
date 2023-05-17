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

pathllnarrow = r'N:\Programs\Ions Share\Comsol Simulations\LLST Variations 2023 (Reens)\triple-finepitch'
namellnarrow = "AngleTrap-narrowRF"

pathbear = r'N:\Programs\Ions Share\TrapFiles\Fourbearer\gridfiles'
namebear = "fourbearer"

path = pathllnarrow
name = namellnarrow

default_constraints = []#('x', 100), ('y', 0), ('z', 0)]

grouping_offset = [[1,2,3],[4,5],[6,7,8,9],[10],[11],[12,13,14,15],[16,17],[18,19,20]]
grouping_standard = [[1,2,3,4],[5],[6,7,8,9],[10],[11],[12,13,14,15],[16],[17,18,19,20]]
grouping_expanded = [[1,2,3],[4],[5],[6],[7,8,9],[10],[11],[12,13,14],[15],[16],[17],[18,19,20]]
grouping_doublewell = [[1],[2],[3],[4,5],[6],[7],[8,9],[10],[11],[12,13],[14],[15],[16,17],[18],[19],[20]]
grouping_full_modLLST = [[i] for i in range(1,22)]

grouping_fourbear4well = [[i] for i in range(1,52) if i not in [13,39,48,50]] # All separate, exclude joined wirebonds and ground plane and RF

start_time = time.time()
vg = VoltageGeneration.VoltageGeneration(
    path,
    name,
    grouping_full_modLLST,
    [22],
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

R = [[0,0,50]]

#vg.electrode_grouping = vg.electrode_grouping[:-1]

#vg.generateCMatrix(R,[[('xx',0)]]*4).dot(genConstraintMatrixFewest(30)[0])
def directInvert(tilt):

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
    for r in [0]:
        CmatXZ = vg.generateCMatrix([[0,r,50]],[[('xx',0),('xz',0),('zz',0)]])
        x = CmatXZ[2]-CmatXZ[0]
        y = 2*CmatXZ[1]
        zz = 1/np.tan(tilt*np.pi/180)
        z = 1/zz-zz
        rows += [y*z-2*x]

    # Now put the matrix together.
    fullMat = np.concatenate((Cmat,rows))
    tcs2 = np.concatenate((tcs,[[0]]*1))
    return np.linalg.lstsq(fullMat, tcs2)

def genshims(pos,dir,zone,cs = ['x','y','z']):
    constraints = shimConstraints(dir,zone,1e-4,cs)
    Cmat = vg.generateCMatrix(pos,constraints)
    tcs, _ = vg.target_coeff_conversion(R, constraints)
    shim_voltages = np.linalg.lstsq(Cmat, tcs)
    return shim_voltages[0]

def genarbshim(term,val=1e-5,constrainTerms=['x','y','z','xx','yy','zz','xy','yz','xz']):
    if term in constrainTerms:
        constrainTerms.remove(term)
    constraints = [(c,0) for c in constrainTerms]
    constraints += [(term,val)]
    constraints = vg.sortCons([constraints])
    Cmat = vg.generateCMatrix(R,constraints)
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
    return vg.generateCMatrix(R,[[(term,0) for term in terms]]).dot(voltageset)


if False:
    if [21] in vg.electrode_grouping:
        vg.electrode_grouping.remove([51])
    x1 = genshims(R,'x',1)
    y1 = genshims(R,'y',1)
    z1 = genshims(R,'z',1)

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


def switchvolts(vv):
    return [vv[i] for i in [0,1,2,7,6,5,4,3]]

def get2MCstandard(type):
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
    return switchvolts(vv)


printvolts(directInvert(30)[0])


def printer(x):
    if type(x)==type(np.array([0])):
        x = x.tolist()
    if len(x)==1:
        if type(x[0])==type([]):
            x = x[0]
    for i in x:
        if type(i)==type([]):
            print(i[0])


def multiCheck(x):
    printer(x)
    print(' ')
    c = checkTerm(x,['const','x','y','z','xx','yy','zz','xy','xz','yz'])
    printer(c)

conlist = ['x','y','z','xx','yy','zz','xy','yz','xz']

# This method scripts the process of generating voltages and shims
# and attempting to shim strong local perturbations with
# different voltage sets.
def studyPerturbationRecovery():
    # Constraints to print out
    printCons = ['const','x','y','z','xx','yy','zz','xy','xz','yz']
    tn = len(printCons) # number of terms (10)
    
    # Primary solve, no charging
    mainSol = directInvert(30)[0]
    mainSolTerms = checkTerm(mainSol,printCons)
    
    # Matrices to load up, forming a table
    fullMatrix = mainSol
    fullTermMatrix = mainSolTerms
    
    # Solve for the shims
    for shim in ['x','y','z']:
        shimCons = ['x','y','z','xx','yy','xy','yz','xz']
        thisShim = genarbshim(shim,1e-4,constrainTerms=shimCons)
        fullMatrix = np.hstack((fullMatrix,thisShim))
        fullTermMatrix = np.hstack((fullTermMatrix,checkTerm(thisShim,printCons)))
        globals()['shim_'+shim] = thisShim
    
    # And the curvature shim
    curveShim = genarbshim('yy',1e-5,constrainTerms=['x','y','z','xy','yz','xz'])
    fullMatrix = np.hstack((fullMatrix,curveShim))
    fullTermMatrix = np.hstack((fullTermMatrix,checkTerm(curveShim,printCons)))
    
    # Copy over perturbations, computed using 4bear_charging.mph currently only on 556358-MITLL.
    p1Von461 = [0.018732,5.4393E-4,3.1570E-7,-2.0002E-4,1.5008E-5,-1.0838E-5,-3.6469E-6,3.0925E-7,-1.7364E-5,-4.3675E-7]
    p1Von1033 = [0.018732,-5.4393E-4,3.1570E-7,-2.0002E-4,1.5008E-5,-1.0838E-5,-3.6469E-6,-3.0925E-7,1.7364E-5,-4.3675E-7]
    p1Von674 = [0.018976,9.8327E-8,5.5105E-4,-2.0098E-4,-1.1183E-5,1.4490E-5,-4.3156E-6,-2.0546E-7,2.2236E-7,-1.6667E-5]
    p1Von687 = [0.018976,9.8327E-8,-5.5105E-4,-2.0098E-4,-1.1183E-5,1.4490E-5,-4.3156E-6,2.0546E-7,2.2236E-7,1.6667E-5]
    p1Von422 = [0.018692,3.8381E-4,3.8387E-4,-1.9895E-4,1.9205E-6,2.3561E-6,-3.6854E-6,1.2812E-5,-1.1977E-5,-1.2212E-5]
    p1VinSlot = [0.0032390,-7.8503E-9,9.4947E-5,-3.5532E-5,-2.0308E-6,2.5280E-6,-6.8337E-7,-4.1032E-8,4.3489E-8,-2.9274E-6]
    p1VinBothSlots =    [0.0064608,-5.4579E-8,4.6926E-7,-7.0121E-5,-3.9803E-6,5.1628E-6,-1.3143E-6,-2.5277E-8,5.3928E-8,5.8387E-8]
    p1VinBothSlotsY10 = [0.0067248,-5.8068E-8,5.1234E-5,-8.8084E-5,-4.4328E-6,4.6559E-6,1.0779E-7,3.4728E-8,-7.4209E-8,-3.7178E-6]
    purePerturbations = [lk for lk in locals().keys() if lk.startswith('p1V')]
    colformat = lambda x:np.ndarray.reshape(np.array(x),[tn,1])
    
    # Put them together into perturbing charge configurations that will be studied.
    charge_2Von461and1033 = 2*colformat(p1Von1033) + 2*colformat(p1Von461)
    charge_4Von461 = 4*colformat(p1Von461)
    #p2Von461Y20 = [0.066979,0.0018110,-7.2501E-4,-5.6035E-4,4.4774E-5,-2.2773E-5,-1.9803E-5,-3.1681E-5,-4.8742E-5,2.0014E-5]
    charge_2Von674and687 = -2*colformat(p1Von687) - 2*colformat(p1Von674)
    charge_10VBothSlots = -10*colformat(p1VinBothSlots)
    charge_10VBothSlotsOffset = -10*colformat(p1VinBothSlotsY10)
    chargeTypes = [v for (k,v) in locals().items() if k.startswith('charge_')]
    
    
    # Append them to the fullMatrix tables
    for chargeVal in chargeTypes:
        fullMatrix = np.hstack((fullMatrix,np.full([21,1],0)))
        fullTermMatrix = np.hstack((fullTermMatrix,chargeVal))
        
    # Solve perturbations with simple shimming
    for chargeVal in chargeTypes:
        base = np.copy(mainSol)
        for xyz in ['x','y','z']:
            base -= globals()['shim_'+xyz]*chargeVal[printCons.index(xyz)]/1e-4
        terms = checkTerm(base,printCons)
        
        fullMatrix = np.hstack((fullMatrix,base))
        fullTermMatrix = np.hstack((fullTermMatrix,terms+chargeVal))
    
    # Solve perturbations with curvature shimming
    for chargeVal in chargeTypes:
        base = np.copy(mainSol)
        for xyz in ['x','y','z']:
            base -= globals()['shim_'+xyz]*chargeVal[printCons.index(xyz)]/1e-4
        base -= curveShim*chargeVal[printCons.index('yy')]/1e-5
        terms = checkTerm(base,printCons)
        
        fullMatrix = np.hstack((fullMatrix,base))
        fullTermMatrix = np.hstack((fullTermMatrix,terms+chargeVal))
    
    # Full knowledge shim using inverted perturbation
    for chargeVal in chargeTypes:
        invertCons = ['x','y','z','xx','xy','xz','yy','yz']
        cons = [[(cStr,-chargeVal[printCons.index(cStr)]) for cStr in invertCons]]
        Cmat = vg.generateCMatrix(R,cons)
        tcs, _ = vg.target_coeff_conversion(R,cons)
        invert = np.linalg.lstsq(Cmat, tcs)[0]
        terms = checkTerm(invert,printCons)
        
        fullMatrix = np.hstack((fullMatrix,mainSol+invert))
        fullTermMatrix = np.hstack((fullTermMatrix,mainSolTerms+terms+chargeVal))
        
    # Invert perturbations with full knowledge
    for chargeVal in chargeTypes:
        invertCons = ['x','y','z','xx','xy','xz','yy','yz']
        cons = [[(cStr,-chargeVal[printCons.index(cStr)]) for cStr in invertCons]]
        Cmat = vg.generateCMatrix(R,cons)
        tcs, _ = vg.target_coeff_conversion(R,cons)
        invert = np.linalg.lstsq(Cmat, tcs)[0]
        terms = checkTerm(invert,printCons)
        
        fullMatrix = np.hstack((fullMatrix,invert))
        fullTermMatrix = np.hstack((fullTermMatrix,terms))
    
    
    # How wide is this thing?
    width = max(np.shape(fullMatrix))
    
    # Convert length units to millimeters from microns:
    scales = np.array([1,1e3,1e3,1e3,1e6,1e6,1e6,1e6,1e6,1e6])
    scales = np.reshape(scales,(tn,1))
    scales = np.repeat(scales,width,axis=1)
    fullTermMatrix = fullTermMatrix*scales
    
    # Now export the fullMatrix and fullTermMatrix in a reasonable way.
    # for some reason I can't use pip on this machine.
    out = ''
    both = np.vstack((fullTermMatrix,np.full([1,width],0),fullMatrix))
    for row in both:
        for el in row:
            if abs(el)<1e-12:
                el = 0
            out += (str(el)+' ')
        out += '\n'
    with open('output.dat','w') as f:
        f.write(out)

studyPerturbationRecovery()

