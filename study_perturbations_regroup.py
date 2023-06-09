'''

Messing around with ITVG

D. Reens

5/18/23

Studying perturbations caused by charging on photonic aspects of ion trapping chips.

'''

import time
from pprint import pprint as pp

#import matplotlib.pyplot as plt
import numpy as np
import scipy

import VoltageGeneration


#print(VoltageGeneration.VoltageGeneration.__init__.__doc__)

pathllst = r'N:\Programs\Ions Share\TrapFiles\LL Standard Traps\GridFiles'
namellst = "AngleTrap_Skinny_Subsample_Full_Potential"

pathllnarrowTF = r'N:\Programs\Ions Share\Comsol Simulations\LLST Variations 2023 (Reens)\triple-finepitch-noRecover'
pathllnarrowTS = r'N:\Programs\Ions Share\Comsol Simulations\LLST Variations 2023 (Reens)\triple-standardpitch'
pathllnarrowDF = r'N:\Programs\Ions Share\Comsol Simulations\LLST Variations 2023 (Reens)\double-finepitch'
pathllnarrowDS = r'N:\Programs\Ions Share\Comsol Simulations\LLST Variations 2023 (Reens)\double-standardpitch'
namellnarrow = "AngleTrap-narrowRF"

pathBalrog = r'N:\Programs\Ions Share\TrapFiles\Balrog\GridHalfBalrog'
pathBalrog2 = r'N:\Programs\Ions Share\TrapFiles\Balrog\MoreQuadrants'
pathBalrog3 = r'N:\Programs\Ions Share\TrapFiles\Balrog\MoreRails'
nameBalrog = namellnarrow

triple_bare = [[i] for i in range(1,22)]
double_bare = [[i] for i in range(1,21)]
half_Balrog = [[i] for i in range(1,31)]
triple_grail = [[i] for i in range(1,22) if not i==11]
triple_tquad = [[1,21]] + [[i] for i in range(2,21)]
double_tquad = [[1,20]] + [[i] for i in range(2,20)]
tie_quads = [[1,9]] + [[i] for i in range(2,9)]+[[10],[11],[12],[13,21]] + [[i] for i in range(14,21)]
tie_rails = [[10,11]]+ [[i] for i in range(1,21) if not (i==10 or i==11)]
balrog_quads = [[i] for i in range(1,39) if not (i==1 or i==10 or i==16 or i==25)]
balrog_rails = [[i] for i in range(1,43) if not (i in [31,32,33,34,35,36,37,38])]

paths = [pathllst, pathllnarrowDS, pathllnarrowDF, pathllnarrowTS, pathllnarrowTF]*2 + [pathllnarrowTS, pathllnarrowTF]*2 
paths += [pathllst]*2 + [pathBalrog, pathBalrog2, pathBalrog3]
names = ([namellst] + [namellnarrow]*4)*2 + [namellnarrow]*4 + [namellst]*2 + [nameBalrog]*3
groups = [double_bare]*3 + [triple_bare]*2 + [double_tquad]*3 + [triple_tquad]*2 + [triple_grail]*2 
groups += [tie_quads]*2 + [tie_rails]*2 + [half_Balrog,balrog_quads,balrog_rails]


studyNums = [18]
voltageObjects = []

start_time = time.time()
for i in studyNums: #range(len(groups)):
    voltageObjects += [VoltageGeneration.VoltageGeneration(
        paths[i],
        names[i],
        groups[i],
        [100],
        order=4,
        f_cons=[],
        rf_omega=2*np.pi*37.7e6,
        v_rf=[50],
        scale=1e-6,
)]
print("Imported grid files in {:.2f} s".format(time.time() - start_time))

amu = 1.66053904e-27  # kg
m_ion = 88 * amu  # for Sr88
ax_freq = 1.3e6
yycons = 0.5 * m_ion * (2 * np.pi * ax_freq)**2 * (1e-6)**2 / 1.602e-19  # 1/2 m omega^2

R = [[0,300,50]]


#checkTilt(R=R,deriv2list=[91.86,30.43,-125.41,-0.35,40.66,37.18])
#checkTilt(R=R,deriv2list=[91.66,30.43,-120.58, 0.25,39.38,-0.58])
#checkTilt(R=R,deriv2list=[47.67,-21.20,-25.08,0.25,39.38,-0.58])


    

# This method scripts the process of generating voltages and shims
# and attempting to shim strong local perturbations with
# different voltage sets.
def studyPerturbationRecovery(vg,outNum):
    # Constraints to print out
    printCons = ['const','x','y','z','xx','yy','zz','xy','xz','yz']
    tn = len(printCons) # number of terms (10)

    # Primary solve, no charging
    mainSol = vg.directInvert(R,yycons,30)
    mainSolTerms = vg.checkTerm(R,mainSol,printCons)
    mainSolTilts = vg.checkTilt(R=R,deriv2list=mainSolTerms[4:])

    # Matrices to load up, forming a table
    fullMatrix = mainSol
    fullTermMatrix = mainSolTerms
    fullTiltMatrix = mainSolTilts

    # Solve for the shims
    for shim in ['x','y','z']:
        shimCons = ['x','y','z','xx','yy','xy','yz','xz']
        thisShim = vg.directShim(shim,1e-4, R=R)
        fullMatrix = np.hstack((fullMatrix,thisShim))
        fullTermMatrix = np.hstack((fullTermMatrix,vg.checkTerm(R,thisShim,printCons)))
        fullTiltMatrix = np.hstack((fullTiltMatrix,vg.checkTilt(R=R,voltages=thisShim)))
        globals()['shim_'+shim] = thisShim

    # And the curvature shim
    curveShim = vg.directShim('yy',1e-5,R=R)
    fullMatrix = np.hstack((fullMatrix,curveShim))
    fullTermMatrix = np.hstack((fullTermMatrix,vg.checkTerm(R,curveShim,printCons)))
    fullTiltMatrix = np.hstack((fullTiltMatrix,vg.checkTilt(R=R,voltages=curveShim)))

    # Copy over perturbations, computed using 4bear_charging.mph currently only on 556358-MITLL.
    p1Von461 = [0.018732,5.4393E-4,3.1570E-7,-2.0002E-4,1.5008E-5,-1.0838E-5,-3.6469E-6,3.0925E-7,-1.7364E-5,-4.3675E-7]
    p1Von1033 = [0.018732,-5.4393E-4,3.1570E-7,-2.0002E-4,1.5008E-5,-1.0838E-5,-3.6469E-6,-3.0925E-7,1.7364E-5,-4.3675E-7]
    p1Von674 = [0.018976,9.8327E-8,5.5105E-4,-2.0098E-4,-1.1183E-5,1.4490E-5,-4.3156E-6,-2.0546E-7,2.2236E-7,-1.6667E-5]
    p1Von687 = [0.018976,9.8327E-8,-5.5105E-4,-2.0098E-4,-1.1183E-5,1.4490E-5,-4.3156E-6,2.0546E-7,2.2236E-7,1.6667E-5]
    p1Von422 = [0.018692,3.8381E-4,3.8387E-4,-1.9895E-4,1.9205E-6,2.3561E-6,-3.6854E-6,1.2812E-5,-1.1977E-5,-1.2212E-5]
    p1VinSlot = [0.0032390,-7.8503E-9,9.4947E-5,-3.5532E-5,-2.0308E-6,2.5280E-6,-6.8337E-7,-4.1032E-8,4.3489E-8,-2.9274E-6]
    p1VinBothSlots =    [0.0064608,-5.4579E-8,4.6926E-7,-7.0121E-5,-3.9803E-6,5.1628E-6,-1.3143E-6,-2.5277E-8,5.3928E-8,5.8387E-8]
    p1VinBothSlotsY10 = [0.0067248,-5.8068E-8,5.1234E-5,-8.8084E-5,-4.4328E-6,4.6559E-6,1.0779E-7,3.4728E-8,-7.4209E-8,-3.7178E-6]
    p1VinBothSlotsY20 = [0.0074429,-1.7669E-8,8.8876E-5,-1.3903E-4,-5.8075E-6,2.5053E-6,3.2775E-6,1.8627E-8,-2.6264E-9,-6.3996E-6]
    p1VinBothSlotsY30 = [0.0084062,-1.4635E-7,9.7672E-5,-2.1254E-4,-7.3802E-6,-7.2331E-7,7.9946E-6,-5.0162E-8,2.5003E-7,-7.4818E-6]
    p1VinBothSlotsX10Y20 = [0.0071661,-5.3433E-5,8.1174E-5,-1.2512E-4,-4.4587E-6,2.4066E-6,2.5662E-6,-1.5139E-6,2.6577E-6,-5.9402E-6]
    purePerturbations = [lk for lk in locals().keys() if lk.startswith('p1V')]
    colformat = lambda x:np.ndarray.reshape(np.array(x),[tn,1])

    # Put them together into perturbing charge configurations that will be studied.
    #charge_2Von461and1033 = 2*colformat(p1Von1033) + 2*colformat(p1Von461)
    #charge_4Von461 = 4*colformat(p1Von461)
    #p2Von461Y20 = [0.066979,0.0018110,-7.2501E-4,-5.6035E-4,4.4774E-5,-2.2773E-5,-1.9803E-5,-3.1681E-5,-4.8742E-5,2.0014E-5]
    #charge_2Von674and687 = -2*colformat(p1Von687) - 2*colformat(p1Von674)
    charge_10VBothSlots = -10*colformat(p1VinBothSlots)
    charge_10VBothSlotsOffsetY10 = -10*colformat(p1VinBothSlotsY10)
    charge_10VBothSlotsOffsetY20 = -10*colformat(p1VinBothSlotsY20)
    charge_10VBothSlotsOffsetY30 = -10*colformat(p1VinBothSlotsY30)
    charge_10VBothSlotsOffsetX10Y20 = -10*colformat(p1VinBothSlotsX10Y20)
    chargeTypes = [v for (k,v) in locals().items() if k.startswith('charge_')]


    # Append them to the fullMatrix tables
    height = max(np.shape(mainSol))
    for chargeVal in chargeTypes:
        fullMatrix = np.hstack((fullMatrix,np.full([height,1],0)))
        fullTermMatrix = np.hstack((fullTermMatrix,chargeVal))
        fullTiltMatrix = np.hstack((fullTiltMatrix,vg.checkTilt(R=R,deriv2list=chargeVal[4:])))
        
    # Solve perturbations with simple shimming
    for chargeVal in chargeTypes:
        base = np.copy(mainSol)
        for xyz in ['x','y','z']:
            base -= globals()['shim_'+xyz]*chargeVal[printCons.index(xyz)]/1e-4
        terms = vg.checkTerm(R,base,printCons)
        
        fullMatrix = np.hstack((fullMatrix,base))
        fullTermMatrix = np.hstack((fullTermMatrix,terms+chargeVal))
        fullTiltMatrix = np.hstack((fullTiltMatrix,vg.checkTilt(R=R,deriv2list=terms[4:]+chargeVal[4:])))

    # Solve perturbations with curvature shimming
    for chargeVal in chargeTypes:
        base = np.copy(mainSol)
        for xyz in ['x','y','z']:
            base -= globals()['shim_'+xyz]*chargeVal[printCons.index(xyz)]/1e-4
        base -= curveShim*chargeVal[printCons.index('yy')]/1e-5
        terms = vg.checkTerm(R,base,printCons)
        
        fullMatrix = np.hstack((fullMatrix,base))
        fullTermMatrix = np.hstack((fullTermMatrix,terms+chargeVal))
        fullTiltMatrix = np.hstack((fullTiltMatrix,vg.checkTilt(R=R,deriv2list=terms[4:]+chargeVal[4:])))

    # Full knowledge shim using inverted perturbation
    for chargeVal in chargeTypes:
        invertCons = ['x','y','z','xx','xy','xz','yy','yz']
        cons = [[(cStr,-chargeVal[printCons.index(cStr)]) for cStr in invertCons]]
        Cmat = vg.generateCMatrix(R,cons)
        tcs, _ = vg.target_coeff_conversion(R,cons)
        invert = np.linalg.lstsq(Cmat, tcs)[0]
        terms = vg.checkTerm(R,invert,printCons)
        
        fullMatrix = np.hstack((fullMatrix,mainSol+invert))
        fullTermMatrix = np.hstack((fullTermMatrix,mainSolTerms+terms+chargeVal))
        fullTiltMatrix = np.hstack((fullTiltMatrix,vg.checkTilt(R=R,deriv2list=mainSolTerms[4:]+terms[4:]+chargeVal[4:])))

        
    # Invert perturbations with full knowledge
    # for chargeVal in chargeTypes:
    #     invertCons = ['x','y','z','xx','xy','xz','yy','yz']
    #     cons = [[(cStr,-chargeVal[printCons.index(cStr)]) for cStr in invertCons]]
    #     Cmat = vg.generateCMatrix(R,cons)
    #     tcs, _ = vg.target_coeff_conversion(R,cons)
    #     invert = np.linalg.lstsq(Cmat, tcs)[0]
    #     terms = vg.checkTerm(R,invert,printCons)
        
    #     fullMatrix = np.hstack((fullMatrix,invert))
    #     fullTermMatrix = np.hstack((fullTermMatrix,terms))


    # How wide is this thing?
    width = np.shape(fullMatrix)[1]

    # Convert length units to millimeters from microns:
    scales = np.array([1,1e3,1e3,1e3,1e6,1e6,1e6,1e6,1e6,1e6])
    scales = np.reshape(scales,(tn,1))
    scales = np.repeat(scales,width,axis=1)
    fullTermMatrix = fullTermMatrix*scales
    
    # Now export the fullMatrix and fullTermMatrix in a reasonable way.
    # for some reason I can't use pip on this machine.
    # that rules out any installable package, facepalm.
    out = ''
    both = np.vstack((fullTermMatrix,np.full([1,width],0),fullMatrix,np.full([1,width],0),fullTiltMatrix))
    for row in both:
        for el in row:
            if abs(el)<1e-12:
                el = 0
            out += (str(el)+' ')
        out += '\n'
    with open('output_' + str(outNum) + '.dat','w') as f:
        f.write(out)


for index,vObj in enumerate(voltageObjects):#range(len(voltageObjects)):
    studyPerturbationRecovery(vObj,studyNums[index])

