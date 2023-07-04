import time
import numpy as np
import json
import os
import statistics
from pprint import pformat
import itertools

from math import tan as tan
import  VoltageGenerator as vg
from test_data import cases




ELEM_CHARGE = 1.602e-19  # in coulombs
amu = 1.66053904e-27  # in kg
EPSILON = 1e-15

# Generate a function map specifying the ordering of basis functions.
# These basis functions are used in the computation of directional
# derivatives from gridded scalar potential data.
w = ['w','x','y','z']
allcoeffs = ['1']+[(a+b+c+d).replace('w','') for a,b,c,d 
                in itertools.product(w,w,w,w) if a<=b<=c<=d][1:]
function_map = lambda c:allcoeffs.index(c)


class VoltageCalculator():
    """
    This class calculates voltages specific to a given electrode wiring configuration.
    It interfaces with a more general VoltageGenerator object which manages the relationship
    between electrode voltages and taylor coefficients.
    """

    def __init__(self,generator=None,map='default',):
        if generator==None:
            self.generator = vg.VoltageGenerator()
        else:
            self.generator = generator
        if map=='default':
            map = {i:[i] for i in self.generator.electrodes if i!=max(self.generator.electrodes)}
        self.specify_mapping(map)

    def get_standard_voltages(self, R=[(0,0,50)], trap_freq=1.3e6, shims=[(0,0,0)], angle=30, ion='sr88'):
        if type(R[0])==type(3):
            R = [R]
        if type(shims[0])==type(0):
            shims = [shims]
        while len(shims)<len(R):
            shims += [shims[-1]]
        match ion:
            case 'sr88':
                mass = 87.90561 * 1.660539e-27
            case 'ca40':
                mass = 39.96259 * 1.660539e-27
        yy = 0.5 * mass * (2 * np.pi * trap_freq)**2 * (1e-6)**2 / 1.602177e-19
        xx, zz = -4 * yy, 3 * yy
        xx, xz, zz = self.rotate_coeffs(angle,xx,0,zz)



        constraints = [[('x', s[0]), ('y', s[1]), ('z', s[2]), ('xx',xx), ('xy', 0), ('xz', xz), ('yy', yy), ('yz', 0)] for s in shims]
        constraints = self.sort_constraints(constraints)
            
        return self.get_voltages(R, constraints)

    def get_voltages(self, R=[(0,0,50)], constraints=[()]):
        if type(R[0])==type(3):
            R = (R,)
        if constraints==[()]:
            return self.get_standard_voltages(R=R)
        constraints = self.sort_constraints(constraints)

        C, conVec = self.ReducedMatrix(R,constraints)
        return np.linalg.lstsq(C, conVec)[0]
    
    def get_coefficients(self, voltages, cons=[], R=[0,0,50]):
        """
        Instead of Ion trap voltage generation, this method does the reverse, 
        looking at the taylor coefficients implied by an already generated voltage set.
        """
        if cons==[]:
            cons = [(x,0) for x in allcoeffs if len(x)<=2]
        C, conVec = self.ReducedMatrix(R, cons)
        coeffs = C.dot(voltages)
        return coeffs
        
    def specify_mapping(self, map):
        """
        Specify a mapping of control voltages to electrodes. 
        
        Making this specification properly requires knowledge of
        the labeling of the grid files.

        The map should be a list of tuples of electrodes:
        map = [(elA1, elB1, ...),(elA2, elB2, ...), ...]

        When a user requests voltages, they will be specified assuming that
        the electrodes in each tuple in map are tied together, and in the
        same order as the map.

        When a user requests coefficients corresponding to some voltages,
        the voltages will also be interpreted according to this map.
        """
        self.voltageNum = len(self.map.keys())
        self.mapMatrix = np.zeros((self.generator.elNum,self.voltageNum))
        for i,tied in enumerate(self.map):
            for t in tied:
                self.mapMatrix[t,i] = 1

    def sort_constraints(cons):
        if isinstance(cons[0][0],type('')):
            cons = [cons]
        newcons = []
        for c in cons:
            newcons.append([sorted(c,key=lambda x:str(len(x[0]))+x[0])])
        return newcons

    def rotate_coeffs(self, theta, aa, ab, bb):
        """
        Given potential with coefficients aa, ab, bb, return the coefficients
        (aanew, abnew, bbnew) that produce the same potential, but tilted by
        theta (radians) CLOCKWISE in the ab-plane. That is, the original b-axis
        is now tilted theta toward the a-axis.
        """
        s = np.sin
        c = np.cos
        t = theta

        aanew = aa*c(t)**2 + bb*s(t)**2 + 0.5*ab*s(2*t)
        abnew = ab*c(2*t)  + (bb-aa)*s(2*t)
        bbnew = bb*c(t)**2 + aa*s(t)**2 - 0.5*ab*s(2*t)

        return [aanew, abnew, bbnew]

    def ReducedMatrix(self, R, cons):
        """
        Given a vector of points R, and constraints at those points, returns a matrix
        C which maps voltages to observed coefficients at those points.
        If n_pts > 1, cons is an array of arrays of tuples, each tuple is one constraint
        Returned matrix has dimensions of N_constraints x N_electrodes
        """

        C = np.zeros(len(self.generator.electrodes))
        for r in R:
            thisC = self.generator.generateCMatrixPoint(r)
            C = np.vstack((C, thisC))
        reduceColumns = np.matmul(C[1::],self.mapMatrix)
        numCperPoint = len(reduceColumns)/len(R)

        converted = []
        for i,clist in enumerate(constraints):
            for constraint in clist:
                iC = function_map[constraint[0]]
                converted += [iC+i*numCperPoint]
        
        return C[converted], converted
    

    # Used as a default value for default constraints when generating fits
    #   so that not all low-order coefficients must be specified every time
    default_constraints = [(a,0) for a in allcoeffs[1:9]]

    def define_grid_files(self, name, path):
        """
        Specify a new alias for a new set of grid files indicated by their path on the system running this module.
        """
        self.grids[name] = VoltageLoader(path)
        
    def loaded_grid_files(self):
        """
        See a list of the grid files that have been loaded.
        They are organized in a dictionary format showing both their string alias and the path to the folder.
        """
        return pformat({k:v.grid_path for k,v in self.grids.items()})


    def read_out(self, voltages, constraints, ls_coeffs, mass):
        um2, diff_dict = (1e-6)**2, {}
        i = 0
        print(f'\nParsed constraints:\n {constraints}\n')
        print("Target v Realized Coefficients:")
        for zone in constraints:
            for direc, coeff in zone:
                diff = coeff - ls_coeffs[i]
                
                diff_dict[direc] = diff
                
                
                print(f'{direc}: {coeff} vs. {ls_coeffs[i]}; Diff = {diff}')
                if direc in ['xx', 'yy', 'zz']:
                    actl_freq = 1/(2*np.pi)*np.sqrt((2*abs(coeff))/(mass*(um2/ELEM_CHARGE)))            
                    realized_freq =  1/(2*np.pi)*np.sqrt((2*abs(ls_coeffs)[i])/(mass*(um2/ELEM_CHARGE)))
                    print(f'    Abs Freq Diff: {int(abs(actl_freq - realized_freq))} Hz')
                
                if direc in ['x', 'y', 'z']:
                    print(f'    Abs Diff: {(coeff - ls_coeffs[i])*1e6} V/m')
                
                i +=1
        
    def validate(self, print_params = False):

        if print_params:
            print(f'Tests run with the following paramters:\n{json.load(open(args_path))}')

        passed = 0
        for case in cases:

            t = time.time()
            out = self.getVoltages(case['R'], 2e6, (0,0,0), 15, readout = False)
            t = time.time() - t
            if out == case['result'][0]:
                passed +=1
                print(f"Case at R = {case['R']} passed in {round(t,2)}s.", end = " ")
            else:
                print(f"Case at R = {case['R']} failed.\nProduced {out}, not {case['result']}")
            print(f'{passed}/{len(cases)}')
            
#E = ElectricBoogaloo()
#E.get_voltages()
#a = E.get_voltages(R=((0,-300,50),(0,300,50)),constraints=((('x',0),('y',0),('z',0),('yy',3e-5),('xx',4e-5),('xy',0),('yz',0),('xz',0)),(('x',0),('y',0),('z',0),('yy',3e-5),('xy',0),('xz',0),('yz',0))))
#E.get_coefficients(a,R=((0,-300,50),(0,300,50)))


