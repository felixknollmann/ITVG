import time
import numpy as np
import json
import os
import statistics
from pprint import pformat

from math import tan as tan
import  VoltageGenerator as vg
from test_data import cases




ELEM_CHARGE = 1.602e-19  # in coulombs
amu = 1.66053904e-27  # in kg
EPSILON = 1e-15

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
            map = {i:[i] for i in self.generator.electrodes}
        self.voltageNum = len(self.map.keys())
        self.mapMatrix = np.zeros((self.generator.elNum,self.voltageNum))
        for i,tied in enumerate(self.map):
            for t in tied:
                self.mapMatrix[t,i] = 1

        
    def get_standard_voltages(self, R=[(0,0,50)], trap_freq=1.3e6, shims=(0,0,0), angle=30, ion='sr88'):
        if type(R[0])==type(3):
            R = (R,)
        match ion:
            case 'sr88':
                mass = 87.90561 * 1.660539e-27
            case 'ca40':
                mass = 39.96259 * 1.660539e-27
        yy = 0.5 * mass * (2 * np.pi * trap_freq)**2 * (1e-6)**2 / 1.602177e-19
        xx, zz = -4 * yy, 3 * yy
        xx, xz, zz = self.rotate_coeffs(angle,xx,0,zz)

        constraints = tuple([(('x', shims[0]), ('y', shims[1]), ('z', shims[2]), ('xx',xx) ('xy', 0), ('xz', xz), ('yy', yy), ('yz', 0))]*len(R))
        #if not grid in self.grids:
        #    raise ValueError(f'Grid named "{grid}" not yet defined.')
        constraints = sort_constraints(constraints)
            
        return self.get_voltages(R, constraints)

    def get_voltages(self, R=[(0,0,50)], constraints=[()]):
        if type(R[0])==type(3):
            R = (R,)
        if constraints==[()]:
            return self.get_standard_voltages(R=R)
        constraints = sort_constraints(constraints)

        C = self.FullMatrix(R)
        


        voltages, ls_coeffs = findControlVoltages(R, grouping, self.grids[grid].spaces, self.fit_ranges, self.grids[grid].unit_potentials, cons=constraints)
        if readout:
            self.read_out(voltages, constraints, ls_coeffs, mass)
            
        return voltages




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
    
    
    def get_coefficients(self, voltages, cons=((('xy',0),('xz',0),('yz',0),('xx',0),('yy',0),('zz',0)),), R=((0,0,50),), grouping= (), grid='default'):
        """
        Instead of Ion trap voltage generation, this method does the reverse, 
        looking at the taylor coefficients implied by an already generated voltage set.
        """
        if grouping==():
            group = self.grids[grid].defaultGrouping

        return findControlCoefficients(R, voltages, cons, group, self.grids[grid].spaces, self.fit_ranges, self.grids[grid].unit_potentials)
        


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
        self.electrode_grouping = map

    def sort_constraints(cons):
        if isinstance(cons[0][0],type('')):
            cons = (cons,)
        newcons = []
        for c in cons:
            newcons.append(tuple(sorted(c,key=lambda x:str(len(x[0]))+x[0])))
        return tuple(newcons)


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


    def FullMatrix(self, R):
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
        return np.matmul(C[1::],self.mapMatrix)



    def findControlCoefficients(self, R, voltages, cons):
        """
        Find coefficients from voltages, instead of the other way around
        """
        # Sort constraints
        C = self.generateCMatrix(R, cons)
        return np.array(C.dot(voltages))

    def findControlVoltages(self, R, cons=default_constraints):
        """
        Given expansion points and a set of target coefficients, solves the least-
            squares problem for Cv=y for v. R is a list of points.
        """
        # Prepare the specified fixed voltaes for insertion into the voltage array
        #  during optimization
        # Sort constraints
        C = self.generateCMatrix(self, R, cons)

        # Converts the target coefficient constraints in cons, which can include
        #   multiple points, into the vector y
        target_coeffs = np.zeros(1)
        order_coeffs = np.zeros(1)

        for i in range(np.shape(R)[0]):
            target_cons = {}
            # Populate the vector with the constraints
            for (k, v) in cons[i]:
                target_cons[k] = v

            # Masks the constraint vector to only hold the desired coefficients,
            #   instead of all of the coefficients
            mask_vec = np.zeros((35, 1), dtype=bool)
            target_vec = np.zeros((35, 1))
            order_vec = np.zeros((35, 1), dtype=int)

            for k in target_cons.keys():
                # canonical integer associated with the constraint
                # (e.g. 'xx' might be the 4th constraint)
                constraint_index = function_map(k)
                target_vec[constraint_index] = target_cons[k]
                mask_vec[constraint_index] = True
                order_vec[constraint_index] = 0 if k == 'const' else len(k)

            target_vec = np.reshape(target_vec[mask_vec], (-1, 1))
            order_vec = np.reshape(order_vec[mask_vec], (-1, 1))
            target_coeffs = np.vstack((target_coeffs, target_vec))
            order_coeffs = np.vstack((order_coeffs, order_vec))

        target_coeffs = target_coeffs[1::]
        ls_voltages = np.linalg.lstsq(C, target_coeffs, rcond = None)[0]
        ls_coeffs = np.array([i[0] for i in C.dot(ls_voltages)])

        return ([i[0] for i in ls_voltages], ls_coeffs)
    

    # Used as a default value for default constraints when generating fits
    #   so that not all low-order coefficients must be specified every time
    default_constraints = [(a,0) for a in allcoeffs[1:9]]

