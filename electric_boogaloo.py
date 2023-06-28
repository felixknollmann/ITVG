# What should a client be able to do?
# 1. specify information about grid files to use, electrode groupings, ion mass, rf settings one time.
# 2. compute DC voltages with a variety of constraints.
# 3. compute coefficients associated with existing voltages.
# 4. compute DC voltages for multi-well traps.
# 5. determine radial frequencies including pseudopotential.
# 6. compute constraints or voltages corresponding to desired frequencies, tilts.

import time
import numpy as np
import json
import os
import statistics
from pprint import pformat

from math import tan as tan
from VoltageGeneration import VoltageLoader, findControlVoltages, sort_constraints, findControlCoefficients
from test_data import cases




ELEM_CHARGE = 1.602e-19  # in coulombs
amu = 1.66053904e-27  # in kg
EPSILON = 1e-15

class ElectricBoogaloo():
    """
    This class is the driver of the ITVG NDSP.
    An acquisition controller makes it's methods accessible to clients.
    """

    def __init__(self):
        self.fit_ranges = (5,10,5)
        self.grids = {'default':VoltageLoader()}
        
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
        

    def get_voltages(self, R=((0,0,50),), trap_freq=1.3e6, shims=(0,0,0), angle=30, readout = True, constraints=((),), grouping=(), grid='default', mass=1.67*88e-27):
        if type(R[0])==type(3):
            R = (R,)
        if constraints==((),):
            yycons = 0.5 * mass * (2 * 3.14159265358979 * trap_freq)**2 * (1e-6)**2 / 1.602e-19
            xxcons, zzcons = -4 * yycons, 3 * yycons

            xzcons = tan(2*np.radians(angle))*(xxcons + zzcons)/2 

            constraints = tuple([(('x', shims[0]), ('y', shims[1]), ('z', shims[2]), ('xy', 0), ('xz', xzcons), ('yy', yycons), ('yz', 0))]*len(R))
        if not grid in self.grids:
            raise ValueError(f'Grid named "{grid}" not yet defined.')
        
        if grouping==():
            grouping = self.grids[grid].defaultGrouping
        

        constraints = sort_constraints(constraints)
        voltages, ls_coeffs = findControlVoltages(R, grouping, self.grids[grid].spaces, self.fit_ranges, self.grids[grid].unit_potentials, cons=constraints)
        if readout:
            self.read_out(voltages, constraints, ls_coeffs, mass)
            
        return voltages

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
            
E = ElectricBoogaloo()
E.get_voltages()
a = E.get_voltages(R=((0,-300,50),(0,300,50)),constraints=((('x',0),('y',0),('z',0),('yy',3e-5),('xx',4e-5),('xy',0),('yz',0),('xz',0)),(('x',0),('y',0),('z',0),('yy',3e-5),('xy',0),('xz',0),('yz',0))))
E.get_coefficients(a,R=((0,-300,50),(0,300,50)))