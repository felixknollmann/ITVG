import time
import numpy as np
import json

from math import tan as tan
from VoltageGeneration import import_unit_potentials, findControlVoltages, parse_out, sort_constraints
from test_data import cases

args_path = "C:\\Users\\Agustin Valdes\\Desktop\\UROP\\Quanta\\Shuttling\\ITVG\\args.json"

ELEM_CHARGE = 1.602e-19  # in coulombs
amu = 1.66053904e-27  # in kg
EPSILON = 1e-15

class ElectricBoogaloo():

    def __init__(self):

        #Parse arguments from the json file
        args = json.load(open(args_path))

        self.grid_path, self.grid_name = args['path'], args['name']

        self.electrode_grouping = tuple([(x,) for x in range(1, 21)])
        self.electrode_ordering = args['electrode_ordering']
        self.rf_electrodes = eval(args['rf_electrodes'])
        self.m = args['m'] *amu
        self.v_rf = args['v_rf']
        self.scale = args['scale']

        self.rf_axis, self.rf_omega = args['rf_axis'], eval(args['rf_omega'])

        self.fit_ranges = tuple(x/self.scale for x in [5e-6, 10e-6, 5e-6])
        self.trap_length_scale = 5e-6 / self.scale

        import_start_time = time.time()

        unit_potentials, spaces = import_unit_potentials(
            self.grid_path, self.grid_name, self.rf_electrodes, self.v_rf, self.m,
            self.rf_omega, self.scale, verbose=True)
        

        upots = [x for x in range(len(unit_potentials)+1)]
        for k in unit_potentials.keys():
            upots[k] = unit_potentials[k]

        self.unit_potentials = tuple(upots)


        self.spaces = tuple([tuple(array) for array in spaces])

        self.constraints = None

        print("Done in {:.2f} s".format(time.time() - import_start_time))


    def get_voltages(self, R, trap_freq, shims, T, readout = True):

        yycons = 0.5 * self.m * (2 * np.pi * trap_freq)**2 * (1e-6)**2 / 1.602e-19
        xxcons, zzcons = -4 * yycons, 3 * yycons

        xzcons = tan(2*np.radians(T))*(xxcons + zzcons)/2 


        #Need faster way to sort constraints - actually that isn't the issue
        constraints = [('x', shims[0]), ('y', shims[1]), ('z', shims[2]), ('xy', 0), ('xz', xzcons), ('yy', yycons), ('yz', 0)]
        

        self.constraints = tuple(sort_constraints(constraints, max([len(tups[0]) for tups in constraints])))
        voltages, ls_coeffs = findControlVoltages((R,), self.electrode_grouping, self.spaces, self.fit_ranges, self.unit_potentials, cons=(self.constraints,))
        if readout:
            self.read_out(voltages, ls_coeffs)
            
        return voltages

    def read_out(self, voltages, ls_coeffs):
        um2, diff_dict = (1e-6)**2, {}
        def get_stats(r_coeffs):
            i = 0
            print(f'\nParsed constraints:\n {self.constraints}\n')
            print("Target v Realized Coefficients:")
            for direc, coeff in self.constraints:
                diff = coeff - r_coeffs[i]

                diff_dict[direc] = diff


                print(f'{direc}: {coeff} vs. {r_coeffs[i]}; Diff = {diff}')
                if direc in ['xx', 'yy', 'zz']:
                    actl_freq = 1/(2*np.pi)*np.sqrt((2*abs(coeff))/(self.m*(um2/ELEM_CHARGE)))            
                    realized_freq =  1/(2*np.pi)*np.sqrt((2*abs(r_coeffs)[i])/(self.m*(um2/ELEM_CHARGE)))
                    print(f'    Abs Freq Diff: {int(abs(actl_freq - realized_freq))} Hz')
                    
                if direc in ['x', 'y', 'z']:
                    print(f'    Abs Diff: {(coeff - r_coeffs[i])*1e6} V/m')
                i +=1
        
        get_stats(ls_coeffs)

        print("\nElectrode Voltages:\n", parse_out(voltages, self.electrode_ordering))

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
    



