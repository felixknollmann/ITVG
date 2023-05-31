import time
import numpy as np
from math import tan as tan
from VoltageGeneration import import_unit_potentials, findControlVoltages, parse_out, sort_constraints

ELEM_CHARGE = 1.602e-19  # in coulombs
amu = 1.66053904e-27  # in kg
EPSILON = 1e-15

class electric_boogaloo():
    def __init__(self, path, name, electrode_ordering,
                 rf_electrodes, m, v_rf, scale, rf_axis, rf_omega):
        self.grid_path = path
        self.grid_name = name

        self.electrode_grouping = tuple([(x,) for x in range(1, 21)])
        self.electrode_ordering = electrode_ordering
        self.rf_electrodes = tuple(rf_electrodes)
        self.m = m *amu
        self.v_rf = v_rf
        self.scale = scale
        self.rf_axis, self.rf_omega = rf_axis, rf_omega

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

        self.latest_voltages, self.latest_ls_coeffs = [], {}
        self.constraints = None

        print("Imported grid files in {:.2f} s".format(time.time() - import_start_time))


    def getVoltages(self, R, trap_freq, shims, T):

        yycons = 0.5 * self.m * (2 * np.pi * trap_freq)**2 * (1e-6)**2 / 1.602e-19
        xxcons, zzcons = -4 * yycons, 3 * yycons

        xzcons = tan(2*np.radians(T))*(xxcons + zzcons)/2 


        #Need faster way to sort
        constraints = tuple([('x', shims[0]), ('y', shims[1]), ('z', shims[2]), ('xy', 0), ('xz', xzcons), ('yy', yycons), ('yz', 0)])
        self.constraints = tuple(sort_constraints(constraints, max([len(tups[0]) for tups in constraints])))


        self.latest_voltages, self.latest_ls_coeffs = findControlVoltages((R,), self.electrode_grouping, self.spaces, self.fit_ranges, self.unit_potentials, cons=tuple([constraints]))

        return self.latest_voltages


    def readOut(self):
        um2, diff_dict = (1e-6)**2, {}
        def get_stats(r_coeffs):
            i = 0
            print(self.constraints)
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
        
        get_stats(self.latest_ls_coeffs)

        print(parse_out(self.latest_voltages, self.electrode_ordering))




#Manual test, next need to extract from yml/json file
VGen = electric_boogaloo(
    r'C:\Users\Agustin Valdes\Desktop\UROP\Quanta\Shuttling\ITVG\AngleTrap',
    "AngleTrap_Skinny_Subsample_Full_Potential",
    [
        "S6", "S7", "S8", "S9", "S10", "S11", "S12", "S13", "S14",
        "S24", "S25",
        "N6", "N7", "N8", "N9", "N10", "N11", "N12", "N13", "N14",
    ],
    (21,),
    40,
    0,
    1e-6,
    'y',
    2*np.pi*46e6
    )

voltages = VGen.getVoltages((0,0,50), 2e6, (0,0,0), 15)
VGen.readOut()


