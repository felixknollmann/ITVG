# What should a client be able to do?
# 1. specify information about grid files to use, electrode groupings, ion mass, rf settings one time.
# 2. compute DC voltages with a variety of constraints.
# 3. compute coefficients associated with existing voltages.
# 4. compute DC voltages for multi-well traps.
# 5. determine radial frequencies including pseudopotential.
# 6. compute constraints or voltages corresponding to desired frequencies, tilts.

from  ElectricBoogaloo import VoltageCalculator
from VoltageGenerator import VoltageGenerator
import json

class PowerPlant():
    
    def __init__(self):
        self.generators = {}
        self.calculators = {}

        self.hasSession = False

    def define_session(self, alias = 'lincoln-standard', gridfilePath = '', scale=1e-6, order=2, fit_ranges=(5,10,5),
                       map='default'):
        if gridfilePath == '':
            myCompName = os.environ['COMPUTERNAME']
            if myCompName.endswith('MITLL'):
                if os.name == 'nt':
                    gridfilePath = 'N:\\Programs\\Ions Share\\TrapFiles\\LL Standard Traps\\GridFiles'
                elif os.name == 'posix':
                    gridfilePath = '/home/ions/Documents/quanta-ndsp/ITVG/gridfiles/AngleTrap'
            else:
                print('no default grid path specified for voltage NDSPs on this machine.')
                return

        if (gridfilePath,scale,order,fit_ranges) in self.generators.keys():
            thisGen = self.generators[(gridfilePath,scale,order,fit_ranges)]
        else:
            thisGen = VoltageGenerator(grid_path=gridfilePath, scale=scale, fit_ranges=fit_ranges, order=order)
            self.generators[(gridfilePath,scale,order,fit_ranges)] = thisGen

        if alias in self.calculators:
            if self.calculators[alias].generator != thisGen:
                print(f'The alias {alias} is already associated with a calculator whose settings may be different.'
                      ' Using the original calculator.')
        else:
            self.calculators[alias] = VoltageCalculator(thisGen,map)

        if not self.hasSession:
            for methodName in dir(self.calculators[alias]):
                setattr(self,methodName,lambda namestr,*args,**kw_args:self.calculators[namestr](*args,**kw_args))

    def _close(self):
        pass

    def start(self):
        pass





        
