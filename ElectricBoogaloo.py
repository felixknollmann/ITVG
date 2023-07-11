import time
import numpy as np
import json
import os
import statistics
from pprint import pformat
import itertools
import logging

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
allcoeffs = [(a+b+c+d).replace('w','') for a,b,c,d 
                in itertools.product(w,w,w,w) if a<=b<=c<=d]
function_map = lambda c:allcoeffs.index(c)

def sort_constraints(cons):
    if isinstance(cons[0][0],type('')):
        cons = [cons]
    newcons = []
    for c in cons:
        newcons.append(sorted(c,key=lambda x:str(len(x[0]))+x[0]))
    return newcons


class VoltageCalculator():
    """
    This class calculates voltages specific to a given electrode wiring configuration.
    It interfaces with a more general VoltageGenerator object which manages the relationship
    between electrode voltages and taylor coefficients.
    """

    def __init__(self,generator=None,map='default', rf_electrodes=[], rf_voltage=0, rf_frequency=0, ion=''):
        if generator==None:
            self.generator = vg.VoltageGenerator('N:\\Programs\\Ions Share\\TrapFiles\\LL Standard Traps\\GridFiles')
        else:
            self.generator = generator
        if map=='default':
            map = {i:[i] for i in self.generator.electrodes 
                   if i!=max(self.generator.electrodes)}
        self.specify_mapping(map)
        self.fixed = {}
        self.rf_electrodes = rf_electrodes
        self.rf_voltage = rf_voltage
        self.rf_frequency = rf_frequency
        self.ion = ion
        if ion!='':
            self.mass = self.massFromIon(ion)
        else:
            self.mass = 0

    def get_standard_voltages(self, R=[(0,0,50)], trap_freq=1.3e6, shims=[(0,0,0)], angle=30, ion=''):
        """
        Returns voltages under standard preferences regarding the taylor expansion 
        of the potential in the vicinity of the ion. These include: 
          *  alignment with the pseudopoential y-axis (xy=xz=0), 
          *  degeneracy breaking in the radial directions (xx=-4yy, zz=3yy), 
          *  same settings at all points for multiple wells.
        
        Can request by trap frequency in Hz, set angle in degrees, ion by string 
        such as 'Sr88' or 'Ca40'. Ion can also be prespecified at initialization.
        """
        if ion=='':
            if self.mass!=0:
                mass = self.mass
            else:
                mass = self.massFromIon('sr88')
                logging.warning('No Ion specified, assuming mass of Sr88.')
        else:
            mass = self.massFromIon(ion)
        
        if type(R[0])==type(3):
            R = [R]
        if type(shims[0])==type(0):
            shims = [shims]
        while len(shims)<len(R):
            shims += [shims[-1]]
        yy = 0.5 * mass * (2 * np.pi * trap_freq)**2 * (1e-6)**2 / 1.602177e-19
        xx, zz = -4 * yy, 3 * yy
        xx, xz, zz = self.rotate_coeffs(angle*np.pi/180,xx,0,zz)

        constraints = [[('x', s[0]), ('y', s[1]), ('z', s[2]), ('xx',xx), ('xy', 0), ('xz', xz), ('yy', yy), ('yz', 0)] for s in shims]
        constraints = sort_constraints(constraints)
            
        return self.get_voltages(R, constraints)

    def get_voltages(self, R=[(0,0,50)], constraints=None, returnList = False):
        """
        Returns electrode voltages subject to various constraints on 
        the best fitting taylor polynomials in the vicinity of one or
        more expansion points contained in R.
        
        In the event of underconstraint, returns the voltages that meet 
        constraints with minimum norm. In the event of overconstraint, 
        returns the voltages which minimize the norm deviation from 
        target constraints. This is accomplished by the usual linear
        algebra of singular value decompositions, and is nothing special.
        I found this discussion helpful: https://stats.stackexchange.com/
        questions/240573/how-does-numpy-solve-least-squares-for-
        underdetermined-systems
        
        Be aware that for some electrode configurations, near-symmetries
        can result in a near-singular value situation where the constraints
        are technically solvable but only with exorbitantly large voltages.
        
        In this situation it may be necessary to relax some constraints.
        One example is that xx, yy, and zz need not all be constrained,
        since the loaded potential obeys Laplace's equation already.
        
        Another example is that yz might need to be relaxed.
        Even if we prefer yz to be zero for alignment of DC potential and
        pseudopotential, removing the constraint might avoid the near
        singular value and enable generation of an in-range voltage set
        without significantly nonzero yz.
        
        The coefficients of a particular solve may be subsequently
        investigated with get_coefficients.
        """
        if type(R[0])==type(3):
            R = (R,)
        if constraints==None:
            return self.get_standard_voltages(R=R)
        constraints = sort_constraints(constraints)

        C, conVec = self.get_matrix(R,constraints)
        for fkey,voltage in self.fixed.items():
            columnNum = list(self.map.keys()).index(fkey)
            conVec -= C[:,columnNum]*voltage
            C[:,columnNum] = 0
        voltages = np.linalg.lstsq(C, conVec,rcond=None)[0]
        for fkey,voltage in self.fixed.items():
            columnNum = list(self.map.keys()).index(fkey)
            voltages[columnNum] = voltage

        if returnList:
            return voltages
        vMap = {}
        for k,v in zip(self.map.keys(),voltages):
            if type(k)==type((0,0)):
                for kk in k:
                    vMap[kk] = v
            else:
                vMap[k] = v
        return vMap
    
    def get_coefficients(self, voltages, coeffs=None, R=(0,0,50), order=2):
        """
        Instead of Ion trap voltage generation, this method does the reverse, 
        looking at the taylor coefficients implied by an already generated voltage set.
        
        This is done at only one point at a time; for multiwell voltages several calls
        can be made to this function.
        
        voltages should be either a list with the same ordering as the electrode mapping,
        or a dictionary mapping the same keys in the mapping to the voltage values.
        
        Here coeffs is a list of strings indicating which taylor monomial coefficient
        is requested, such as ['x','y','z','yy']. These can also be specified with
        the order parameter if coeffs is unspecified. In this case all coeffs up to the
        specified order are included.
        
        A dict is returned with coeff strings as keys and taylor coeffs as values.
        """
        if hasattr(R[0],'__iter__'):
            if len(R)>1:
                logging.warning('get_coefficients in VoltageCalculator takes only one point, ignoring others.')
            R = [R[0]]
        else:
            R = [R]
        if len(voltages)<len(self.map.keys()):
            logging.warning('Not all electrode voltages specified. Grounding others.')
        if type(voltages)==type({}):
            vdict = voltages.copy()
            voltages = [0]*self.voltageNum
            for i,k in enumerate(self.map.keys()):
                if k in vdict:
                    voltages[i] = vdict[k]
                elif hasattr(k,'__iter__'):
                    vals = [vdict[kk] for kk in k if kk in vdict]
                    if len(set(vals))>1:
                        logging.warning(f'Keys {k} tied together internally but not all specified at same voltage.')
                    voltages[i] = vals[0]
        else:
            voltages += [0]*(len(self.map.keys())-len(voltages))
            logging.info('Assigning voltages passed to get_coefficients in the following way:')
            logging.info('Map Key\t:\tVoltage\n')
            for k,v in zip(self.map.keys(),voltages):
                logging.info(f'{k}\t:\t{v}')
                    
        if coeffs==None:
            coeffs = [x for x in allcoeffs if len(x)<=order]
        cons = [[(x,0) for x in coeffs]]
        cons = sort_constraints(cons)
        C, _ = self.get_matrix(R, cons)
        coeffVals = C.dot(voltages)
        return {k:v for k,v in zip(coeffs,coeffVals)}
    
    def get_trap_frequency(self, R, voltages, rf_electrodes=[], rf_voltage=0, rf_frequency=0, ion=''):
        """
        This function takes the pseudopotential into account and uses it to compute the
        expected trapping frequencies. I'm modeling off of previous functions in ITVG,
        but introducing the use of the taylor expansion for the RF for the first time.
        
        def compute_pseudopot(e_field_arr, v_rf, mass, rf_omega, scale):
        """"""
        Compute the pseudopotential at N points given the electric field
        produced by 1 Vdc on the electrode at those same points.
        Parameters
        ----------
        e_field_arr : array_like, shape (N, 3)
            electric field per unit voltage on rf electrode, at N points.
            In units of ( V / (scale * m) ) / V = 1/(scale * m).
            (e.g. for scale = 1e-6, this is 1/um.)
        v_rf : number
            rf amplitude, in volts
        mass : number
            ion mass, in kg
        rf_omega : number
            rf angular frequency
        scale : number
            length unit used for e_field_arr, in meters
        Returns
        -------
        pseudopot_arr : ndarray, shape (N,)
            pseudopotential in volts at those N points.
        """"""
        e_field_ndarr = np.array(e_field_arr)
        e_field_squared_arr = np.sum(e_field_ndarr**2, axis=1)

        # phi_pseudo = q E^2 / (4 m omega_rf^2)
        return ELEM_CHARGE * (e_field_squared_arr * v_rf**2) \
            / (4 * mass * rf_omega**2) \
            * 1/scale**2
        """
        # Get variables from args or else from class or else error
        defaults = [[],0,0,'']
        args = ['rf_electrodes','rf_voltage','rf_frequency','ion']
        for arg,dft in zip(args,defaults):
            if locals()[arg]!=dft:
                setattr(self,arg,locals()[arg])
            elif getattr(self,arg)==dft:
                raise ValueError(f'Parameter {arg} not specified on initialization or on call to get_trap_frequency.')
                
        # Assign mass if not already
        mass = self.massFromIon(self.ion)
        
        # We need the taylor coefficients of the RF electrode near R.
        matrixCols = [self.generator.electrodes.index(rf) for rf in self.rf_electrodes]
        coeffs = np.sum(self.generator.generateCMatrixPoint(R)[:,matrixCols],1)
        
        # Now we want the curvature of the pseudopotential.
        # I have V= f(x,y,z) about R via the coeffs, taylor expansion.
        # To get the pseudopot expanded in taylor monomials, we have to
        # contract a few tensors. I couldn't figure out how to do this
        # in some pretty way, so I did it by hand and then coded it up
        # as concisely as I could.
        vxx,vxy,vxz,vyy,vyz,vzz = tuple(coeffs[4:10])
        dotsum = lambda x:sum(i*i for i in x)
        xx = dotsum([vxx,vxy,vxz])
        yy = dotsum([vxy,vyy,vyz])
        zz = dotsum([vxz,vyz,vzz])
        prodsum = lambda y,z:sum(2*a*b for a,b in zip(y,z))
        xy = prodsum([vxx,vxy,vxz],[vxy,vyy,vyz])
        xz = prodsum([vxx,vxy,vxz],[vxz,vyz,vzz])
        yz = prodsum([vxy,vyy,vyz],[vxz,vyz,vzz])
        pseudoCoeffs = np.array([xx,xy,xz,yy,yz,zz])
        pseudoCoeffs *= self.rf_voltage**2 * 1.602e-19 / (8 * mass * (self.rf_frequency)**2 * self.generator.scale**2)
        
        # Next we want to add this to the DC potential, solve the Hessian,
        # and grab the eigenvectors.
        coeffStrs = ['xx','xy','xz','yy','yz','zz']
        dcCoeffs = self.get_coefficients(voltages,coeffStrs)
        combined = pseudoCoeffs + np.array([dcCoeffs[c] for c in coeffStrs])
        hesh = combined[[[0,1,2],[1,3,4],[2,4,5]]]
        eigVals = np.linalg.eig(hesh)[0]
        
        # These are in joules or something, get to frequency.
        freqs = np.sqrt(eigVals * 1.602177e-19 / (0.5*mass)) / (2*np.pi) / self.generator.scale
        return freqs        
        
    def specify_mapping(self, map):
        """
        Specify a mapping of control voltage labels to ITVG electrodes.
        
        Here control voltages are understood to be the voltages that
        one generates using ADCs and applies to an Ion Trap. They may
        be labeled by strings, integers, cardinal directions, or any 
        other convenient choice.
        
        The ITVG electrodes are the numbers assigned to each electrode
        in COMSOL or whatever else is used to generate numbered grid
        files associated to each independent trap electrode.
        
        The map should be a dictionary whose keys are the control voltage
        labels and whose values are lists of ITVG electrodes, so that one
        voltage can be tied to several ITVG electrodes. The keys may also 
        be tuples of control voltage labels in the case where several
        control voltages are sent to the same electrode group, as happens
        in some cases for wirebonding redundancy.
        
        Each ITVG electrode may appear only once in the mapping dictionary.
        If this condition is violated, an exception is raised. The need for
        this can be avoided by using tuples of control voltage labels as
        keys.
        
        When a user requests voltages, by default they will be returned as
        a dictionary mapping control voltage labels to voltages. Any tuple
        keys will be unpacked in the returned dictionary.
        
        It is also possible to specify that a  list with the same ordering 
        used to define keys in the mapping be returned, see get_voltages.

        When a user requests coefficients corresponding to some voltages,
        the voltages will also be interpreted according to this map.
        """
        self.map = map.copy()
        self.voltageNum = len(self.map.keys())
        self.mapMatrix = np.zeros((self.generator.elNum,self.voltageNum))
        for i,tied in enumerate(self.map):
            for t in self.map[tied]:
                self.mapMatrix[t,i] = 1
        if any(np.sum(self.mapMatrix,1))>1:
            raise ValueError('Electrode mapped to multiple Voltages')

    def specify_mapping_aslist(self,maplist):
        """
        like specify_mapping, but the map can be specified as a list of tied
        electrodes like so:
        
        [[1,2,3,4],[5],[6,7,8,9],[10],[11],[12,13,14,15],[16],[17,18,19,20]]
        
        In this case there are understood to be as many control voltages as their are
        elements in the outer list.
        """
        self.specify_mapping({i:m for i,m in enumerate(maplist)})
        
    def specify_fixed_voltages(self, fixed):
        """
        Supports the situation where some electrodes must be held fixed at
        nonzero voltages and cannot be varied to solve for constraints. This
        can be useful when some electrodes on a chip are actually inter-
        connects for APD or on-chip DAC biases. 
        
        Another use case could be if a solve is out of range of DACs. 
        In this case the out-of-range electrode could be held fixed at bound.
                
        If electrodes must be fixed at zero voltage, this is equivalent to 
        leaving them absent from the electrode mapping (see specify_mapping).
        
        "Fixed" should be a dictionary of control voltage labels to the fixed
        voltage values. The keys of this dictionary should also be present 
        in the mapping dictionary (see specify_mapping) or they are ignored 
        and a warning is issued.
        """
        self.fixed = {}
        for k,v in fixed.items():
            if k not in self.map:
                logging.warning(f"Key '{k}' fixed to {fixed[k]} not found, ignoring.")
            else:
                self.fixed[k] = v

    def rotate_coeffs(self, theta, aa, ab, bb):
        """
        Given potential with coefficients aa, ab, bb, return the coefficients
        (aanew, abnew, bbnew) that produce the same potential, but tilted by
        theta (radians) CLOCKWISE in the ab-plane. That is, the original b-axis
        is now tilted theta toward the a-axis.
        
        Note that this method is preferable to solving for ab in terms of aa, bb
        and a target angle. This latter solve is simply done, but results in an
        effective change to the radial confinements in the new basis.
        """
        s = np.sin
        c = np.cos
        t = theta

        aanew = aa*c(t)**2 + bb*s(t)**2 + 0.5*ab*s(2*t)
        abnew = ab*c(2*t)  + (bb-aa)*s(2*t)
        bbnew = bb*c(t)**2 + aa*s(t)**2 - 0.5*ab*s(2*t)

        return [aanew, abnew, bbnew]

    def get_matrix(self, R, cons):
        """
        Given a vector of points R, and constraints at those points, returns a matrix
        C which maps voltages to observed coefficients at those points.
        
        Also returns a vector of constraints ordered in the same way as are the columns
        of the matrix, for subsequent use in matrix inversion.
        
        If n_pts > 1, cons is an array of arrays of tuples, each tuple is one constraint.
        Returned matrix has dimensions of N_constraints x N_electrodes.
        """
        cons = sort_constraints(cons)

        # Start it with a row of zeros to prepare for vstacking.
        C = np.zeros(len(self.generator.electrodes))
        
        # Stack matrices for each point of interest.
        for r in R:
            thisC = self.generator.generateCMatrixPoint(r)
            C = np.vstack((C, thisC))
            
        # Leave off the zero row
        C = C[1::]
        
        # Use the map to rearrange the matrix columns so they represent
        # control voltages rather than ITVG electrodes
        reduceColumns = np.matmul(C,self.mapMatrix)
        
        # Constraints per point. Related to order of VoltageGenerator.
        numCperPoint = int(len(reduceColumns)/len(R))
        
        # Go through and load the constraints in their vector, also
        # store the location of each constraint in the full matrix
        # so it can be shrunk appropriately.
        constraintVec = []
        converted = []
        for i,clist in enumerate(cons):
            for constraint in clist:
                if len(constraint[0])>self.generator.order:
                    raise ValueError(f"Constraint {constraint[0]} higher order than VoltageGenerator object. "
                                     "Consider specifying a new VoltageGenerator at higher order. "
                                     "Default order is 2, orders up to 4 supported.")                    
                iC = function_map(constraint[0])
                converted += [iC+i*numCperPoint]
                constraintVec += [constraint[1]]
        
        return reduceColumns[converted], constraintVec
    
    def massFromIon(self,ion):
        """
        Get the mass for an ion specified as a string of form "XXNNN"
        where XX is the periodic table abreviation of the ion and NNN 
        is its isotope mass number.
        
        Assumes singly ionized case, accounts for electron mass.
        Ionization energy not significant, typically of order <1e-8 amu.
        """
        amu = 1.66053904e-27  # in kg
        massELEC = 5.485799e-4 # in amu
        match ion.lower():
            case 'be9':
                mass = 9.01218
            case 'ca40':
                mass = 39.96259
            case 'sr88':
                mass = 87.90561
            case 'ba138':
                mass = 137.90525
            case 'yb171':
                mass = 170.93632 
        mass -= massELEC
        mass *= amu
        return mass

                
E = VoltageCalculator()
v1 = E.get_voltages()
E.specify_fixed_voltages({16:-24})
v2 = E.get_voltages()
v3 = {k:i-j for k,i,j in zip(v1.keys(),v1.values(),v2.values())}
E.get_coefficients(v3)
E.get_trap_frequency((0,0,50),v1,[21],50,37e6,'sr88')