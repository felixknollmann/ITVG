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

from scipy.interpolate import RegularGridInterpolator

# Generate a function map specifying the ordering of basis functions.
# These basis functions are used in the computation of directional
# derivatives from gridded scalar potential data.
w = ['w','x','y','z']
allcoeffs = [(a+b+c+d).replace('w','') for a,b,c,d 
                in itertools.product(w,w,w,w) if a<=b<=c<=d]
function_map = lambda c:allcoeffs.index(c)

def sort_constraints(cons):
    """
    Sorts constraints takes an array of constraint arrays for each taylor expansion point.
    Each constraint array contains constraint tuples.
    Each constraint tuple is of the form ('www',val) where 'www' is a taylor monomial
    consisting of products of x,y, or z, and val is the value of the constraint in
    units of Volts/m^N/scale^N where N is the length of 'www'.
    
    This function sorts the constraints into the order expected internally by the matrix
    manipulation linear algebra machinery which supports voltage generation.
    
    It also sorts the constraint strings so that monomials specified as 'yx' become 'xy'.
    """
    if isinstance(cons[0][0],type('')):
        cons = [cons]
    newcons = []
    
    for c in cons:
        cs = [(''.join(sorted(s)),v) for s,v in c]
        monomialsOnly = [s[0] for s in cs]
        if len(monomialsOnly)!=len(set(monomialsOnly)):
            logging.exception('Repeated Constraints found!')
            raise ValueError('Repeated Constraint Found.')
        newcons.append(sorted(cs,key=lambda x:str(len(x[0]))+x[0]))
    return newcons


class VoltageCalculator():
    """
    This class calculates voltages specific to a given electrode wiring configuration.
    It interfaces with a more general VoltageGenerator object which manages the relationship
    between electrode voltages and taylor coefficients.
    """

    def __init__(self,generator=None,map='default', rf={'RF':(0,0)}, ion=''):
        if generator==None:
            self.generator = vg.VoltageGenerator(r'N:\Programs\Ions Share\TrapFiles\LL Standard Traps\GridFiles')
        else:
            self.generator = generator
        if map=='default':
            map = {i:[i] for i in self.generator.electrodes}
            I = max(self.generator.electrodes)
            map.pop(I)
            map['RF'] = [I]
        self.specify_mapping(map,rf=rf)

        self.ion = ion

    def get_standard_voltages(self, R=[(0,0,50)], trap_freq=1.3, radial_sep=3.5, shims=[(0,0,0)], angle=30, ion='',relax_yz=False):
        """
        Returns voltages under standard preferences regarding the taylor expansion 
        of the potential in the vicinity of the ion. These include: 
          *  alignment with the pseudopoential y-axis (xy=xz=0), 
          *  degeneracy breaking in the radial directions (xx=-4yy, zz=3yy for radial_sep=3.5),
          *  yy term corresponding to an axial trap frequency defaulting to 1.3 MHz. 
          *  rotation angle of axes about the pseudopotential y-axis defaulting to 30 degrees.
          *  assumed mass for frequency calculation of Sr88 mass or another ion (see massFromIon)
          *  same settings at all points for multiple wells.
        """
        # Assign mass or use already specified mass.
        mass = self.massFromIon(ion)
            
        # elementary charge in coulombs
        Q = 1.602177e-19  
        
        if type(R[0])==type(3):
            R = [R]
        if type(shims[0])==type(0):
            shims = [shims]
        while len(shims)<len(R):
            shims += [shims[-1]]
        yy = 0.5 * mass * (2 * np.pi * 1e6 * trap_freq)**2 * (1e-6)**2 / Q
        xx, zz = -yy*(radial_sep+1/2), yy*(radial_sep-1/2)
        xx, xz, zz = self.rotate_coeffs(angle*np.pi/180,xx,0,zz)

        constraints = [[('x', s[0]), ('y', s[1]), ('z', s[2]), ('xx',xx), ('xy', 0), ('xz', xz), ('yy', yy), ('yz', 0)] for s in shims]
        if relax_yz:
            for c in constraints:
                c.remove(('yz',0)) 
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
    
    def get_grid_of_points(self, x_values, y_values, z_values):
        """
        Returns a y-sorted array of [x, y, z] values of points in 3D space, given by the supplied ranges of x, y, and z values.
        Pass a length-one list ([val]) for any parameter for lower-dimensional cases. 
        """
        return self.generator.cartesian_product_ysort(x_values, y_values, z_values)

    def get_potential_on_grid(self, voltage_map, eval_points):
        """
        Given a set of voltages and a grid of points, returns the potential at each point.
        The potential is calculated as the sum of the potentials from each electrode, weighted by the voltage on that electrode.
        TODO: Make this play nicely with more complicated mappings of electrodes, and not just ignore RF.
        """
        electrode_map = self.map

        pot_arr = np.array([np.sum([self.generator.unit_potentials[electrode](eval_points)
                    for electrode in electrode_map[e]], axis=0) for e in electrode_map])
        if isinstance(voltage_map, list):
            computed = []
            for vm in voltage_map:
                voltages = np.array([vm[k] for k in electrode_map])
                computed.append(pot_arr.T @ voltages)
            return computed
        voltages = np.array([voltage_map[k] for k in electrode_map])
        return pot_arr.T @ voltages
    
    def get_potential_interpolator(self, eval_potential, x_vals=[0], y_vals=[0], z_vals=[50], eval_times=[0], method='cubic'):
        """
        Returns a function that can be used to interpolate the potential at arbitrary points (and times).
        The function takes a single argument, which is an array of points, and returns the potential at those points.
        The method can be 'linear', 'nearest', 'zero', 'slinear', 'quadratic', 'cubic', or 'quintic'.
        If eval_times is a single value, the function takes only spatial coordinates and only interpolates in space.
        If eval_times is a list, the function takes spatial and time coordinates and interpolates in both space and time.
        """
        eval_points = [np.asarray(x_vals), np.asarray(y_vals), np.asarray(z_vals)]
        vary_indices = [i for i in range(len(eval_points)) if not np.allclose(eval_points[i], eval_points[i][0])]

        eval_points = tuple([eval_points[i] for i in vary_indices])
        eval_potential = np.asarray(eval_potential)
        eval_potential = np.moveaxis(eval_potential, 0, -1)
        eval_times = np.asarray(eval_times)

        if eval_times.size > 1:
            eval_points = tuple(list(eval_points) + [eval_times])

        interpolator = RegularGridInterpolator(eval_points, eval_potential, method=method)

        def interp_func(R):
            R = np.asarray(R)
            local_vary_indices = list(vary_indices)
            if len(eval_times) == 1:
                R = R[:, local_vary_indices]
            else:
                local_vary_indices = local_vary_indices + [3] # Add time axis
                R = R[:, local_vary_indices]
    
            return interpolator(R)
        
        return interp_func

    # def interpolate_potential(self, eval_potential, eval_points, R=[(0, 0, 50)], eval_times=0, times=0, method='cubic'):
    #     """
    #     Interpolates the potential to non-grid points using the specified method.
    #     Optionally interpolates between multiple time points.
    #     The method can be 'linear', 'nearest', 'zero', 'slinear', 'quadratic', 'cubic', or 'quintic'.
    #     Given a grid (eval_points) and the potential at those points (eval_potential), the function 
    #     returns the potential evaluated at the specified points (R). For time interpolation, supply
    #     a list for eval_potential, eval_points, and times.
    #     """
    #     R = np.asarray(R)
    #     times = np.asarray(times)
    #     eval_times = np.asarray(eval_times)
    #     eval_points = np.asarray(eval_points)

    #     # Determine which dimensions vary in the evaluation grid.
    #     vary_indices = [i for i in range(eval_points.shape[1]) if not np.allclose(eval_points[:, i], eval_points[0, i])]

    #     # If some axes are constant, drop them from both eval_points and R.
    #     if len(vary_indices) < eval_points.shape[1]:
    #         eval_points = eval_points[:, vary_indices]
    #         if R.ndim == 1:
    #             R = R[vary_indices]
    #         else:
    #             R = R[:, vary_indices]

    #     if eval_times.size == 1:
    #         # Only interpolate in space, not time
    #         if eval_points.shape[1] > 2 and method not in ['linear', 'nearest']:
    #             raise ValueError("For interpolation over more than 2 dimensions, only 'linear' or 'nearest' interpolation methods are supported.")
    #         interp_data = griddata(eval_points, eval_potential, R, method=method)
    #         return interp_data
    #     else:
    #         # Interpolate for each time
    #         # Convert eval_points from 3-vectors to 4-vectors by appending the corresponding time.
    #         new_eval_points = np.array([ [*pt, t] for pt, t in zip(eval_points, eval_times)])
    #         print(new_eval_points)
    #         if new_eval_points.shape[1] > 2 and method not in ['linear', 'nearest']:
    #             raise ValueError("For interpolation over more than 2 dimensions, only 'linear' or 'nearest' interpolation methods are supported.")

    #         R = np.array([ [*r, t] for r, t in zip(R, times)])

    #         interp_data = griddata(new_eval_points, eval_potential, R, method=method)
    #         return interp_data

    def get_trap_frequency(self, R, voltages, rf={'RF':(0,0)}, ion=''):
        """
        This function takes the pseudopotential into account and uses it to compute the
        expected trapping frequencies. There's an extra factor of 2 in here that I don't
        fully understand, but it gives radial frequencies that agree with simultaneous 
        measurements on COTIAC of radial frequency and RF voltage.
        
        Rf parameters may already be specified in specify_mapping or specify_rf_voltages.
        Otherwise, they can be passed directly here as arguments.
        rf_frequency should be a natural frequency in MHz.
        rf_voltage should be the amplitude of the rf_voltage, 
            i.e. the peak instantaneous voltage relative to ground.
        rf_electrodes is a list of ITVG electrodes corresponding
            to the electrodes on which RF is applied.
        """
        # Get variables from args or else from class or else error
        if rf=={'RF':(0,0)}:
            if self.rf==rf:
                logging.exception('RF parameters not yet specified.')
                raise ValueError('RF parameters not yet specified.')
            else:
                rf = self.rf
        elif self.rf!=rf:
            if self.rf!={'RF':(0,0)}:
                logging.warning('RF Args to get_trap_frequency different than previously stored. Overwriting.')
            self.specify_rf_voltages(rf)            
        
        # Get RF parameters:
        RFvoltage, RFfreq = list(rf.values())[0]
        RFfreq *= 1e6
        if len(set(rf.values()))>1:
            logging.warning('Trap frequency computation only supports one RF voltage, frequency tuple.'
                            f'Using RF voltage of {RFvoltage} V and frequency of {RFfreq} MHz.')
            
        # Assign mass or use already specified mass.
        mass = self.massFromIon(ion)
        
        # elementary charge in coulombs
        Q = 1.602177e-19  
        
        # We need the taylor coefficients of the RF electrode(s) near R.
        matrixCols = []
        for rfk in rf.keys():
            matrixCols += [self.generator.electrodes.index(rfki) for rfki in self.map[rfk]]
        coeffs = np.sum(self.generator.generateCMatrixPoint(R)[:,matrixCols],1)
        
        # Now we want the curvature of the pseudopotential.
        # I have V= f(x,y,z) about R via the coeffs, taylor expansion.
        # To get the pseudopot expanded in taylor monomials, we have to
        # contract a few tensors. I couldn't figure out how to do this
        # in some pretty way, so I did it by hand and then coded it up
        # as concisely as I could.
        vxx,vxy,vxz,vyy,vyz,vzz = tuple(coeffs[4:10])
        prodsum = lambda y,z:sum(2*a*b for a,b in zip(y,z))
        xx = prodsum([vxx,vxy,vxz],[vxx,vxy,vxz])
        yy = prodsum([vxy,vyy,vyz],[vxy,vyy,vyz])
        zz = prodsum([vxz,vyz,vzz],[vxz,vyz,vzz])
        xy = prodsum([vxx,vxy,vxz],[vxy,vyy,vyz])
        xz = prodsum([vxx,vxy,vxz],[vxz,vyz,vzz])
        yz = prodsum([vxy,vyy,vyz],[vxz,vyz,vzz])
        pseudoCoeffs = np.array([xx,xy,xz,yy,yz,zz])
        pseudoCoeffs *= 2 * RFvoltage**2 * Q / (4 * mass * (2*np.pi*RFfreq)**2 * self.generator.scale**2)
        
        # Next we want to add this to the DC potential, solve the Hessian,
        # and grab the eigenvectors.
        coeffStrs = ['xx','xy','xz','yy','yz','zz']
        dcCoeffs = self.get_coefficients(voltages,coeffStrs)
        combined = pseudoCoeffs + np.array([dcCoeffs[c] for c in coeffStrs])
        hesh = combined[[[0,1,2],[1,3,4],[2,4,5]]]

        eigVals = np.linalg.eig(hesh)[0]
        
        # These are in joules or something, get to frequency.
        freqs = np.sqrt(eigVals * Q / (0.5*mass)) / (2*np.pi) / self.generator.scale
        
        # convert to MHz
        freqs *= 1e-6
        return freqs
        
    def specify_mapping(self, map, fixed={}, rf={}):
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
        
        It is also possible to specify that a list with the same ordering 
        used to define keys in the mapping be returned, see get_voltages.

        When a user requests coefficients corresponding to some voltages,
        the voltages will also be interpreted according to this map.
        
        A user may also specify some of the voltages to be fixed, as a
        dictionary with the keys of the fixed control voltages and the
        values to which they are fixed, in units of Volts.
        
        A user may also specify some of the electrodes to be for applying
        RF, as a dictinoary with the keys of those control voltages and
        a tuple of (amplitude,frequency) as values.
        """
        self.map = map.copy()
        self.voltageNum = len(self.map.keys())
        self.mapMatrix = np.zeros((self.generator.elNum,self.voltageNum))
        for i,tied in enumerate(self.map):
            for t in self.map[tied]:
                tind = self.generator.electrodes.index(t)
                self.mapMatrix[tind,i] = 1
        if any(np.sum(self.mapMatrix,1))>1:
            raise ValueError('Electrode mapped to multiple Voltages')
        if len(fixed)>0:
            self.specify_fixed_voltages(fixed)
        if len(rf)>0:
            self.specify_rf_voltages(rf)
            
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
        if hasattr(self,'fixed'):
            if fixed!=self.fixed:
                logging.warning(f"Fixed voltages previously set. Overwriting.")
            else:
                return
        self.fixed = {}
        for k,v in fixed.items():
            if k not in self.map:
                logging.warning(f"Key '{k}' fixed to {fixed[k]} not found, ignoring.")
            else:
                self.fixed[k] = v

    def specify_rf_voltages(self,rf):
        """
        Specify electrodes to be used for the application of RF.
        The specification is in the form of a dictionary mapping
        the control voltages from the electrode map that are to
        be used for RF to a tuple of RF amplitude and frequency.
        
        RF amplitude should be in Volts, and should represent half
        of the peak to peak Voltage difference during the RF
        waveform. Rf frequency should be the natural frequency
        in units of MHz.
        
        For example {'RF1':(50,37),'RF2':(50,37)} would indicate that the 
        electrodes corresponding to the control voltage keys 'RF1' and 
        'RF2' in the electrode map are used for applying 50 Vp of RF at 37 MHz.
        
        Unless the RF control electrode has already been fixed to some
        other value, it is assumed that no DC voltage may be assigned
        to the RF control electrode, and so an entry is made in the
        fixed voltage dictionary corresponding to this electrode.
        """
        self.rf = rf
        if not hasattr(self,'fixed'):
            self.fixed = {}
        for k in self.rf.keys():
            if k not in self.fixed:
                self.fixed[k] = 0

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
        C = np.zeros(self.generator.elNum)
        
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
        if ion=='':
            if self.ion=='':
                logging.warning('No Ion specified, assigning Sr88 for this calculator.')
                ion='Sr88'
                self.ion = ion.lower()
            else:
                ion = self.ion
        elif self.ion!=ion.lower():
            if self.ion!='':
                logging.warning(f'Ion "{ion}" specified to get_trap_frequency '
                                f'different than previously stored: "{self.ion}". '
                                'Overwriting.')
            self.ion = ion.lower()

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

 
# E = VoltageCalculator()
# v1 = E.get_voltages()
# E.specify_fixed_voltages({16:-24})
# v2 = E.get_voltages()
# v3 = {k:i-j for k,i,j in zip(v1.keys(),v1.values(),v2.values())}
# E.get_coefficients(v3)
# #E.get_voltages(R=[(0,1,50)])
# #print(E.get_voltages(R=[(0,1.00001,50)])[1]-E.get_voltages(R=[(0,1,50)])[1])
# out = E.get_trap_frequency((0,0,50),v1,{'RF':(50,37)},'sr88')