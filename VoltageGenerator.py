"""
This module generates electrode voltage sets.
It has everything needed to support another script
through direct import.
"""
import csv
import itertools
import os
from os.path import join
import time
import pickle
import statistics
import collections
import logging

import numpy as np
import numpy.linalg as la
from scipy.interpolate import RegularGridInterpolator

class VoltageGenerator():
    """
    Voltage Generator manages grid file imports, interpolating them,
    and manages the relationship between electrode voltages and taylor
    expansion coefficients about points of interest.
    
    Unlike earlier versions, the VoltageGenerator has been paired down
    to include only the essentials to this. Other classes can build more
    complex or specific functions through inheritence or instantiation.
    
    In particular, nothing in this class should be specific to:
     * A particular control voltage arrangement
     * A tying together or grounding of certain electrodes
     * The application of RF or its magnitude or frequency
     * The ion for which voltages will be used
     
    Inheriting or instantiating methods or classes will be able to make
    use of this class for these more specific functions simply by generating
    a CMatrix (see generateCMatrixPoint) and eliminating/combining rows/columns
    appropriately.
    
    Even pseudopotential calculations can be performed using the taylor
    expansions of the RF electrode contained in said CMatrix, without any
    need to directly import or interpolate electric field information.
    """
    def __init__(self, grid_path, scale=1e-6, fit_ranges=[3,3,3], order=2):
        """
        grid_path must be specified.
        
        scale almost always 1e-6 for microns but other options supported.
        
        fit_ranges specifies how far away from a target point should be
        including when fitting taylor coefficients.
        
        order gives the taylor order for fitting. Second order should be
        sufficient unless splitting/joining are necessary. In this case
        fourth order will be required.
        """
        self.scale = scale
        self.fit_ranges=fit_ranges
        self.grid_path = grid_path
        self.order = order

        self.CMats = {}
        
        # Thanks to caching of interpolators, this almost always runs in under a few seconds.
        import_start_time = time.time()
        self.import_unit_potentials()
        print("Done in {:.2f} s".format(time.time() - import_start_time))

        self.electrodes = list(self.unit_potentials.keys())
        self.electrodes.sort()
        self.elNum = len(self.electrodes)

    def import_unit_potentials(self):
        """
        Import specified grid files. Return interpolators for each electrode
        giving the electric potential when 1V is applied and others grounded.

        Grid filename format: {someCommonStringStub}{someNoneDigit}{someDigits}.{someExtension}
        Grid files should be the most plentiful member of given directory. There should
        only be one batch of grid files in the directory.

        Grid files must contain tab-separated values on each line,
        with the schema
            x, y, z, V, ...
        where x, y, z are position coordinates (in meters * `scale`),
        V is the voltage (in volts). Legacy files may also have E-fields,
        but this is unnecessary.

        Rows must be sorted first by z, then y, then finally x
        (all in ascending order). TODO check if this is true.
        """
        allFiles = os.listdir(self.grid_path)

        # Import pickled version if this has been done before!
        if 'savefields.dat' in allFiles:
            pickleFile = join(self.grid_path,'savefields.dat')
            with open(pickleFile,'rb') as f:
                print('using previous import in this path')
                self.unit_potentials, self.spaces = pickle.load(f)
                return

        digits = [str(i) for i in range(10)]
        def stripdigits(s):
            while s[-1] in digits:
                s = s[:-1]
            return s

        # Strip digits off of the gridfiles, get stub assuming grid files are the
        # the statistically most prevalent member of the directory.
        allFileStubs = [stripdigits(f.split('.')[0]) for f in allFiles]
        sharedStub = statistics.mode(allFileStubs)
        allGridFiles = [f for f in allFiles if f.startswith(sharedStub)]
        
        # These are all of the electrode numbers for which grid files exist.
        GridNumbers = [int(gf.lstrip(sharedStub).split('.')[0]) for gf in allGridFiles]

        # Sanity Checks
        if len(GridNumbers)<5:
            print('Very few grid files found.')
        if max(GridNumbers)-min(GridNumbers)+1>len(GridNumbers):
            print(f'Found {len(GridNumbers)} gridfiles with suffixes '
                  'from {min(GridNumbers)} to {max(GridNumbers)}, '
                  'so some numbers are missing or intentionally skipped.')

        # Use this to study lattice spacing of the grid files
        def get_spaces(lattice_data):
            unique_ldata = [set(lattice_data[:,i]) for i in range(3)]
            spaces = [np.linspace(min(u),max(u),len(u)) for u in unique_ldata]
            dimensions = [len(u) for u in unique_ldata]
            return spaces,dimensions

        interpolators = {}
        spaces_known = False
        print("Importing electrodes...", end = "")
        first = True
        for fname,electrode_num in zip(allGridFiles,GridNumbers):
            print(electrode_num, end = " ")

            full_path = os.path.join(self.grid_path, fname)
            with open(full_path, 'r') as f:
                csv_data = csv.reader(f, delimiter='\t')
                grid_file_data = np.array(list(csv_data), dtype=np.float32)
                potential_arr = grid_file_data[:, 0:4].copy()

                spaces, dimensions = get_spaces(grid_file_data)
                
                # Unless its our first pass, make sure grid file spacing same for all grid files.
                if spaces_known:
                    if any([(s1!=s2).any() for (s1,s2) in zip(spaces, self.spaces)]):
                        raise ValueError(f'Grid file #{electrode_num} has different lattice spacing than others.')
                else:
                    self.spaces,self.dimensions = spaces, dimensions
                    spaces_known = True

                # Setup the interpolators.
                interp_data = potential_arr[:, 3].reshape(dimensions, order='F')
                """key line"""
                if first:
                    print(len(spaces))
                    print(len(spaces[0]))
                    print(len(spaces[1]))
                    print(len(spaces[2]))
                    print(interp_data.shape)
                    print(spaces)
                    print(interp_data)
                    # save spaces and interp_data for the first electrode as a .txt file
                    np.savetxt('spaces.csv', spaces[1], delimiter=',')
                    interp_for_print = interp_data.tolist()
                    with open('interp_data.csv', 'w', newline='') as csvfile:
                        writer = csv.writer(csvfile, delimiter=',')
                        writer.writerows(interp_for_print)
                    # np.savetxt('interp_data.txt', interp_for_print, delimiter=',')
                    first = False
                interpolator = RegularGridInterpolator(spaces, interp_data,method='linear')
                interpolators[electrode_num] = interpolator
        
        self.unit_potentials = interpolators
        
        # pickle the results for next time. 
        # pickle is python's compact and general object to file caching system.    
        with open(join(self.grid_path,'savefields.dat'),'wb') as f:
            pickle.dump((interpolators,spaces),f)
        return interp_data, spaces

    def cartesian_product_ysort(self,xpts, ypts, zpts):
        """
        Given sorted 1D arrays xpts, ypts, zpts,
        return the Cartesian product xpts * ypts * zpts,
        sorted first by y, then z, then x.
        """
        return np.roll(
            np.array(np.meshgrid(ypts, zpts, xpts)).reshape(3, -1).T,
            1,axis=1,)

    def evaluate_f_vector(self, positions):
        """
        Evaluate basis functions (typically bivariate
        monomials like f(x,y,z) = xy) on some set of 3D coordinates.
        
        Previously this was accomplished with a cleverly defined dictionary
        of python lambda functions taking a point x,y,z as input and 
        returning the desired monomial.
        
        In this incarnation, I instead perform tensor contraction and tensor
        multiplication with appropriately defined tensors to more efficiently
        perform this function, eliminating costly reshape calls on large
        multivariate tensors.
        
        Parameters
        ----------
        positions : array_like, shape (k1, k2, ..., kn, 3)
            Any tensor of 3D positions, most nested dim contains the x,y,z.

        Returns
        -------
        full_tensor : ndarray, shape (k1, k2, ..., kn, #monomials)
            A correspondingly shaped tensor but most nested dim contains
            all the basis functions (x,y,z,xx,xy,xz,...) evaluated at the
            points specified in positions.
        """
        
        shape3D = list(np.shape(positions))
        shape3D[-1] = 1
        full_tensor = np.full(shape3D,1)
        
        # One tensor operation performed for each order. (tensor contraction is linear)
        for o in range(1,self.order+1):
            
            # Build up arrays of each possible combination of x,y, and z.
            # combos_with_replacement is like the mathematically defined
            # notion of a combination, but allows duplicates (xx, yy, etc).
            a = itertools.combinations_with_replacement([[1,0,0],[0,1,0],[0,0,1]],o)
            
            # itertools gives back tuples, this lists them back out.
            aa = np.array([list(i) for i in a])
            
            # This transposition and contraction achieves the evaluation of all
            # the order one monomials on all the positions
            aa = np.moveaxis(aa,0,-1)
            contract = np.tensordot(positions,aa,axes=([-1],[1]))
            
            # And here we multiply the order ones by each other along axis 1 with length o
            # to get order o terms.
            multiply = np.prod(contract,axis=1)
            
            full_tensor = np.concatenate((full_tensor,multiply),-1)
                
        return full_tensor

    def get_electrode_coefficients(self, electrode, R):
        """
        Given a list of electrodes, find the Taylor coefficients of the
        resulting potential in a neighborhood of a specified point R
        by fitting to values in a lattice around R spaced as the grid files
        and extending amounts specified by self.fit_ranges.

        Parameters
        ----------
        electrodes : iterable<int>
            Electrodes tied together, specified as grid file numbers.
        R : array_like, shape (3,)
            Taylor expansion point.

        Returns
        -------
        coeff_fit : ndarray, shape (len_basis,)
            Fitted coefficients for the Taylor expansion of the electric
            potential around R when specified electrodes are have unit
            voltage applied, specified in the taylor order
        """
        r = np.array(R).reshape(-1, 3)
        assert r.shape == (1, 3)

        # Accumulate all coordinates where the unit potentials will be evaluated.
        # Need a grid centered on target point that doesn't exceed boundaries.
        coords_array = []
        for space, r_coord, fit_range in zip(self.spaces, r[0], self.fit_ranges):
            if not space[0]<r_coord<space[-1]:
                raise ValueError(f"Coordinates {R} not in bounds")
            spacing = space[1]-space[0]
            useful_array = np.linspace(r_coord - fit_range*spacing,r_coord + fit_range*spacing, 2*fit_range+1)
            useful_array = useful_array[useful_array < max(space)]
            useful_array = useful_array[useful_array > min(space)]
            coords_array.append(useful_array)
        xpts, ypts, zpts = coords_array

        # cartesian product, but sorted first by y, then z, then x.
        lattice_points = self.cartesian_product_ysort(xpts, ypts, zpts)
        pot = self.unit_potentials[electrode](lattice_points)
        #pot = self.compute_potential(lattice_points, electrode)  # This is a 1D list

        # Most expensive functions here until return: 
        f_matrix_transpose = self.evaluate_f_vector(lattice_points - r)

        f_pinv = la.pinv(f_matrix_transpose)  # pinv commutes with transposition
        coeff_fit = np.dot(f_pinv, pot)

        return coeff_fit#, pot

    def generateCMatrixPoint(self, R):
        """
        Given a single point R, returns a matrix C which maps voltages to taylor coefficients there.
        Caches to self.CMats, so only one computation per call for a given point R.
        
        R should be a tuple of three integers or floats, but this method will tolerate any nested
        iterable that flattens to length three.
        """
        # Flatten R just in case
        def flatten(x): 
            if not isinstance(x,collections.abc.Iterable):
                return [x]
            return [a for i in x for a in flatten(i)]
        R = tuple(flatten(R))
        
        # 
        if len(R)!=3:
            raise ValueError('R sent to generateCMatrixPoint must be a length three position tuple.')
            
        if not R in self.CMats.keys():
            for i, el in enumerate(self.electrodes):
                A = self.get_electrode_coefficients(el,R)
                if i==0:
                    Cpt = np.zeros((self.elNum,len(A)))
                Cpt[i] = A
            self.CMats[R] = Cpt.T
        return self.CMats[R]