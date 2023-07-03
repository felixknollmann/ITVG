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

import numpy as np
import numpy.linalg as la
from scipy.interpolate import RegularGridInterpolator

class VoltageGenerator():

    def __init__(self, grid_path='', scale=1e-6, fit_ranges=[5,10,5], order=2):
        self.scale = scale
        self.fit_ranges=fit_ranges
        self.grid_path = grid_path
        self.order = order

        # Generate a function map specifying the ordering of basis functions.
        # These basis functions are used in the computation of directional
        # derivatives from gridded scalar potential data.
        w = ['w','x','y','z']
        self.allcoeffs = ['1']+[(a+b+c+d).replace('w','') for a,b,c,d 
                        in itertools.product(w,w,w,w) if a<=b<=c<=d][1:]
        self.function_map = lambda c:self.allcoeffs.index(c)

        self.constraintNum = len([a for a in self.allcoeffs if len(a)<=order])

        if grid_path=='':
            myCompName = os.environ['COMPUTERNAME']
            if myCompName.endswith('MITLL'):
                if os.name == 'nt':
                    grid_path = 'N:\\Programs\\Ions Share\\TrapFiles\\LL Standard Traps\\GridFiles'
                elif os.name == 'posix':
                    grid_path = '/home/ions/Documents/quanta-ndsp/ITVG/gridfiles/AngleTrap'
            else:
                print('no default grid path specified for voltage NDSPs on this machine.')
                return

        self.CMats = {}

        import_start_time = time.time()
        self.import_unit_potentials(self.grid_path, self.scale)
        print("Done in {:.2f} s".format(time.time() - import_start_time))

        self.electrodes = list(self.unit_potentials.keys())
        self.elNum = len(self.electrodes)

    def import_unit_potentials(self, path):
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

        allFiles = os.listdir(path)

        # Import pickled version if this has been done before!
        if 'savefields.dat' in allFiles:
            pickleFile = join(path,'savefields.dat')
            with open(pickleFile,'rb') as f:
                print('using previous import in this path')
                self.unit_potentials, self.spaces = pickle.load(f)
                return

        digits = [str(i) for i in range(10)]
        def stripdigits(s):
            while s[-1] in digits:
                s = s[:-1]
            return s

        allFileStubs = [stripdigits(f.split('.')[0]) for f in allFiles]
        sharedStub = statistics.mode(allFileStubs)
        allGridFiles = [f for f in allFiles if f.startswith(sharedStub)]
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
            unique_lattice_data = [set(lattice_data[:,i]) for i in range(3)]
            spaces = np.array([np.linspace(min(u),max(u),len(u)) for u in unique_lattice_data])
            dimensions = [len(u) for u in unique_lattice_data]
            return spaces,dimensions

        interpolators = {}
        spaces_known = False
        print("Importing electrodes...", end = "")
        for fname,electrode_num in zip(allGridFiles,GridNumbers):
            print(electrode_num, end = " ")

            full_path = os.path.join(path, fname)
            with open(full_path, 'r') as f:
                csv_data = csv.reader(f, delimiter='\t')
                grid_file_data = np.array(list(csv_data), dtype=np.float32)
                potential_arr = grid_file_data[:, 0:4].copy()

                spaces, dimensions = get_spaces(grid_file_data)
                if spaces_known:
                    if not (self.spaces, self.dimensions)==(spaces,dimensions):
                        raise ValueError(f'Grid file #{electrode_num} has different lattice spacing than others.')
                else:
                    self.spaces,self.dimensions = spaces, dimensions
                    spaces_known = True

                interp_data = potential_arr[:, 3].reshape(dimensions, order='F')
                interpolator = RegularGridInterpolator(spaces, interp_data)
                interpolators[electrode_num] = interpolator

        self.unit_potentials = interpolators        
        with open(join(path,'savefields.dat'),'wb') as f:
            pickle.dump((interpolators,spaces),f)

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

        Parameters
        ----------
        positions : array_like, shape (k1, k2, ..., kn, 3)
            Any tensor of 3D positions, most nested dim contains the x,y,z.

        Returns
        -------
        f_tensor : ndarray, shape (k1, k2, ..., kn, #monomials)
            A correspondingly shaped tensor but most nested dim contains
            all the basis functions (x,y,z,xx,xy,xz,...)
        """
        shape3D = list(np.shape(positions))
        shape3D[-1] = 1
        full_tensor = np.full(shape3D,1)
        for o in range(1,self.order+1):
            a = itertools.combinations_with_replacement([[1,0,0],[0,1,0],[0,0,1]],o)
            aa = np.array([list(i) for i in a])
            aa = np.moveaxis(aa,0,-1)
            contract = np.tensordot(positions,aa,axes=([-1],[1]))
            multiply = np.prod(contract,axis=1)
            full_tensor = np.concatenate((full_tensor,multiply),-1)
                
        return full_tensor

    def compute_potential(self, points, electrode):
        """
        Evaluate the electric potential at specified points given
        specified electrode voltages.

        Parameters
        ----------
        points : array_like, shape (3,) or (N, 3)
            The points at which to evaluate the potential function.
        electrode : number of electrode to charge up to 1 V.

        Returns
        -------
        potential : ndarray
            1D array giving electric potential at the specified points.
        """
        points_arr = np.array(points).reshape(-1, 3)

        if len(points_arr.shape) > 2:
            raise ValueError("`points` not a shape ")
        return self.unit_potentials[electrode](points_arr)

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

        coords_array = []
        for space, r_coord, fit_range in zip(self.spaces, r[0], self.fit_ranges):
            if not space[0]<r_coord<space[-1]:
                raise ValueError(f"Coordinates {R} not in bounds")

            in_range_mask = abs(space - r_coord) <= fit_range
            coords_array.append(space[in_range_mask])
        xpts, ypts, zpts = coords_array

        # cartesian product, but sorted first by y, then z, then x.
        lattice_points = self.cartesian_product_ysort(xpts, ypts, zpts)
        pot = self.unit_potentials[electrode](lattice_points)
        pot = self.compute_potential(lattice_points, electrode)  # This is a 1D list

        # Most expensive functions here until return: 
        f_matrix_transpose = self.evaluate_f_vector(lattice_points - r)

        f_pinv = la.pinv(f_matrix_transpose)  # pinv commutes with transposition
        coeff_fit = np.dot(f_pinv, pot)

        return coeff_fit

    def generateCMatrixPoint(self, R):
        """
        Given a single point R, returns a matrix C which maps voltages to taylor coefficients there.
        """
        if not R in self.CMats.keys():
            Cpt = np.zeros((self.elNum, self.constraintNum))
            for i, el in enumerate(self.electrodes):
                Cpt[i] = self.get_electrode_coefficients(el, R)
            self.CMats[R] = Cpt.T
        return self.CMats[R][1::]