import unittest

import collections
import numpy as np

from VoltageGeneration import *


class ITVGHelpersTestCase(unittest.TestCase):
    def testComputePseudopotMultiple(self):
        """Test that we can handle multiple points"""
        e_field_arr = np.zeros((131, 3))
        computed_pseudopot = compute_pseudopot(
            e_field_arr, 1, 1, 1, 1)

        self.assertEqual(len(computed_pseudopot), 131)

    def testComputePseudopot(self):
        """Test that we get the right numbers."""
        e_field_arr = [
            [0, 0, 0],
            [3, 4, -12],
            [-24, 32, 9],
        ]
        v_rf = 1
        mass = 1
        rf_omega = 1
        scale = 1

        computed_pseudopot = compute_pseudopot(
            e_field_arr, v_rf, mass, rf_omega, scale)
        expected_pseudopot = ELEM_CHARGE \
            * np.array([0, 169, 1681]) / 4

        np.testing.assert_equal(computed_pseudopot, expected_pseudopot)

    def testComputePseudopotAmpScaling(self):
        """Test that pseudopotential is proportional to v_rf**2"""
        v_rf = 13
        mass = 1
        rf_omega = 1
        scale = 1

        computed_pseudopot = compute_pseudopot(
            [[3, 4, -12]], v_rf, mass, rf_omega, scale)
        expected_pseudopot = ELEM_CHARGE * v_rf**2 \
            * np.array([169]) / 4

        np.testing.assert_equal(computed_pseudopot, expected_pseudopot)

    def testComputePseudopotMassScaling(self):
        """Test that pseudopot scales as m^-1"""
        v_rf = 1
        mass = 13
        rf_omega = 1
        scale = 1

        computed_pseudopot = compute_pseudopot(
            [[3, 4, -12]], v_rf, mass, rf_omega, scale)
        expected_pseudopot = ELEM_CHARGE / mass \
            * np.array([169]) / 4

        np.testing.assert_equal(computed_pseudopot, expected_pseudopot)

    def testComputePseudopotScaleScaling(self):
        """Test that pseudopotential is proportional to scale ** -2"""
        v_rf = 1
        mass = 1
        rf_omega = 1
        scale = 13

        computed_pseudopot = compute_pseudopot(
            [[3, 4, -12]], v_rf, mass, rf_omega, scale)
        expected_pseudopot = ELEM_CHARGE \
            * np.array([169]) / 4 / scale**2

        np.testing.assert_equal(computed_pseudopot, expected_pseudopot)

    def testRotateCoeffsIdentity(self):
        """The identity shouldn't be affected by coordinate rotation"""
        rotated_identity = rotate_coeffs(np.radians(45), 1, 0, 1)
        np.testing.assert_almost_equal(rotated_identity, [1, 0, 1])

    def testRotateCoeffsZero(self):
        """0 rotation should do nothing."""
        rotated_pauli_z = rotate_coeffs(0, 1, 0, -1)
        np.testing.assert_equal(rotated_pauli_z, [1, 0, -1])

    def testRotateCoeffsPi(self):
        """Pi rotation shouldn't do anything to quadratic forms."""
        rotated_pauli_z = rotate_coeffs(np.radians(180), 1, 0, -1)
        np.testing.assert_almost_equal(rotated_pauli_z, [1, 0, -1])

    def testRotateCoeffsHalfPi(self):
        """Pi/2 rotation should swap eigenvectors"""
        rotated_pauli_z = rotate_coeffs(np.radians(90), 1, 0, -1)
        np.testing.assert_almost_equal(rotated_pauli_z, [-1, 0, 1])

    def testRotateCoeffsQuarterPi(self):
        """Clockwise pi/4 rotation of [[1,0],[0,-1]] axes
        should give -X = [[0,-1],[-1,0]]."""
        rotated_pauli_z = rotate_coeffs(np.radians(45), 1, 0, -1)

        # [x, z] . (-X) . [x,z]^T = -2xz; note factor of 2!
        np.testing.assert_almost_equal(rotated_pauli_z, [0, -2, 0])


class VoltageGenerationTestCase(unittest.TestCase):
    def testObjectInstantiation(self):
        """Make sure we can instantiate the object."""
        vg = VoltageGeneration(
            'testgridfiles',
            'TestGridFiles',
            [[1]], [2],
            scale=1e-6, verbose=False
        )

    def testGetElectrodeCoefficients(self):
        """Check we can fit Taylor coefficients for electrode potentials."""
        vg = VoltageGeneration(
            'testgridfiles',
            'TestGridFiles',
            [[1]], [2],
            order=2, scale=1e-6, verbose=False
        )
        yy_coeff_ind = vg.function_map['yy']
        yy_coeff = vg.get_electrode_coefficients([1], [0, 0, 0])[yy_coeff_ind]
        self.assertAlmostEqual(yy_coeff, 1)

    def testComputePotential(self):
        """Check we can compute the correct potential at a point."""
        vg = VoltageGeneration(
            'testgridfiles', 'TestGridFiles',
            [[1]], [2], verbose=False
        )
        potential = vg.compute_potential([1, 0, 0], [(1, 13)])
        self.assertEqual(potential, 13)


if __name__ == '__main__':
    unittest.main()
