import unittest

import collections
import numpy as np

import VoltageGeneration
from VoltageGeneration import VoltageGeneration as vg_class


class ITVGHelpersTestCase(unittest.TestCase):
    def testComputePseudopotMultiple(self):
        """Test that we can handle multiple points"""
        e_field_arr = np.zeros((131, 3))
        computed_pseudopot = VoltageGeneration.compute_pseudopot(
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

        computed_pseudopot = VoltageGeneration.compute_pseudopot(
            e_field_arr, v_rf, mass, rf_omega, scale)
        expected_pseudopot = VoltageGeneration.ELEM_CHARGE \
            * np.array([0, 169, 1681]) / 4

        np.testing.assert_equal(computed_pseudopot, expected_pseudopot)

    def testComputePseudopotAmpScaling(self):
        """Test that pseudopotential is proportional to v_rf**2"""
        v_rf = 13
        mass = 1
        rf_omega = 1
        scale = 1

        computed_pseudopot = VoltageGeneration.compute_pseudopot(
            [[3, 4, -12]], v_rf, mass, rf_omega, scale)
        expected_pseudopot = VoltageGeneration.ELEM_CHARGE * v_rf**2 \
            * np.array([169]) / 4

        np.testing.assert_equal(computed_pseudopot, expected_pseudopot)

    def testComputePseudopotMassScaling(self):
        """Test that pseudopot scales as m^-1"""
        v_rf = 1
        mass = 13
        rf_omega = 1
        scale = 1

        computed_pseudopot = VoltageGeneration.compute_pseudopot(
            [[3, 4, -12]], v_rf, mass, rf_omega, scale)
        expected_pseudopot = VoltageGeneration.ELEM_CHARGE / mass \
            * np.array([169]) / 4

        np.testing.assert_equal(computed_pseudopot, expected_pseudopot)

    def testComputePseudopotScaleScaling(self):
        """Test that pseudopotential is proportional to scale ** -2"""
        v_rf = 1
        mass = 1
        rf_omega = 1
        scale = 13

        computed_pseudopot = VoltageGeneration.compute_pseudopot(
            [[3, 4, -12]], v_rf, mass, rf_omega, scale)
        expected_pseudopot = VoltageGeneration.ELEM_CHARGE \
            * np.array([169]) / 4 / scale**2

        np.testing.assert_equal(computed_pseudopot, expected_pseudopot)

if __name__ == '__main__':
    unittest.main()
