import unittest
from evaluate_local_stability import coordinates, stability, order


class StabilityTest(unittest.TestCase):
    def test_water(self):
        self.assertEqual(stability(["O","H","H"],[(0,0,0),(.96,0,0),(-.24,.93,0)]),(3,3,True))

    def test_dissociated(self):
        self.assertEqual(stability(["H","H"],[(0,0,0),(4,0,0)]),(0,2,False))

    def test_bond_orders(self):
        self.assertEqual([order("C","C",d) for d in (1.2,1.34,1.54,2)], [3,2,1,0])
        self.assertEqual(order("N","C",1.16),order("C","N",1.16))

    def test_coordinates_ignore_invalid_bonds(self):
        a,p=coordinates("H@0,0,0 H@0.74,0,0 # invalid", "rcmt")
        self.assertEqual(stability(a,p),(2,2,True))

    def test_bad_coordinate(self):
        with self.assertRaises(ValueError):
            coordinates("H@nan,0,0 #", "rcmt")


if __name__ == "__main__":
    unittest.main()
