# RoMa
# Copyright (c) 2020 NAVER Corp.
# 3-Clause BSD License.
import unittest
import torch
import roma
import numpy as np
import itertools

device = torch.device(0) if torch.cuda.is_available() else torch.device("cpu")


class TestEuler(unittest.TestCase):
    def test_euler(self):
        batch_shape = torch.Size((3, 2))
        x = torch.randn(batch_shape)
        y = torch.randn(batch_shape)
        q = roma.euler_to_unitquat("xy", (x, y))
        self.assertTrue(q.shape == batch_shape + (4,))

    def test_euler_unitquat_consistency(self):
        device = torch.device(0) if torch.cuda.is_available() else torch.device("cpu")
        dtype = torch.float64
        for degrees in (True, False):
            for batch_shape in [tuple(), torch.Size((30,)), torch.Size((50, 60))]:
                for intrinsics in (True, False):
                    for convention in ["".join(permutation) for permutation in itertools.permutations("xyz")] + [
                        "xyx",
                        "xzx",
                        "yxy",
                        "yzy",
                        "zxz",
                        "zyz",
                    ]:
                        if intrinsics:
                            convention = convention.upper()
                        q = roma.random_unitquat(batch_shape, device=device, dtype=dtype)
                        angles = roma.unitquat_to_euler(convention, q, degrees=degrees, as_tuple=True)
                        self.assertTrue(len(angles) == 3)
                        self.assertTrue(all([angle.shape == batch_shape for angle in angles]))
                        if degrees:
                            self.assertTrue(
                                all([torch.all(angle > -180) and torch.all(angle <= 180) for angle in angles])
                            )
                        else:
                            self.assertTrue(
                                all([torch.all(angle > -np.pi) and torch.all(angle <= np.pi) for angle in angles])
                            )
                        q1 = roma.euler_to_unitquat(convention, angles, degrees=degrees)
                        self.assertTrue(torch.all(roma.unitquat_geodesic_distance(q, q1) < 1e-6))

    def test_euler_rotvec_consistency(self):
        device = torch.device(0) if torch.cuda.is_available() else torch.device("cpu")
        dtype = torch.float64
        for degrees in (True, False):
            for batch_shape in [tuple(), torch.Size((30,)), torch.Size((50, 60))]:
                for intrinsics in (True, False):
                    for convention in ["".join(permutation) for permutation in itertools.permutations("xyz")] + [
                        "xyx",
                        "xzx",
                        "yxy",
                        "yzy",
                        "zxz",
                        "zyz",
                    ]:
                        if intrinsics:
                            convention = convention.upper()
                        q = roma.random_rotvec(batch_shape, device=device, dtype=dtype)
                        angles = roma.rotvec_to_euler(convention, q, degrees=degrees, as_tuple=True)
                        self.assertTrue(len(angles) == 3)
                        self.assertTrue(all([angle.shape == batch_shape for angle in angles]))
                        if degrees:
                            self.assertTrue(
                                all([torch.all(angle > -180) and torch.all(angle <= 180) for angle in angles])
                            )
                        else:
                            self.assertTrue(
                                all([torch.all(angle > -np.pi) and torch.all(angle <= np.pi) for angle in angles])
                            )
                        q1 = roma.euler_to_rotvec(convention, angles, degrees=degrees)
                        self.assertTrue(torch.all(roma.rotvec_geodesic_distance(q, q1) < 1e-6))

    def test_euler_rotmat_consistency(self):
        device = torch.device(0) if torch.cuda.is_available() else torch.device("cpu")
        dtype = torch.float64
        for degrees in (True, False):
            for batch_shape in [tuple(), torch.Size((30,)), torch.Size((50, 60))]:
                for intrinsics in (True, False):
                    for convention in ["".join(permutation) for permutation in itertools.permutations("xyz")] + [
                        "xyx",
                        "xzx",
                        "yxy",
                        "yzy",
                        "zxz",
                        "zyz",
                    ]:
                        if intrinsics:
                            convention = convention.upper()
                        q = roma.random_rotmat(batch_shape, device=device, dtype=dtype)
                        angles = roma.rotmat_to_euler(convention, q, degrees=degrees, as_tuple=True)
                        self.assertTrue(len(angles) == 3)
                        self.assertTrue(all([angle.shape == batch_shape for angle in angles]))
                        if degrees:
                            self.assertTrue(
                                all([torch.all(angle > -180) and torch.all(angle <= 180) for angle in angles])
                            )
                        else:
                            self.assertTrue(
                                all([torch.all(angle > -np.pi) and torch.all(angle <= np.pi) for angle in angles])
                            )
                        q1 = roma.euler_to_rotmat(convention, angles, degrees=degrees)
                        self.assertTrue(torch.all(roma.rotmat_geodesic_distance(q, q1) < 1e-6))

    def test_euler_backward(self):
        for intrinsics in (True, False):
            for convention in ["".join(permutation) for permutation in itertools.permutations("xyz")] + [
                "xyx",
                "xzx",
                "yxy",
                "yzy",
                "zxz",
                "zyz",
            ]:
                if intrinsics:
                    convention = convention.upper()
                    rotvec = torch.randn(3, requires_grad=True)
                    angles = roma.rotvec_to_euler("xyz", rotvec)
                    sum(angles).backward()

    def test_euler_tensor(self):
        r"""
        Test that Euler conversion methods support both list and tensor inputs.
        """
        batch_shape = (10, 34)
        dtype = torch.float64
        q = roma.random_unitquat(batch_shape, device=device, dtype=dtype)
        convention = "xyz"
        angles = roma.unitquat_to_euler(convention, q, as_tuple=True)
        angles_tensor = roma.unitquat_to_euler(convention, q)
        assert type(angles) is tuple
        assert type(angles_tensor) is torch.Tensor
        q1 = roma.euler_to_unitquat(convention, angles)
        q2 = roma.euler_to_unitquat(convention, angles_tensor)
        self.assertTrue(torch.all(roma.rotmat_geodesic_distance(q1, q2) < 1e-6))

    def test_euler_parameter(self):
        r"""
        Test that Euler conversion methods handle torch.nn.Parameter inputs like plain tensors.
        """
        dtype = torch.float64
        for convention, shape in [
            ("xyz", (3,)),
            ("XYZ", (3,)),
            ("xyz", (3, 3)),
            ("XYZ", (3, 3)),
            ("xyz", (4, 3)),
            ("XYZ", (4, 3)),
            ("x", (2, 1)),
            ("X", (2, 1)),
        ]:
            base = torch.randn(shape, device=device, dtype=dtype)
            tensor_in = base.clone().requires_grad_(True)
            param_in = torch.nn.Parameter(base.clone())

            q_tensor = roma.euler_to_unitquat(convention, tensor_in)
            q_param = roma.euler_to_unitquat(convention, param_in)
            self.assertEqual(q_param.shape, q_tensor.shape)
            self.assertTrue(torch.allclose(q_param, q_tensor))

            weights = torch.randn_like(q_tensor)
            (q_tensor * weights).sum().backward()
            (q_param * weights).sum().backward()
            self.assertTrue(torch.allclose(param_in.grad, tensor_in.grad))

        angles_3x3 = torch.randn((3, 3), device=device, dtype=dtype)
        param_3x3 = torch.nn.Parameter(angles_3x3.clone())
        self.assertTrue(torch.allclose(roma.euler_to_rotmat("XYZ", param_3x3), roma.euler_to_rotmat("XYZ", angles_3x3)))
        self.assertTrue(torch.allclose(roma.euler_to_rotvec("xyz", param_3x3), roma.euler_to_rotvec("xyz", angles_3x3)))


if __name__ == "__main__":
    unittest.main()
