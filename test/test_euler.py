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

    def _singular_unitquats(self, convention, dtype):
        r"""
        Unit quaternions whose second Euler angle in the given convention is at a singularity
        (0 or pi for proper Euler angles, -pi/2 or pi/2 for Tait-Bryan angles), along with random ones.
        """
        n = 20
        angles = (torch.rand((3, 3 * n), dtype=dtype, device=device) * 2 - 1) * np.pi
        if convention[0].lower() == convention[2].lower():
            angles[1, :n] = 0.0
            angles[1, n : 2 * n] = np.pi
        else:
            angles[1, :n] = -np.pi / 2
            angles[1, n : 2 * n] = np.pi / 2
        return roma.euler_to_unitquat(convention, angles.unbind(0))

    def test_euler_singularities(self):
        r"""
        At singularities, the third angle is set to 0 and the angles still describe the input rotation.
        """
        dtype = torch.float64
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
                with self.subTest(convention=convention):
                    q = self._singular_unitquats(convention, dtype)
                    angles = roma.unitquat_to_euler(convention, q, as_tuple=True)
                    self.assertTrue(all([torch.all(angle > -np.pi) and torch.all(angle <= np.pi) for angle in angles]))
                    self.assertTrue(torch.all(angles[2][: 2 * len(q) // 3] == 0))
                    q1 = roma.euler_to_unitquat(convention, angles)
                    self.assertTrue(torch.all(roma.unitquat_geodesic_distance(q, q1) < 1e-6))

    def test_euler_singularities_backward(self):
        r"""
        Gradients are finite at exact singularities.
        """
        dtype = torch.float64
        # The 24 rotations of the cube, as exact 0/1/-1 matrices.
        matrices = []
        for permutation in itertools.permutations(range(3)):
            for signs in itertools.product((1.0, -1.0), repeat=3):
                matrix = torch.diag(torch.tensor(signs, dtype=dtype, device=device))[list(permutation)]
                if torch.det(matrix) > 0:
                    matrices.append(matrix)
        matrices = torch.stack(matrices)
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
                with self.subTest(convention=convention):
                    rotmat = matrices.clone().requires_grad_(True)
                    roma.rotmat_to_euler(convention, rotmat).sum().backward()
                    self.assertTrue(torch.all(torch.isfinite(rotmat.grad)))
        # At the identity, the first angle of the 'zxz' convention is 2 * atan2(q_z, q_w).
        q = torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=dtype, device=device, requires_grad=True)
        roma.unitquat_to_euler("zxz", q)[0].backward()
        torch.testing.assert_close(q.grad, torch.tensor([0.0, 0.0, 2.0, 0.0], dtype=dtype, device=device))

    @unittest.skipIf(not torch.cuda.is_available(), "Device synchronizations are only detected on CUDA devices")
    def test_unitquat_to_euler_no_device_synchronization(self):
        r"""
        unitquat_to_euler does not synchronize the device with the host, singularities included.
        """
        dtype = torch.float32
        for convention in ("xyz", "ZYX", "xzx", "ZXZ"):
            with self.subTest(convention=convention):
                q = self._singular_unitquats(convention, dtype)
                torch.cuda.synchronize()
                torch.cuda.set_sync_debug_mode("error")
                try:
                    roma.unitquat_to_euler(convention, q)
                    roma.unitquat_to_euler(convention, q, degrees=True)
                finally:
                    torch.cuda.set_sync_debug_mode("default")


if __name__ == "__main__":
    unittest.main()
