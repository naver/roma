# RoMa
# Copyright (c) 2020 NAVER Corp.
# 3-Clause BSD License.
import torch
import roma
from roma.transforms import *
import unittest


class TestTransforms(unittest.TestCase):
    def test_linear_apply(self):
        batch_shape = (10,)
        dtype = torch.float64
        x = torch.randn(batch_shape + (3,), dtype=dtype)
        R = roma.random_rotmat(batch_shape, dtype=dtype)

        for transform in (Linear, Orthonormal, Rotation, RotationUnitQuat):
            if transform == RotationUnitQuat:
                T = transform(roma.rotmat_to_unitquat(R))
            else:
                T = transform(R)
            Tx = T.apply(x)
            Rx = T.linear_apply(x)
            self.assertTrue(torch.all(torch.isclose(Rx, torch.einsum("...ik, ...k -> ...i", R, x))))
            self.assertTrue(torch.all(torch.isclose(Rx, Tx)))

    def test_apply(self):
        dtype = torch.float64
        batch_shape = (10,)
        x = torch.randn(batch_shape + (3,), dtype=dtype)
        R = roma.random_rotmat(batch_shape, dtype=dtype)
        t = torch.randn(batch_shape + (3,), dtype=dtype)

        for transform in Affine, Isometry, Rigid, RigidUnitQuat:
            if transform == RigidUnitQuat:
                T = transform(roma.rotmat_to_unitquat(R), t)
            else:
                T = transform(R, t)
            Tx = T.apply(x)
            Rx = T.linear_apply(x)
            self.assertTrue(torch.all(torch.isclose(Rx, torch.einsum("...ik, ...k -> ...i", R, x))))
            self.assertTrue(torch.all(torch.isclose(Tx, Rx + t)))

    def test_composition(self):
        dtype = torch.float64
        batch_shape = (10, 5)
        x = torch.randn(batch_shape + (3,), dtype=dtype)
        R1 = roma.random_rotmat(batch_shape, dtype=dtype)
        t1 = torch.randn(batch_shape + (3,), dtype=dtype)
        R2 = roma.random_rotmat(batch_shape, dtype=dtype)
        t2 = torch.randn(batch_shape + (3,), dtype=dtype)

        # Linear transformations
        for transform in (Linear, Orthonormal, Rotation, RotationUnitQuat):
            if transform == RotationUnitQuat:
                T1 = transform(roma.rotmat_to_unitquat(R1))
                T2 = transform(roma.rotmat_to_unitquat(R2))
            else:
                T1 = transform(R1)
                T2 = transform(R2)
            T = T1 @ T2
            self.assertTrue(type(T) is type(T1))

            Tx = T.apply(x)
            Rx = T.linear_apply(x)

            Txbis = T1.apply(T2.apply(x))
            Rxbis = T1.linear_apply(T2.linear_apply(x))
            self.assertTrue(torch.all(torch.isclose(Txbis, Tx)))
            self.assertTrue(torch.all(torch.isclose(Rxbis, Rx)))

        # Affine transformations
        for transform in (Affine, Isometry, Rigid, RigidUnitQuat):
            if transform == RigidUnitQuat:
                T1 = transform(roma.rotmat_to_unitquat(R1), t1)
                T2 = transform(roma.rotmat_to_unitquat(R2), t2)
            else:
                T1 = transform(R1, t1)
                T2 = transform(R2, t2)
            T = T1 @ T2
            self.assertTrue(type(T) is type(T1))

            Tx = T.apply(x)
            Rx = T.linear_apply(x)

            Txbis = T1.apply(T2.apply(x))
            Rxbis = T1.linear_apply(T2.linear_apply(x))
            self.assertTrue(torch.all(torch.isclose(Txbis, Tx)))
            self.assertTrue(torch.all(torch.isclose(Rxbis, Rx)))

    def test_inverse(self):
        batch_shape = (10,)
        dtype = torch.float64
        R = roma.random_rotmat(batch_shape, dtype=dtype)
        t = torch.randn(batch_shape + (3,), dtype=dtype)

        Ridentity = torch.eye(3, dtype=dtype).reshape([1] * len(batch_shape) + [3, 3]).repeat(batch_shape + (1, 1))
        tidentity = torch.zeros(batch_shape + (3,), dtype=dtype)

        for transform in (Linear, Orthonormal, Rotation, RotationUnitQuat):
            if transform == RotationUnitQuat:
                T = transform(roma.rotmat_to_unitquat(R))
            else:
                T = transform(R)
            Tinv = T.inverse()
            identity1 = Tinv @ T
            identity2 = T @ Tinv

            if transform == RotationUnitQuat:
                self.assertTrue(torch.all(torch.isclose(roma.unitquat_to_rotmat(identity1.linear), Ridentity)))
                self.assertTrue(torch.all(torch.isclose(roma.unitquat_to_rotmat(identity2.linear), Ridentity)))
            else:
                self.assertTrue(torch.all(torch.isclose(identity1.linear, Ridentity)))
                self.assertTrue(torch.all(torch.isclose(identity2.linear, Ridentity)))

        for transform in (Affine, Isometry, Rigid, RigidUnitQuat):
            if transform == RigidUnitQuat:
                T = transform(roma.rotmat_to_unitquat(R), t)
            else:
                T = transform(R, t)
            Tinv = T.inverse()
            identity1 = Tinv @ T
            identity2 = T @ Tinv

            if transform == RigidUnitQuat:
                self.assertTrue(torch.all(torch.isclose(roma.unitquat_to_rotmat(identity1.linear), Ridentity)))
                self.assertTrue(torch.all(torch.isclose(roma.unitquat_to_rotmat(identity2.linear), Ridentity)))
            else:
                self.assertTrue(torch.all(torch.isclose(identity1.linear, Ridentity)))
                self.assertTrue(torch.all(torch.isclose(identity2.linear, Ridentity)))
            self.assertTrue(torch.all(torch.isclose(identity1.translation, tidentity)))
            self.assertTrue(torch.all(torch.isclose(identity2.translation, tidentity)))

    def test_affine_homogeneous_cast(self):
        batch_shape = (10,)
        for D in range(2, 5):
            for Type in (Affine, Isometry, Rigid):
                transformation = Type(torch.randn(batch_shape + (D, D)), torch.randn(batch_shape + (D,))).normalize()
                self.assertTrue(type(transformation) is Type)

                homogeneous = transformation.to_homogeneous()
                self.assertTrue(homogeneous.shape == batch_shape + (D + 1, D + 1))
                self.assertTrue(torch.all(homogeneous[..., :D, :D] == transformation.linear))
                self.assertTrue(torch.all(homogeneous[..., :D, D] == transformation.translation))
                self.assertTrue(torch.all(homogeneous[..., D, :D] == 0.0))
                self.assertTrue(torch.all(homogeneous[..., D, D] == 1))

                transformation2 = Type.from_homogeneous(homogeneous)
                self.assertTrue(type(transformation2) is Type)
                self.assertTrue(torch.all(transformation.linear == transformation2.linear))
                self.assertTrue(torch.all(transformation.translation == transformation2.translation))

    def test_unitquat_homogeneous_cast(self):
        batch_shape = (10,)
        D = 3
        dtype = torch.float64
        Type = RigidUnitQuat
        transformation = Type(
            torch.randn(batch_shape + (4,), dtype=dtype), torch.randn(batch_shape + (D,), dtype=dtype)
        ).normalize()
        self.assertTrue(type(transformation) is Type)

        homogeneous = transformation.to_homogeneous()
        self.assertTrue(homogeneous.shape == batch_shape + (D + 1, D + 1))
        self.assertTrue(roma.is_rotation_matrix(homogeneous[..., :D, :D]))
        self.assertTrue(
            torch.all(
                roma.unitquat_geodesic_distance(
                    roma.rotmat_to_unitquat(homogeneous[..., :D, :D]), transformation.linear
                )
                < 1e-6
            )
        )
        self.assertTrue(torch.all(homogeneous[..., :D, D] == transformation.translation))
        self.assertTrue(torch.all(homogeneous[..., D, :D] == 0.0))
        self.assertTrue(torch.all(homogeneous[..., D, D] == 1))

        transformation2 = Type.from_homogeneous(homogeneous)
        self.assertTrue(type(transformation2) is Type)
        self.assertTrue(
            torch.all(roma.unitquat_geodesic_distance(transformation.linear, transformation2.linear) < 1e-6)
        )
        self.assertTrue(torch.all(transformation.translation == transformation2.translation))

        # Re-use of an existing buffer
        homogeneous_bis = transformation.to_homogeneous(homogeneous)
        self.assertTrue(homogeneous_bis is homogeneous)
        # A buffer of the wrong shape should be rejected
        wrong_shape_buffer = torch.zeros(batch_shape + (D, D), dtype=dtype)
        self.assertRaises(AssertionError, lambda: transformation.to_homogeneous(wrong_shape_buffer))

    def test_unitquat_homogeneous_vmap(self):
        q = roma.random_unitquat(5, dtype=torch.float64)
        t = torch.randn((5, 3), dtype=torch.float64)

        def function(q, t):
            return RigidUnitQuat(q, t).to_homogeneous()

        for in_dims in ((0, 0), (0, None), (None, 0)):
            with self.subTest(in_dims=in_dims):
                args = [x if dim == 0 else x[0] for x, dim in zip((q, t), in_dims)]
                actual = torch.vmap(function, in_dims=in_dims)(*args)
                expected = function(*[x if dim == 0 else x.expand((5,) + x.shape) for x, dim in zip(args, in_dims)])
                torch.testing.assert_close(actual, expected)

    def test_orthonormalization(self):
        batch_shape = (10, 4)
        D = 5
        dtype = torch.float64

        for _ in range(10):
            raw = torch.randn(batch_shape + (D, D), dtype=dtype)

            ortho1 = Orthonormal(raw).normalize()
            ortho2 = ortho1.normalize()

            self.assertTrue(roma.is_orthonormal_matrix(ortho1.linear))
            self.assertTrue(roma.is_orthonormal_matrix(ortho2.linear))
            self.assertTrue(torch.all(torch.isclose(ortho1.linear, ortho2.linear)))

            translation = torch.randn(batch_shape + (D,), dtype=dtype)
            iso = Isometry(raw, translation).normalize()
            self.assertTrue(torch.all(torch.isclose(iso.linear, ortho1.linear)))
            self.assertTrue(torch.all(torch.isclose(iso.translation, translation)))

    def test_rotation(self):
        batch_shape = (10, 4)
        D = 5
        dtype = torch.float64

        for _ in range(10):
            raw = torch.randn(batch_shape + (D, D), dtype=dtype)
            translation = torch.randn(batch_shape + (D,), dtype=dtype)

            rot1 = Rotation(raw).normalize()
            rot2 = rot1.normalize()

            self.assertTrue(roma.is_rotation_matrix(rot1.linear))
            self.assertTrue(roma.is_rotation_matrix(rot2.linear))
            self.assertTrue(torch.all(torch.isclose(rot1.linear, rot2.linear)))

            rigid = Rigid(raw, translation).normalize()
            self.assertTrue(torch.all(torch.isclose(rigid.linear, rot1.linear)))
            self.assertTrue(torch.all(torch.isclose(rigid.translation, translation)))

    def test_rotation_unit_quat(self):
        batch_shape = (10, 4)
        D = 3
        dtype = torch.float64

        for _ in range(10):
            raw = torch.randn(batch_shape + (D, D), dtype=dtype)
            translation = torch.randn(batch_shape + (D,), dtype=dtype)

            rot1 = Rotation(raw).normalize()
            quat = RotationUnitQuat(roma.rotmat_to_unitquat(rot1.linear))
            quat1 = quat.normalize()
            self.assertTrue(torch.all(torch.isclose(roma.unitquat_to_rotmat(quat1.linear), rot1.linear)))
            self.assertTrue(torch.all(torch.isclose(quat1.linear, quat.linear)))

            rigidq = RigidUnitQuat(roma.rotmat_to_unitquat(rot1.linear), translation)
            rigidq1 = rigidq.normalize()
            self.assertTrue(torch.all(torch.isclose(roma.unitquat_to_rotmat(rigidq1.linear), rot1.linear)))
            self.assertTrue(torch.all(torch.isclose(rigidq1.translation, translation)))
            self.assertTrue(torch.all(torch.isclose(rigidq.linear, rigidq1.linear)))

    def test_affine_different_dims(self):
        r"""
        Tests with various input and output spatial dimensions.
        """
        batch_shape = (10, 4)
        dtype = torch.float64

        for C in range(2, 5):
            for D in range(2, 5):
                linear = torch.randn(batch_shape + (C, D), dtype=dtype)
                translation = torch.randn(batch_shape + (C,), dtype=dtype)
                L = roma.Linear(linear)
                x = torch.randn(batch_shape + (D,), dtype=dtype)
                T = roma.Affine(linear, translation)
                Tx = T.apply(x)
                self.assertTrue(Tx.shape == batch_shape + (C,))
                self.assertTrue(torch.all(torch.isclose(T.linear_apply(x), L.apply(x))))
                self.assertTrue(torch.all(torch.isclose(Tx, L.apply(x) + translation)))
                homogeneous = T.to_homogeneous()
                homogeneous2 = roma.Affine.from_homogeneous(homogeneous).to_homogeneous()
                self.assertTrue(homogeneous.shape == batch_shape + (C + 1, D + 1))
                self.assertTrue(torch.all(torch.isclose(homogeneous, homogeneous2)))
                if C != D:
                    self.assertRaises(AssertionError, lambda: roma.Orthonormal(linear))
                    self.assertRaises(AssertionError, lambda: roma.Rotation(linear))
                    self.assertRaises(AssertionError, lambda: roma.Isometry(linear, translation))
                    self.assertRaises(AssertionError, lambda: roma.Rigid(linear, translation))

    def test_rigid_conversions(self):
        batch_shape = (2, 3, 6)
        dtype = torch.float64
        rigid = roma.Rigid(roma.random_rotmat(batch_shape, dtype=dtype), torch.zeros(batch_shape + (3,), dtype=dtype))
        rigidunitquat = rigid.to_rigidunitquat()
        rigid2 = rigidunitquat.to_rigid()

        self.assertTrue(torch.all(torch.isclose(rigid.linear, rigid2.linear)))
        self.assertTrue(torch.all(torch.isclose(rigid.translation, rigid2.translation)))

        x = torch.randn(batch_shape + (3,), dtype=dtype)
        x1 = rigid.apply(x)
        x2 = rigidunitquat.apply(x)
        self.assertTrue(torch.all(torch.isclose(x1, x2)))

    def test_translation_only(self):
        batch_shape = (2, 3, 6)
        D = 3
        dtype = torch.float64

        # Translation-only transformation
        translation = torch.randn(batch_shape + (D,), dtype=dtype)
        identity = torch.eye(D, dtype=dtype)[tuple([None] * len(batch_shape))].repeat(batch_shape + (1, 1))
        T = roma.Rigid(identity, translation)
        T1 = roma.Rigid(None, translation)
        delta = T1 @ T.inverse()
        self.assertTrue(delta.linear.shape == T.linear.shape)
        self.assertTrue(delta.translation.shape == T.translation.shape)
        epsilon = 1e-7
        self.assertTrue(torch.all(torch.abs(delta.translation) < epsilon))
        self.assertTrue(torch.all(torch.isclose(T.linear, T1.linear)))

    def test_identity(self):
        D = 4
        batch_shape = (3, 5)
        dtype = torch.float64
        identity_transform = roma.Rigid.identity(D, batch_shape=batch_shape)
        self.assertTrue(torch.all(identity_transform.translation == torch.zeros((3, 5, D), dtype=dtype)))
        self.assertTrue(torch.all(identity_transform.linear == torch.eye(D)[None, None].repeat(3, 5, 1, 1)))

        identity_transform2 = roma.Rigid.identity_like(identity_transform)
        self.assertTrue(torch.all(identity_transform2.translation == torch.zeros((3, 5, D), dtype=dtype)))
        self.assertTrue(torch.all(identity_transform2.linear == torch.eye(4)[None, None].repeat(3, 5, 1, 1)))

        # Test with no batch dimension
        identity_transform3 = roma.Rigid.identity(D)
        self.assertTrue(torch.all(identity_transform3.translation == torch.zeros((D,), dtype=dtype)))
        self.assertTrue(torch.all(identity_transform3.linear == torch.eye(D, dtype=dtype)))

        identity_transform4 = roma.Rigid.identity_like(identity_transform3)
        self.assertTrue(torch.all(identity_transform4.translation == torch.zeros((D,), dtype=dtype)))
        self.assertTrue(torch.all(identity_transform4.linear == torch.eye(D, dtype=dtype)))

    def test_rectangular_affine_default_translation(self):
        # Translation belongs to the codomain, including projection and embedding.
        for batch_shape in ((), (2,), (2, 3)):
            for output_dim, input_dim in ((2, 3), (3, 2)):
                shape = batch_shape + (output_dim, input_dim)
                linear = torch.arange(torch.tensor(shape).prod(), dtype=torch.float64).reshape(shape)
                transform = Affine(linear, None)
                self.assertEqual(transform.translation.shape, batch_shape + (output_dim,))
                points = torch.arange(input_dim, dtype=torch.float64).expand(batch_shape + (input_dim,))
                expected = (linear @ points[..., None]).squeeze(-1)
                self.assertTrue(torch.equal(transform.apply(points), expected))
                homogeneous = transform.to_homogeneous()
                self.assertEqual(homogeneous.shape, batch_shape + (output_dim + 1, input_dim + 1))
                extended = torch.cat((points, torch.ones(batch_shape + (1,), dtype=torch.float64)), -1)
                result = (homogeneous @ extended[..., None]).squeeze(-1)
                self.assertTrue(torch.equal(result[..., :-1], expected))
                self.assertTrue(torch.equal(result[..., -1], torch.ones(batch_shape, dtype=torch.float64)))

    def test_linear_only(self):
        batch_shape = (2, 3, 6)
        D = 3
        dtype = torch.float64
        # rotation-only transformation
        null_translation = torch.zeros(batch_shape + (D,), dtype=dtype)
        R = roma.random_rotmat(batch_shape, dtype=dtype)
        T = roma.Rigid(R, null_translation)
        T1 = roma.Rigid(R, None)
        delta = T1 @ T.inverse()
        self.assertTrue(delta.linear.shape == T.linear.shape)
        self.assertTrue(delta.translation.shape == T.translation.shape)
        epsilon = 1e-7
        self.assertTrue(torch.all(torch.abs(delta.translation) < epsilon))
        self.assertTrue(torch.all(torch.isclose(T.linear, T1.linear)))

    def test_squeezing(self):
        batch_shape = (2, 3, 6)
        D = 3
        dtype = torch.float64
        # rotation-only transformation
        t = torch.randn(batch_shape + (D,), dtype=dtype)
        R = roma.random_rotmat(batch_shape, dtype=dtype)
        T = roma.Rigid(R, t)
        unsqueezed = T[None]
        squeezed = unsqueezed.squeeze(dim=0)
        self.assertTrue(torch.all(T.linear == squeezed.linear))
        self.assertTrue(torch.all(T.translation == squeezed.translation))

    def test_batch_shape_broadcasting(self):
        dtype = torch.float64
        # Batch shapes of the linear and translation parts should be broadcastable, without introducing new dimensions.
        for linear_batch_shape, translation_batch_shape in [
            ((2, 1), (1,)),
            ((2,), (1, 2)),
            ((2, 1), (3, 2)),
            ((), (2,)),
        ]:
            R = roma.random_rotmat(linear_batch_shape, dtype=dtype)
            q = roma.random_unitquat(linear_batch_shape, dtype=dtype)
            t = torch.randn(translation_batch_shape + (3,), dtype=dtype)
            for Type in (Affine, Isometry, Rigid):
                with self.assertRaisesRegex(AssertionError, "broadcastable"):
                    Type(R, t)
            with self.assertRaisesRegex(AssertionError, "broadcastable"):
                RigidUnitQuat(q, t)

        x = torch.randn((2, 3, 3), dtype=dtype)
        for linear_batch_shape, translation_batch_shape in [((2, 1), (1, 3)), ((1, 3), (2, 3)), ((2, 3), (2, 1))]:
            for Type in (Affine, Isometry, Rigid, RigidUnitQuat):
                if Type == RigidUnitQuat:
                    linear = roma.random_unitquat(linear_batch_shape, dtype=dtype)
                else:
                    linear = roma.random_rotmat(linear_batch_shape, dtype=dtype)
                T = Type(linear, torch.randn(translation_batch_shape + (3,), dtype=dtype))
                self.assertEqual(T.batch_shape, (2, 3))
                expanded = Type(*T._expanded_tuple())
                self.assertEqual(expanded.linear.shape, (2, 3, 4) if Type == RigidUnitQuat else (2, 3, 3, 3))
                self.assertEqual(expanded.translation.shape, (2, 3, 3))
                Tx = T.apply(x)
                self.assertTrue(torch.allclose(Tx, expanded.apply(x)))
                self.assertEqual(len(T), 2)
                # Homogeneous coordinates
                homogeneous = T.to_homogeneous()
                self.assertEqual(homogeneous.shape, (2, 3, 4, 4))
                self.assertTrue(torch.allclose(homogeneous, expanded.to_homogeneous()))
                self.assertTrue(torch.allclose(Type.from_homogeneous(homogeneous).apply(x), Tx))
                # Indexing
                self.assertTrue(torch.allclose(T[1].apply(x[1]), Tx[1]))
                self.assertTrue(torch.allclose(T[:, 2].apply(x[:, 2]), Tx[:, 2]))
                self.assertTrue(torch.allclose(T[1, 2:].apply(x[1, 2:]), Tx[1, 2:]))
                # Squeezing
                self.assertTrue(torch.allclose(T[None].squeeze(0).apply(x), Tx))
                self.assertRaises(AssertionError, lambda: T.squeeze(0))
                # Inverse and composition
                self.assertEqual(T.inverse().batch_shape, (2, 3))
                self.assertTrue(torch.allclose(T.inverse().apply(Tx), x))
                self.assertTrue(torch.allclose((T @ T).apply(x), T.apply(Tx)))
                if Type in (Isometry, Rigid):
                    identity = Type.identity_like(T)
                    self.assertEqual(identity.linear.shape, (2, 3, 3, 3))
                    self.assertEqual(identity.translation.shape, (2, 3, 3))

        T = Rigid(roma.random_rotmat(dtype=dtype), torch.randn(3, dtype=dtype))
        self.assertRaises(TypeError, lambda: len(T))
