# RoMa
# Copyright (c) 2020 NAVER Corp.
# 3-Clause BSD License.
import unittest
import torch
import numpy as np
import roma
import roma.internal
from test.utils import is_close, torch_version


class TestUtils(unittest.TestCase):
    def test_slerp_long_arc_near_antipodal(self):
        # The interpolation arc between nearly antipodal quaternions is intrinsically ill-conditioned:
        # a perturbation of the inputs of magnitude eps perturbs the arc by eps / sin(omega), omega ~ delta / 2.
        axis = torch.nn.functional.normalize(torch.tensor([1.0, -2.0, 3.0], dtype=torch.float64), dim=-1)
        steps = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0], dtype=torch.float64)
        # Generic rotation applied to both inputs (left invariance), to avoid testing a particular configuration only.
        q = roma.random_unitquat(dtype=torch.float64)
        for delta in (1e-3, 1e-4, 1e-6):
            with self.subTest(delta=delta):
                angle = torch.tensor([2 * np.pi - delta], dtype=torch.float64)
                q0 = torch.tensor([[0.0, 0.0, 0.0, 1.0]], dtype=torch.float64)
                q1 = torch.cat((torch.sin(angle[:, None] / 2) * axis, torch.cos(angle[:, None] / 2)), dim=-1)
                interpolated_angles = steps[:, None, None] * angle[None, :, None]
                expected = torch.cat(
                    (torch.sin(interpolated_angles / 2) * axis, torch.cos(interpolated_angles / 2)), dim=-1
                )
                atol = 10 * torch.finfo(torch.float64).eps / delta
                actual = roma.unitquat_slerp(q0, q1, steps, shortest_arc=False)
                torch.testing.assert_close(actual, expected, atol=atol, rtol=0.0)
                actual = roma.unitquat_slerp(
                    roma.quat_product(q[None], q0), roma.quat_product(q[None], q1), steps, shortest_arc=False
                )
                expected = roma.quat_product(q.expand(expected.shape), expected)
                torch.testing.assert_close(actual, expected, atol=atol, rtol=0.0)

    def test_flatten(self):
        for dtype in (torch.float32, torch.float64):
            x = torch.randn((32, 24, 3, 4), dtype=dtype)
            xflat, batch_shape = roma.internal.flatten_batch_dims(x, end_dim=-3)
            self.assertEqual(batch_shape, (32, 24))
            self.assertTrue(xflat.shape == (32 * 24, 3, 4))
            xbis = roma.internal.unflatten_batch_dims(xflat, batch_shape)
            self.assertTrue(torch.all(xbis == x))

    def test_rotmat_geodesic_distance(self):
        batch_size = 100
        for dtype in (torch.float32, torch.float64):
            axis = torch.nn.functional.normalize(torch.randn((batch_size, 3), dtype=dtype), dim=-1)
            alpha = (np.pi - 1e-5) * 2 * (torch.rand(batch_size, dtype=dtype) - 0.5)
            x = alpha[:, None] * axis
            R = roma.rotvec_to_rotmat(x)

            cosine = roma.rotmat_cosine_angle(R)
            self.assertTrue(is_close(cosine, torch.cos(alpha)))

            I = torch.eye(3, dtype=dtype)
            M = roma.random_rotmat(batch_size, dtype=dtype)

            geo_dist = roma.rotmat_geodesic_distance(R, I[None, :, :])
            self.assertTrue(is_close(torch.abs(alpha), geo_dist))

            # Left-invariance of the metric
            geo_dist_bis = roma.rotmat_geodesic_distance(M @ R, M @ I[None, :, :])
            self.assertTrue(is_close(geo_dist_bis, geo_dist))

            # Right-invariance of the metric
            geo_dist_ter = roma.rotmat_geodesic_distance(R @ M, I[None, :, :] @ M)
            self.assertTrue(is_close(geo_dist_ter, geo_dist))

            geo_dist_naive = roma.rotmat_geodesic_distance_naive(M @ R, M @ I[None, :, :])
            self.assertTrue(is_close(torch.abs(alpha), geo_dist_naive))

    def test_other_geodesic_distance(self):
        batch_size = 100
        for dtype in (torch.float32, torch.float64):
            q1 = roma.random_unitquat(batch_size, dtype=dtype)
            q2 = roma.random_unitquat(batch_size, dtype=dtype)
            alpha_q = roma.unitquat_geodesic_distance(q1, q2)
            # Ensure consistency between functions
            R1 = roma.unitquat_to_rotmat(q1)
            R2 = roma.unitquat_to_rotmat(q2)
            alpha_R = roma.rotmat_geodesic_distance(R1, R2)
            self.assertTrue(is_close(alpha_q, alpha_R))
            rotvec1 = roma.unitquat_to_rotvec(q1)
            rotvec2 = roma.unitquat_to_rotvec(q2)
            alpha_rotvec = roma.rotvec_geodesic_distance(rotvec1, rotvec2)
            self.assertTrue(is_close(alpha_rotvec, alpha_q))

    def test_identity_quat(self):
        q = roma.identity_quat()
        self.assertTrue(q.shape == (4,))
        self.assertTrue(is_close(q, roma.quat_inverse(q)))

        q = roma.identity_quat(5)
        self.assertTrue(q.shape == (5, 4))
        self.assertTrue(is_close(q, roma.quat_inverse(q)))

        q = roma.identity_quat((3, 2))
        self.assertTrue(q.shape == (3, 2, 4))
        self.assertTrue(is_close(q, roma.quat_inverse(q)))

    def test_random_unitquat(self):
        q = roma.random_unitquat((3, 5))
        self.assertTrue(q.shape == (3, 5, 4))

        batch_size = 100000
        repetitions = 10
        torch.manual_seed(565441)
        for _ in range(10):
            for dtype in (torch.float32, torch.float64):
                # Sample multiple times a batch of random quaternions
                q = torch.cat([roma.random_unitquat(batch_size, dtype=dtype) for _ in range(repetitions)], dim=0)
                size = repetitions * batch_size
                self.assertTrue(q.shape == (size, 4))

                # Ensure that the generated quaternions are of unit norm
                self.assertTrue(torch.all(torch.abs(torch.norm(q, dim=-1) - 1.0) < 1e-6))

                # If the distribution is uniform, the mean quaternion should be close to 0
                # (we use a constant random seed for this test, otherwise it could fail in some unlikely cases).
                mean = torch.mean(q, dim=0)
                self.assertTrue(torch.norm(mean) < 10.0 / np.sqrt(size))

                # There should be approximately as many quaternions on both sides of a random hyperplane going through 0.
                for _ in range(5):
                    axis = torch.randn((size, 4), dtype=dtype)
                    axis /= torch.norm(axis, dim=-1, keepdim=True)
                    count_difference = torch.sum(torch.sign(torch.sum(axis * q, dim=-1)))
                    self.assertTrue(torch.abs(count_difference) < 10.0 * np.sqrt(size))

    def test_quaternion_product_broadcast(self):
        # Compare against independent scalar Hamilton-product equations.
        for pshape, qshape in (((), (2,)), ((2,), ()), ((2, 1), (3,)), ((1,), (2, 3))):
            p = torch.randn(pshape + (4,), dtype=torch.float64, requires_grad=True)
            q = torch.randn(qshape + (4,), dtype=torch.float64, requires_grad=True)
            pb, qb = torch.broadcast_tensors(p, q)
            px, py, pz, pw = pb.unbind(-1)
            qx, qy, qz, qw = qb.unbind(-1)
            expected = torch.stack(
                (
                    pw * qx + px * qw + py * qz - pz * qy,
                    pw * qy - px * qz + py * qw + pz * qx,
                    pw * qz + px * qy - py * qx + pz * qw,
                    pw * qw - px * qx - py * qy - pz * qz,
                ),
                dim=-1,
            )
            actual = roma.quat_product(p, q)
            self.assertTrue(torch.allclose(actual, expected))
            self.assertTrue(torch.autograd.gradcheck(roma.quat_product, (p, q)))

    def test_quaternion_action_broadcast(self):
        q = roma.rotvec_to_unitquat(torch.tensor([0.3, -0.2, 0.7], dtype=torch.float64))
        v = torch.arange(18, dtype=torch.float64).reshape(2, 3, 3)
        expected = v @ roma.unitquat_to_rotmat(q).T
        self.assertTrue(torch.allclose(roma.quat_action(q, v), expected))
        self.assertTrue(torch.allclose(roma.RotationUnitQuat(q).apply(v), expected))

    def test_quat_action_gradient(self):
        q = roma.random_unitquat(dtype=torch.float64).requires_grad_()
        v = torch.randn(2, 3, dtype=torch.float64, requires_grad=True)
        pure = torch.nn.functional.pad(v, (0, 1))
        expected = roma.quat_product(q, roma.quat_product(pure, roma.quat_conjugation(q)))[..., :3]
        actual = roma.quat_action(q, v, is_normalized=True)
        grad = torch.randn_like(v)
        for a, b in zip(torch.autograd.grad(actual, (q, v), grad), torch.autograd.grad(expected, (q, v), grad)):
            torch.testing.assert_close(a, b)

    def test_unitquat(self):
        batch_size = 100
        for dtype in (torch.float32, torch.float64):
            q = roma.random_unitquat(batch_size, dtype=dtype)
            # Ensure that conjugation of a unit quaternion equates to its inverse.
            iq = roma.quat_conjugation(q)
            q_id = roma.rotvec_to_unitquat(torch.zeros(1, 3))
            self.assertTrue(is_close(q_id, roma.quat_product(q, iq)))
            self.assertTrue(is_close(q_id, roma.quat_product(iq, q)))

    def test_quat(self):
        batch_size = 100
        for dtype in (torch.float32, torch.float64):
            q = roma.random_unitquat(batch_size, dtype=dtype)
            # Test quaternion inverse (hoping for non zero quaternions during the test).
            iq = roma.quat_inverse(q)
            q_id = roma.rotvec_to_unitquat(torch.zeros(1, 3))
            self.assertTrue(is_close(q_id, roma.quat_product(q, iq)))
            self.assertTrue(is_close(q_id, roma.quat_product(iq, q)))
            nq = roma.quat_normalize(q)
            self.assertTrue(is_close(torch.linalg.norm(nq, dim=-1), torch.ones(batch_size, dtype=dtype)))

    def test_quat_action(self):
        batch_size = 100
        for dtype in (torch.float32, torch.float64):
            q = torch.randn(batch_size, 4)
            v = torch.randn(batch_size, 3)
            vrot0 = roma.quat_action(q, v)

            # Check that results are consistent with respect to quaternion normalization
            q_normalized = q / torch.norm(q, dim=-1, keepdim=True)
            vrot1 = roma.quat_action(q_normalized, v, is_normalized=True)
            vrot2 = roma.quat_action(q_normalized, v, is_normalized=False)

            self.assertTrue(is_close(vrot0, vrot1))
            self.assertTrue(is_close(vrot1, vrot2))

            # Check that results are consistent with rotation using a rotation matrix
            R = roma.unitquat_to_rotmat(q_normalized)
            vrotR = torch.einsum("bik, bk -> bi", R, v)
            self.assertTrue(is_close(vrot1, vrotR))

    def test_slerp(self):
        for dtype in (torch.float32, torch.float64):
            for batch_shape in [(100,), (24, 32), (3, 4, 7)]:
                # Identity
                x0 = torch.zeros(1, 3, dtype=dtype)
                # 'Small' rotation vector
                axis = torch.nn.functional.normalize(torch.randn(batch_shape + (3,), dtype=dtype), dim=-1)
                alpha = (np.pi - 1e-10) * 2 * (torch.rand(batch_shape, dtype=dtype) - 0.5)
                x1 = alpha[..., None] * axis

                # Rotvec slerp
                steps = torch.linspace(0, 1, 11, dtype=dtype)
                x_true = steps.reshape(-1, *([1] * (len(batch_shape) + 1))) * x1.unsqueeze(0)
                x_pred = roma.rotvec_slerp(x0.expand(batch_shape + (3,)), x1, steps)
                self.assertTrue(is_close(x_true, x_pred))

                # Check left invariance of unit quat slerp
                q0 = roma.random_unitquat(batch_shape, dtype=dtype)
                q1 = roma.random_unitquat(batch_shape, dtype=dtype)
                q = roma.random_unitquat(batch_shape, dtype=dtype)
                iq = roma.quat_conjugation(q)
                slerp1 = roma.unitquat_slerp(q0, q1, steps)
                slerp2 = roma.quat_product(
                    iq.expand(len(steps), *batch_shape, 4),
                    roma.unitquat_slerp(roma.quat_product(q, q0), roma.quat_product(q, q1), steps),
                )
                self.assertTrue(is_close(slerp1, slerp2))

                # Check consistency between rotmat_slerp and unitquat_slerp
                R0 = roma.unitquat_to_rotmat(q0)
                R1 = roma.unitquat_to_rotmat(q1)
                R_slerp = roma.rotmat_slerp(R0, R1, steps)
                self.assertTrue(is_close(roma.unitquat_to_rotmat(slerp1), R_slerp))

                # Check that the first and last element of quaternion slerp are consistent with the inputs
                q = roma.unitquat_slerp(q0, q1, steps, shortest_arc=False)
                self.assertTrue(is_close(q[0], q0))
                self.assertTrue(is_close(q[-1], q1))

                # Similar test when shortest_arc==True
                q = roma.unitquat_slerp(q0, q1, steps, shortest_arc=True)
                self.assertTrue(is_close(q[0], q0))
                self.assertTrue(torch.all(roma.unitquat_geodesic_distance(q[-1], q1) < 1e-5))

    def test_unitquat_slerp(self):
        # Test of slerp on a specific example,
        # where enforcing -- or not -- interpolation along the shortest arc give different results.
        q0 = torch.as_tensor([1, 0, 0, 0], dtype=torch.float)
        q1 = -torch.as_tensor([1, 1, 0, 0], dtype=torch.float)
        q1 /= torch.norm(q1, keepdim=True)
        steps = torch.linspace(0, 1.0, 3)

        q05 = q0 + q1
        q05 /= torch.norm(q05, keepdim=True)
        q = roma.utils.unitquat_slerp(q0, q1, steps, shortest_arc=False)
        self.assertTrue(is_close(q, torch.stack((q0, q05, q1))))

        # Interpolation along the shortest arc
        q05m = q0 - q1
        q05m /= torch.norm(q05m, keepdim=True)
        q = roma.utils.unitquat_slerp(q0, q1, steps, shortest_arc=True)
        self.assertTrue(is_close(q, torch.stack((q0, q05m, -q1))))

    def test_unitquat_slerp_shapes(self):
        for batch_shape in [(3,), (10, 20), (3, 14, 7)]:
            for steps_shape in [(6,), (4, 2), (3, 2, 1)]:
                for shortest_arc in (True, False):
                    q0 = roma.random_unitquat(batch_shape)
                    q1 = roma.random_unitquat(batch_shape)
                    steps = torch.rand(steps_shape)
                    q = roma.unitquat_slerp(q0, q1, steps=steps, shortest_arc=shortest_arc)
                    self.assertTrue(q.shape == steps_shape + batch_shape + (4,))
                    self.assertTrue(is_close(torch.linalg.norm(q, dim=-1), torch.ones(steps_shape + batch_shape)))

    def test_unitquat_slerp_fast_deprecated(self):
        q0 = roma.random_unitquat(5)
        q1 = roma.random_unitquat(5)
        steps = torch.rand(3)
        with self.assertWarns(DeprecationWarning):
            q = roma.unitquat_slerp_fast(q0, q1, steps)
        torch.testing.assert_close(q, roma.unitquat_slerp(q0, q1, steps))

    def test_unitquat_slerp_derivatives_degenerate(self):
        # First and second order derivatives of unitquat_slerp should remain finite
        # for identical, nearby, and antipodal (with shortest_arc=True) quaternions.
        # Pitfall: a naive implementation evaluates acos (or a norm) at a singular point,
        # whose infinite derivative produces NaN gradients even when the result is discarded by a mask.
        # q0 is chosen such that its squared norm is exactly 1 in floating-point arithmetic.
        q0 = torch.tensor([0.5, -0.5, 0.5, 0.5], dtype=torch.float64)
        axis = torch.nn.functional.normalize(torch.tensor([1.0, -2.0, 3.0], dtype=torch.float64), dim=-1)
        q_nearby = roma.quat_product(q0, roma.rotvec_to_unitquat(1e-4 * axis))
        steps = torch.tensor([0.0, 0.3, 1.0], dtype=torch.float64)
        for dtype in (torch.float32, torch.float64):
            for name, q1 in (("identical", q0), ("nearby", q_nearby), ("antipodal", -q0)):
                with self.subTest(dtype=dtype, case=name):
                    inputs = [x.to(dtype).clone().requires_grad_(True) for x in (q0, q1, steps)]
                    q = roma.unitquat_slerp(*inputs, shortest_arc=True)
                    self.assertTrue(torch.all(torch.isfinite(q)))
                    first = torch.autograd.grad(q.sum(), inputs, create_graph=True)
                    for grad in first:
                        self.assertTrue(torch.all(torch.isfinite(grad)), "non-finite first derivative")
                    second = torch.autograd.grad(sum(grad.square().sum() for grad in first), inputs, allow_unused=True)
                    for grad in second:
                        self.assertTrue(grad is None or torch.all(torch.isfinite(grad)), "non-finite second derivative")

    def test_unitquat_slerp_gradcheck(self):
        # Analytical first and second order derivatives of unitquat_slerp should match numerical ones,
        # for small angles (including a null one) as well as large ones.
        # Note: finite differences perturb the inputs off the unit sphere, so that |cos(omega)| may slightly exceed 1.
        q0 = torch.tensor([0.5, -0.5, 0.5, 0.5], dtype=torch.float64)
        axis = torch.nn.functional.normalize(torch.tensor([1.0, -2.0, 3.0], dtype=torch.float64), dim=-1)
        # Including extrapolation steps.
        steps = torch.tensor([-0.5, 0.0, 0.3, 1.0, 1.7], dtype=torch.float64)
        for angle in (0.0, 1e-4, 1e-2, 1.0, 3.0):
            with self.subTest(angle=angle):
                q1 = roma.quat_product(q0, roma.rotvec_to_unitquat(angle * axis))
                inputs = tuple(x.clone().requires_grad_(True) for x in (q0, q1, steps))

                def func(q0, q1, steps):
                    return roma.unitquat_slerp(q0, q1, steps, shortest_arc=True)

                self.assertTrue(torch.autograd.gradcheck(func, inputs))
                self.assertTrue(torch.autograd.gradgradcheck(func, inputs))

    def test_unitquat_slerp_extrapolation_nearby(self):
        # A small angle between the inputs does not remain small when extrapolating far away from them:
        # an angle too small to distinguish linear from spherical interpolation is extrapolated here to about 1 radian.
        for dtype, half_angle, large_step in ((torch.float32, 1e-4, 1e4), (torch.float64, 1e-8, 1e8)):
            steps = torch.tensor([-large_step, -0.5, 0.0, 0.3, 1.0, 1.7, large_step], dtype=dtype)
            q0 = torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=dtype)
            angle = torch.tensor(half_angle, dtype=dtype)
            for axis in ((1.0, 0.0, 0.0), (1.0, 2.0, 3.0)):
                unit_axis = torch.nn.functional.normalize(torch.tensor(axis, dtype=dtype), dim=-1)
                q1 = torch.cat((angle.sin() * unit_axis, angle.cos()[None]))
                # Reference computed in double precision from the angle and axis actually represented by q1.
                xyz, w = q1[:3].double(), q1[3].double()
                angles = steps.double()[:, None] * torch.atan2(xyz.norm(), w)
                expected = torch.cat((angles.sin() * xyz / xyz.norm(), angles.cos()), dim=-1).to(dtype)

                # Left multiplication by the unit quaternion (0, 0, 1, 0) is a signed permutation of the coordinates.
                # It provides a second, non-identity configuration without introducing rounding errors in the inputs.
                def rotate(q):
                    return torch.stack((-q[..., 1], q[..., 0], q[..., 3], -q[..., 2]), dim=-1)

                atol = 8 * torch.finfo(dtype).eps
                for shortest_arc in (True, False):
                    with self.subTest(dtype=dtype, axis=axis, shortest_arc=shortest_arc):
                        actual = roma.unitquat_slerp(q0, q1, steps, shortest_arc=shortest_arc)
                        torch.testing.assert_close(actual, expected, atol=atol, rtol=0.0)
                        actual = roma.unitquat_slerp(rotate(q0), rotate(q1), steps, shortest_arc=shortest_arc)
                        torch.testing.assert_close(actual, rotate(expected), atol=atol, rtol=0.0)

    def test_unitquat_slerp_extrapolation_generic(self):
        # Extrapolation from nearby single precision quaternions in generic configurations (random orientation and axis),
        # compared with a double precision reference q0 * exp(s * log(q0^-1 * q1)) computed from the same inputs.
        batch_size = 100
        q0 = roma.random_unitquat(batch_size, dtype=torch.float64)
        axis = torch.nn.functional.normalize(torch.randn(batch_size, 3, dtype=torch.float64), dim=-1)
        # Angle between quaternions of 1e-4, below the linear interpolation threshold in single precision.
        q1 = roma.quat_product(q0, roma.rotvec_to_unitquat(2e-4 * axis))
        q0, q1 = q0.float(), q1.float()
        steps = torch.tensor([-1e4, -10.0, 0.3, 10.0, 1e4])

        q0_ref = roma.quat_normalize(q0.double())
        q1_ref = roma.quat_normalize(q1.double())
        rotvec = roma.unitquat_to_rotvec(roma.quat_product(roma.quat_conjugation(q0_ref), q1_ref))
        expected = roma.quat_product(
            q0_ref.expand(steps.shape + q0_ref.shape), roma.rotvec_to_unitquat(steps.double()[:, None, None] * rotvec)
        )
        actual = roma.unitquat_slerp(q0, q1, steps)
        self.assertEqual(actual.dtype, torch.float32)
        torch.testing.assert_close(actual.double(), expected, atol=1e-5, rtol=0.0)

    def test_unitquat_slerp_extrapolation_identical(self):
        # Extrapolating from identical quaternions (up to their sign with shortest_arc=True)
        # should return them unchanged and with finite derivatives, even for very large steps.
        for dtype in (torch.float32, torch.float64):
            # Unlike the first one, the squared norm of the second quaternion is not exactly 1 once rounded.
            for q0 in (
                torch.tensor([0.5, -0.5, 0.5, 0.5], dtype=dtype),
                torch.nn.functional.normalize(torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=dtype), dim=-1),
            ):
                for sign, shortest_arc in ((1, True), (-1, True), (1, False)):
                    with self.subTest(dtype=dtype, q0=q0, sign=sign, shortest_arc=shortest_arc):
                        steps = torch.tensor([-1e8, -0.5, 0.0, 0.3, 1.0, 1e8], dtype=dtype)
                        inputs = [x.clone().requires_grad_(True) for x in (q0, sign * q0, steps)]
                        q = roma.unitquat_slerp(*inputs, shortest_arc=shortest_arc)
                        torch.testing.assert_close(q, q0.expand_as(q))
                        first = torch.autograd.grad(q.sum(), inputs, create_graph=True)
                        for grad in first:
                            self.assertTrue(torch.all(torch.isfinite(grad)), "non-finite first derivative")
                        second = torch.autograd.grad(
                            sum(grad.square().sum() for grad in first), inputs, allow_unused=True
                        )
                        for grad in second:
                            self.assertTrue(
                                grad is None or torch.all(torch.isfinite(grad)), "non-finite second derivative"
                            )

    def test_unitquat_slerp_steps_independence(self):
        # The result for a given step should not depend on the other steps of the batch.
        # Second order derivatives for nearly identical quaternions are sensitive to the choice between
        # linear and spherical interpolation, which should therefore not be affected by a far extrapolation step.
        q0 = torch.tensor([0.5, -0.5, 0.5, 0.5], dtype=torch.float64)
        axis = torch.nn.functional.normalize(torch.tensor([1.0, -2.0, 3.0], dtype=torch.float64), dim=-1)
        q1 = roma.quat_product(q0, roma.rotvec_to_unitquat(2e-11 * axis))
        weights = torch.tensor([1.0, -2.0, 3.0, 0.5], dtype=torch.float64)

        def first_step_derivatives(steps):
            inputs = [x.clone().requires_grad_(True) for x in (q0, q1)]
            q = roma.unitquat_slerp(*inputs, torch.tensor(steps, dtype=torch.float64))[0]
            first = torch.autograd.grad(torch.sum(weights * q), inputs, create_graph=True)
            second = torch.autograd.grad(sum(grad.square().sum() for grad in first), inputs)
            return (q.detach(),) + tuple(grad.detach() for grad in first) + second

        for alone, batched in zip(first_step_derivatives([0.3]), first_step_derivatives([0.3, 1e5])):
            torch.testing.assert_close(batched, alone, rtol=1e-9, atol=1e-12)

    def test_unitquat_slerp_steps_independence_tiny_angle(self):
        # Derivatives for an ordinary step should remain finite and unaffected by a very large step of the same batch,
        # even when it is the only one using spherical interpolation between extremely close quaternions:
        # powers of the inverse of the tiny sin(omega) may overflow in the derivatives of the large step,
        # and should not propagate NaN through its null gradient.
        for dtype, separation, large_step in (
            (torch.float32, 1e-14, 1e11),
            (torch.float32, 1e-18, 1e15),
            (torch.float32, 1e-22, 1e19),
            (torch.float64, 1e-120, 1e115),
            (torch.float64, 1e-150, 1e145),
            (torch.float64, 1e-160, 1e155),
        ):
            q0 = torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=dtype)
            q1 = torch.tensor([separation, 0.0, 0.0, 1.0], dtype=dtype)
            weights = torch.tensor([1.0, -2.0, 3.0, 0.5], dtype=dtype)

            def first_step_derivatives(steps):
                inputs = [x.clone().requires_grad_(True) for x in (q0, q1)]
                q = roma.unitquat_slerp(*inputs, torch.tensor(steps, dtype=dtype))[0]
                first = torch.autograd.grad(torch.sum(weights * q), inputs, create_graph=True)
                second = torch.autograd.grad(sum(grad.square().sum() for grad in first), inputs)
                return tuple(grad.detach() for grad in first) + second

            with self.subTest(dtype=dtype, separation=separation):
                # The whole output should be finite as well, including the large step.
                q = roma.unitquat_slerp(q0, q1, torch.tensor([0.5, large_step], dtype=dtype))
                self.assertTrue(torch.all(torch.isfinite(q)))
                for alone, batched in zip(first_step_derivatives([0.5]), first_step_derivatives([0.5, large_step])):
                    self.assertTrue(torch.all(torch.isfinite(batched)))
                    torch.testing.assert_close(batched, alone)

    def test_unitquat_slerp_non_unit_inputs(self):
        # The result should only depend on the directions of the input quaternions, and not on their norms
        # (which typically drift away from 1 when chaining operations), with exact endpoints up to rounding errors.
        batch_size = 100
        steps = torch.tensor([-10.0, -0.5, 0.0, 0.3, 0.5, 1.0, 1.7, 10.0], dtype=torch.float64)
        q0 = roma.random_unitquat(batch_size, dtype=torch.float64)
        axis = torch.nn.functional.normalize(torch.randn(batch_size, 3, dtype=torch.float64), dim=-1)
        for dtype in (torch.float32, torch.float64):
            eps = torch.finfo(dtype).eps
            for angle in (1e-6, 1e-2, 1.0):
                # Angle between unit quaternions (half of the rotation angle).
                q1 = roma.quat_product(q0, roma.rotvec_to_unitquat(2 * angle * axis))
                for shortest_arc in (True, False):
                    expected = roma.unitquat_slerp(q0, q1, steps, shortest_arc=shortest_arc)
                    for scale0, scale1 in ((1.0 + 1e-3, 1.0 + 1e-3), (1.0 - 1e-3, 1.0 + 1e-3), (2.0, 2.0), (3.0, 0.5)):
                        with self.subTest(dtype=dtype, angle=angle, shortest_arc=shortest_arc, scales=(scale0, scale1)):
                            scaled_q0, scaled_q1 = (scale0 * q0).to(dtype), (scale1 * q1).to(dtype)
                            actual = roma.unitquat_slerp(
                                scaled_q0, scaled_q1, steps.to(dtype), shortest_arc=shortest_arc
                            )
                            # Rounding errors of the inputs are amplified by the largest extrapolation step.
                            torch.testing.assert_close(actual.double(), expected, atol=200 * eps, rtol=0.0)
                            # Endpoints. Rounding errors grow with |q0| / |q1|, as q1 is expressed relatively to q0:
                            # the invariance is meant for norms drifting around 1, not for arbitrary ones.
                            atol = 4 * eps * max(1.0, scale0 / scale1)
                            torch.testing.assert_close(actual[2], roma.quat_normalize(scaled_q0), atol=atol, rtol=0.0)
                            torch.testing.assert_close(actual[5], roma.quat_normalize(scaled_q1), atol=atol, rtol=0.0)

    @unittest.skipUnless(hasattr(torch, "vmap"), "torch.vmap is not available")
    def test_unitquat_slerp_vmap(self):
        # unitquat_slerp should not rely on boolean-mask indexing, which is not supported by torch.vmap.
        batch_size = 10
        q0 = roma.random_unitquat(batch_size)
        q1 = roma.random_unitquat(batch_size)
        # Ensure that both signs of the dot product are represented, as well as identical quaternions.
        q1[0] = q0[0]
        q1[1] = -q0[1]
        q1[2:4] *= torch.sign(torch.sum(q0[2:4] * q1[2:4], dim=-1, keepdim=True)) * torch.tensor([[1.0], [-1.0]])
        steps = torch.tensor([-0.5, 0.0, 0.3, 1.0, 1.7])
        for shortest_arc in (True, False):
            with self.subTest(shortest_arc=shortest_arc):
                # The antipodal case is undefined with shortest_arc=False.
                valid = torch.arange(batch_size) != 1 if not shortest_arc else torch.ones(batch_size, dtype=torch.bool)
                expected = roma.unitquat_slerp(q0, q1, steps, shortest_arc=shortest_arc)
                actual = torch.vmap(lambda a, b: roma.unitquat_slerp(a, b, steps, shortest_arc=shortest_arc))(q0, q1)
                torch.testing.assert_close(actual.transpose(0, 1)[:, valid], expected[:, valid])
                actual = torch.vmap(lambda s: roma.unitquat_slerp(q0, q1, s, shortest_arc=shortest_arc))(steps)
                torch.testing.assert_close(actual[:, valid], expected[:, valid])

    def test_slerp_extrapolation_nearby_wrappers(self):
        # Extrapolation from nearby rotations through the rotation vector and rotation matrix variants of slerp.
        for dtype in (torch.float32, torch.float64):
            angle = torch.tensor(2e-4 if dtype == torch.float32 else 2e-8, dtype=dtype)
            steps = torch.tensor([-1e4, 1e4] if dtype == torch.float32 else [-1e8, 1e8], dtype=dtype)
            with self.subTest(dtype=dtype):
                rotvec0 = torch.zeros(3, dtype=dtype)
                rotvec1 = torch.stack((angle, angle * 0, angle * 0))
                torch.testing.assert_close(roma.rotvec_slerp(rotvec0, rotvec1, steps), steps[:, None] * rotvec1)

                def x_rotation(a):
                    zero, one = torch.zeros_like(a), torch.ones_like(a)
                    return torch.stack(
                        (one, zero, zero, zero, a.cos(), -a.sin(), zero, a.sin(), a.cos()), dim=-1
                    ).reshape(a.shape + (3, 3))

                torch.testing.assert_close(
                    roma.rotmat_slerp(x_rotation(angle * 0), x_rotation(angle), steps), x_rotation(steps * angle)
                )

    def test_composition(self):
        for dtype in (torch.float32, torch.float64):
            R_list = [roma.random_rotmat(dtype=dtype) for _ in range(3)]
            q_list = [roma.rotmat_to_unitquat(R) for R in R_list]
            rotvec_list = [roma.rotmat_to_rotvec(R) for R in R_list]

            # Test consistency of results between the different representations
            R = roma.rotmat_composition(R_list)
            q = roma.quat_composition(q_list)
            rotvec = roma.rotvec_composition(rotvec_list)
            self.assertTrue(is_close(roma.unitquat_to_rotmat(q), R))
            self.assertTrue(is_close(roma.rotvec_to_rotmat(rotvec), R))

            # Test consistency with respect to inverse
            self.assertTrue(
                is_close(
                    roma.rotmat_cosine_angle(roma.rotmat_composition((R_list[0], roma.rotmat_inverse(R_list[0])))),
                    torch.as_tensor(1.0),
                )
            )
            self.assertTrue(
                is_close(
                    roma.quat_composition((q_list[0], roma.quat_inverse(q_list[0]))),
                    torch.as_tensor([0.0, 0.0, 0.0, 1]),
                )
            )
            self.assertTrue(
                is_close(roma.rotvec_composition((rotvec_list[0], roma.rotvec_inverse(rotvec_list[0]))), torch.zeros(3))
            )

    def test_rigid_vectors_registration(self):
        batch_shape = (34, 16)
        n = 100
        for dtype in (torch.float32, torch.float64):
            for weights in [None, torch.rand(size=batch_shape + (n,), dtype=dtype)]:
                R_true = roma.random_rotmat(batch_shape, dtype=dtype)
                X = torch.randn(
                    batch_shape
                    + (
                        n,
                        3,
                    ),
                    dtype=dtype,
                )
                Y = torch.einsum("...ik, ...jk -> ...ji", R_true, X)
                R = roma.rigid_vectors_registration(X, Y, weights)
                self.assertTrue(is_close(R, R_true))

    def test_rigid_vectors_registration_with_scale(self):
        batch_shape = (34, 16)
        n = 100
        for dtype in (torch.float32, torch.float64):
            for weights in [None, torch.rand(size=batch_shape + (n,), dtype=dtype)]:
                R_true = roma.random_rotmat(batch_shape, dtype=dtype)
                scale_true = torch.exp(torch.randn(size=batch_shape, dtype=dtype))
                X = torch.randn(
                    batch_shape
                    + (
                        n,
                        3,
                    ),
                    dtype=dtype,
                )
                Y = scale_true[..., None, None] * torch.einsum("...ik, ...jk -> ...ji", R_true, X)
                R, scale = roma.rigid_vectors_registration(X, Y, weights, compute_scaling=True)
                self.assertTrue(is_close(R, R_true))
                self.assertTrue(is_close(scale, scale_true))

    def test_rigid_point_registration(self):
        batch_shape = (34, 16)
        n = 100
        for dtype in (torch.float32, torch.float64):
            for weights in [None, torch.rand(size=batch_shape + (n,), dtype=dtype)]:
                R_true = roma.random_rotmat(batch_shape, dtype=dtype)
                t_true = torch.randn(batch_shape + (3,), dtype=dtype)
                X = torch.randn(
                    batch_shape
                    + (
                        n,
                        3,
                    ),
                    dtype=dtype,
                )
                Y = torch.einsum("...ik, ...jk -> ...ji", R_true, X) + t_true.unsqueeze(-2)
                R, t = roma.rigid_points_registration(X, Y, weights)

                self.assertTrue(is_close(R, R_true))
                self.assertTrue(is_close(t, t_true))

    def test_rigid_points_registration_with_scale(self):
        batch_shape = (34, 16)
        n = 100
        for dtype in (torch.float32, torch.float64):
            for weights in [None, torch.rand(size=batch_shape + (n,), dtype=dtype)]:
                R_true = roma.random_rotmat(batch_shape, dtype=dtype)
                t_true = torch.randn(batch_shape + (3,), dtype=dtype)
                scale_true = torch.exp(torch.randn(size=batch_shape, dtype=dtype))
                X = torch.randn(
                    batch_shape
                    + (
                        n,
                        3,
                    ),
                    dtype=dtype,
                )
                Y = scale_true[..., None, None] * torch.einsum("...ik, ...jk -> ...ji", R_true, X) + t_true.unsqueeze(
                    -2
                )
                R, t, scale = roma.rigid_points_registration(X, Y, weights, compute_scaling=True)
                self.assertTrue(is_close(R, R_true))
                self.assertTrue(is_close(t, t_true))
                self.assertTrue(is_close(scale, scale_true))

    def test_rigid_vectors_registration_unitquat(self):
        batch_shape = (34, 16)
        n = 100
        for dtype in (torch.float32, torch.float64):
            for weights in [None, torch.rand(size=batch_shape + (n,), dtype=dtype)]:
                R_true = roma.random_rotmat(batch_shape, dtype=dtype)
                scale_true = torch.exp(torch.randn(size=batch_shape, dtype=dtype))
                X = torch.randn(batch_shape + (n, 3), dtype=dtype)
                Y = scale_true[..., None, None] * torch.einsum("...ik, ...jk -> ...ji", R_true, X)
                q, scale = roma.rigid_vectors_registration_unitquat(X, Y, weights, compute_scaling=True)
                self.assertEqual(q.shape, batch_shape + (4,))
                self.assertEqual(q.dtype, dtype)
                self.assertTrue(is_close(torch.norm(q, dim=-1), torch.ones(batch_shape, dtype=dtype)))
                self.assertTrue(is_close(roma.unitquat_to_rotmat(q), R_true))
                self.assertTrue(is_close(scale, scale_true))
                # Consistency with the rotation matrix variant, on a noisy problem.
                Y = Y + torch.randn_like(Y)
                q = roma.rigid_vectors_registration_unitquat(X, Y, weights)
                R = roma.rigid_vectors_registration(X, Y, weights)
                self.assertTrue(is_close(roma.unitquat_to_rotmat(q), R))

    def test_rigid_points_registration_unitquat(self):
        batch_shape = (34, 16)
        n = 100
        for dtype in (torch.float32, torch.float64):
            for weights in [None, torch.rand(size=batch_shape + (n,), dtype=dtype)]:
                R_true = roma.random_rotmat(batch_shape, dtype=dtype)
                t_true = torch.randn(batch_shape + (3,), dtype=dtype)
                scale_true = torch.exp(torch.randn(size=batch_shape, dtype=dtype))
                X = torch.randn(batch_shape + (n, 3), dtype=dtype)
                Y = scale_true[..., None, None] * torch.einsum("...ik, ...jk -> ...ji", R_true, X) + t_true.unsqueeze(
                    -2
                )
                q, t, scale = roma.rigid_points_registration_unitquat(X, Y, weights, compute_scaling=True)
                self.assertTrue(is_close(roma.unitquat_to_rotmat(q), R_true))
                self.assertTrue(is_close(t, t_true))
                self.assertTrue(is_close(scale, scale_true))
                # Consistency with the rotation matrix variant, on a noisy problem.
                Y = Y + torch.randn_like(Y)
                q, t = roma.rigid_points_registration_unitquat(X, Y, weights)
                R, t_ref = roma.rigid_points_registration(X, Y, weights)
                self.assertTrue(is_close(roma.unitquat_to_rotmat(q), R))
                self.assertTrue(is_close(t, t_ref))

    def test_rigid_registration_unitquat_gradient(self):
        X = torch.randn(5, 20, 3, dtype=torch.float64)
        Y = torch.randn(5, 20, 3, dtype=torch.float64, requires_grad=True)
        weights = torch.rand(5, 20, dtype=torch.float64, requires_grad=True)

        def func(Y, weights):
            q, t, s = roma.rigid_points_registration_unitquat(X, Y, weights, compute_scaling=True)
            # Sign-invariant function of the quaternion.
            return roma.unitquat_to_rotmat(q), t, s

        self.assertTrue(torch.autograd.gradcheck(func, (Y, weights)))

    def test_rigid_registration_unitquat_invalid_dimension(self):
        X = torch.randn(10, 2)
        with self.assertRaises(ValueError):
            roma.rigid_vectors_registration_unitquat(X, X)
        with self.assertRaises(ValueError):
            roma.rigid_points_registration_unitquat(X, X)

    def test_rigid_registration_other_dimensions(self):
        torch.manual_seed(666)
        batch_shape = (8,)
        n = 50
        for D in (2, 4):
            for weights in [None, torch.rand(size=batch_shape + (n,), dtype=torch.float64)]:
                R_true = roma.special_procrustes(torch.randn(batch_shape + (D, D), dtype=torch.float64))
                t_true = torch.randn(batch_shape + (D,), dtype=torch.float64)
                scale_true = torch.exp(torch.randn(size=batch_shape, dtype=torch.float64))
                X = torch.randn(batch_shape + (n, D), dtype=torch.float64)
                Y = scale_true[..., None, None] * torch.einsum("...ik, ...jk -> ...ji", R_true, X) + t_true.unsqueeze(
                    -2
                )
                R, t, scale = roma.rigid_points_registration(X, Y, weights, compute_scaling=True)
                self.assertTrue(is_close(R, R_true))
                self.assertTrue(is_close(t, t_true))
                self.assertTrue(is_close(scale, scale_true))
                R, scale = roma.rigid_vectors_registration(X, Y - t_true.unsqueeze(-2), weights, compute_scaling=True)
                self.assertTrue(is_close(R, R_true))
                self.assertTrue(is_close(scale, scale_true))

    def test_rigid_registration_broadcasting(self):
        r"""
        Inputs with different but broadcastable batch shapes give the same results as explicitly broadcast inputs.
        """
        torch.manual_seed(666)
        n = 20
        for D in (2, 3, 4):
            x = torch.randn(5, 1, n, D, dtype=torch.float64)
            y = torch.randn(1, 4, n, D, dtype=torch.float64)
            for weights in (None, torch.rand(4, n, dtype=torch.float64)):
                xb, yb = torch.broadcast_tensors(x, y)
                wb = None if weights is None else weights.expand(5, 4, n)
                names = ["rigid_vectors_registration", "rigid_points_registration"]
                if D == 3:
                    names += ["rigid_vectors_registration_unitquat", "rigid_points_registration_unitquat"]
                for name in names:
                    with self.subTest(D=D, weights=weights is not None, name=name):
                        func = getattr(roma, name)
                        results = func(x, y, weights, compute_scaling=True)
                        expected = func(xb, yb, wb, compute_scaling=True)
                        for a, b in zip(results, expected):
                            self.assertEqual(a.shape, b.shape)
                            self.assertTrue(torch.allclose(a, b, atol=1e-12))

    @unittest.skipIf(
        torch_version < (2, 5),
        "torch.compile(fullgraph=True) cannot trace torch._C._are_functorch_transforms_active in PyTorch < 2.5",
    )
    def test_rigid_registration_unitquat_torch_compile_fullgraph(self):
        torch.manual_seed(666)
        X = torch.randn(10, 20, 3, dtype=torch.float64)
        Y = torch.randn(10, 20, 3, dtype=torch.float64)
        weights = torch.rand(10, 20, dtype=torch.float64)

        def func(Y, weights):
            q, t, scale = roma.rigid_points_registration_unitquat(X, Y, weights, compute_scaling=True)
            # Sign-invariant function of the quaternion.
            return torch.cat((q * q[..., -1:].sign(), t, scale[..., None]), dim=-1)

        grad_output = torch.randn(10, 8, dtype=torch.float64)
        results = []
        for f in (func, torch.compile(func, backend="aot_eager", fullgraph=True)):
            Yr, wr = Y.clone().requires_grad_(), weights.clone().requires_grad_()
            output = f(Yr, wr)
            output.backward(grad_output)
            results.append((output, Yr.grad, wr.grad))
        for a, b in zip(*results):
            self.assertTrue(torch.allclose(a, b, atol=1e-12))


if __name__ == "__main__":
    unittest.main()
