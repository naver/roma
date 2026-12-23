RoMa: A lightweight library to deal with 3D rotations in PyTorch.
=================================================================

*RoMa* (which stands for *Rotation Manipulation*) provides differentiable mappings between 3D rotation representations, mappings from Euclidean to rotation space, and various utilities related to rotations.
It is implemented in PyTorch and aims to be an easy-to-use and reasonably efficient toolbox for Machine Learning and gradient-based optimization.

.. image:: roma_logo.png
    :alt: RoMa logo
    :align: center
    :width: 200px

For a more comprehensive discussion on differentiable mappings in the 3D rotation space, see:

    **Romain Brégier, Deep Regression on Manifolds: A 3D Rotation Case Study.** in 2021 International Conference on 3D Vision (3DV), 2021. (https://arxiv.org/abs/2103.16317).

Please cite this work if you use *RoMa* for your research:
::

    @inproceedings{bregier2021deepregression,
        title={Deep Regression on Manifolds: a {3D} Rotation Case Study},
        author={Br{\'e}gier, Romain},
        journal={2021 International Conference on 3D Vision (3DV)},
        year={2021}
    }

Installation
------------
The easiest way to install *RoMa* is to use pip::

    pip install roma

Alternatively one can install the latest version of *RoMa* directly from the source repository::

    pip install git+https://github.com/naver/roma


..  contents::
        :depth: 3     

Main features
=============

Supported rotation representations
----------------------------------
Rotation vector (rotvec)
    - Encoded using a ...x3 tensor.
    - 3D vector *angle* * *axis* represents a rotation of angle *angle* (expressed in radians) around a unit 3D *axis*.

Unit quaternion (unitquat)
    - Encoded as ...x4 tensor.
    
    ..  note::
        - We use XYZW quaternion convention, *i.e.* components of quaternion :math:`x i + y j + z k + w` 
          are represented by the 4D vector :math:`(x,y,z,w)`.
        - We assume unit quaternions to be of unit length, and do not perform implicit normalization.
Rotation matrix (rotmat)
    - Encoded as a ...xDxD tensor (D=3 for 3D rotations).
    - We use column-vector convention, i.e. :math:`R X` is the transformation of a 1xD vector :math:`X`  by a rotation matrix :math:`R`.

Euler angles and Tait-Bryan angles (euler)
    - Encoded as a ...xD tensor or a list of D tensors corresponding to each angle (D=3 for typical Euler angles conventions).
    - We provide mappings between Euler angles and other rotation representations. Euler angles suffer from shortcomings such as gimbal lock, and we recommend using quaternions or rotation matrices to perform actual computations.


Mappings between rotation representations
-----------------------------------------
*RoMa* provides functions to convert between rotation representations.

Example mapping a batch of rotation vectors into corresponding unit quaternions:

.. literalinclude :: ../../examples/snippets/rotvec_to_unitquat.py
    :language: python

Mappings from Euclidean to 3D rotation space
--------------------------------------------
Mapping an arbitrary tensor to a valid rotation can be useful *e.g.* for Machine Learning applications.
While rotation vectors or Euler angles can be used for such purpose, they suffer from various shortcomings, and we therefore provide the following alternative mappings:

:func:`~roma.mappings.special_gramschmidt`
    Mapping from a 3x2 tensor to 3x3 rotation matrix, using special Gram-Schmidt orthonormalization (*6D* representation, popularized by `Zhou et al. <https://arxiv.org/abs/1812.07035>`_).
:func:`~roma.mappings.special_procrustes`
    Mapping from a nxn arbitrary matrix to a nxn rotation matrix, using special orthogonal Procrustes orthonormalization.
    For 3x3 matrices, :func:`~roma.mappings.special_procrustes_unitquat` returns the same rotation as a unit quaternion.
:func:`~roma.mappings.symmatrixvec_to_unitquat`
    Mapping from a 10D vector to an antipodal pair of quaternion through eigenvector decomposition of a 4x4 symmetric matrix, proposed by `Peretroukhin et al. <https://arxiv.org/abs/2006.01031>`_.
    
For general purpose applications, we recommend the use of :func:`~roma.mappings.special_procrustes` which projects an arbitrary square matrix onto the closest matrix of the rotation space,
considering Frobenius norm. Please refer to this `paper <https://arxiv.org/abs/2103.16317>`_ for more insights.

Example mapping random 3x3 matrices to valid rotation matrices:

.. literalinclude :: ../../examples/snippets/special_procrustes.py
    :language: python


Support for an arbitrary number of batch dimensions
----------------------------------------------------
For convenience, functions accept an arbitrary number of batch dimensions:

.. literalinclude :: ../../examples/snippets/batch_dims.py
    :language: python

Quaternion operations
---------------------

.. literalinclude :: ../../examples/snippets/quat_operations.py
    :language: python

Rotation composition and inverse
---------------------------------
Example using rotation vector representation:

.. literalinclude :: ../../examples/snippets/composition_inverse.py
    :language: python

Rotation metrics
----------------
*RoMa* implements some usual similarity measures over the 3D rotation space:

.. literalinclude :: ../../examples/snippets/metrics.py
    :language: python


Weighted rotation averaging
---------------------------
:func:`~roma.mappings.special_procrustes` can be used to easily average rotations:

.. literalinclude :: ../../examples/snippets/rotation_averaging.py
    :language: python

To be precise, it consists in the Fréchet mean considering the chordal distance.

.. note::
    The same average could be performed using quaternion representation and *symmatrix* mapping (slower batched implementation on GPU).

Rigid registration
-------------------
:func:`~roma.utils.rigid_points_registration` and :func:`~roma.utils.rigid_vectors_registration` enable to align ordered sets of points/vectors:

.. literalinclude :: ../../examples/snippets/rigid_registration.py
    :language: python

For 3D data, :func:`~roma.utils.rigid_points_registration_unitquat` and :func:`~roma.utils.rigid_vectors_registration_unitquat`
return the rotation as a unit quaternion instead, computed directly with Horn's closed-form method.

Spherical linear interpolation (SLERP)
--------------------------------------

SLERP between batches of unit quaternions:

.. literalinclude :: ../../examples/snippets/unitquat_slerp.py
    :language: python


SLERP between rotation vectors (shortest path interpolation):

.. literalinclude :: ../../examples/snippets/rotvec_slerp.py
    :language: python

Why a new library?
==================
We could not find a PyTorch library satisfying our needs, so we built our own.
    We wanted a reliable, easy-to-use and efficient toolbox to deal with rotation representations in PyTorch.
    While Kornia provides some utility functions to deal with 3D rotations, it included several major bugs at the time of writting (early 2021) (see e.g. https://github.com/kornia/kornia/issues/723 or https://github.com/kornia/kornia/issues/317).

Care for numerical precision
    *RoMa* is implemented with numerical precision in mind, e.g. with a special handling of small angle rotation vectors
    or through the choice of appropriate algorithms.

    As an example, below is plotted a function that takes as input an angle :math:`\theta`,
    produces a rotation matrix :math:`R_z(\theta)` of angle :math:`\theta` and estimates its geodesic distance with respect to the identity matrix, using 32 bits floating point arithmetic.
    We observe that :func:`~roma.utils.rotmat_geodesic_distance` is much more precise for this task than an other implementation
    often found in academic code: :func:`~roma.utils.rotmat_geodesic_distance_naive`. 
    Backward pass through :func:`~roma.utils.rotmat_geodesic_distance_naive` leads to unstable gradient estimations and produces *Not-a-Number* values for small angles,
    whereas :func:`~roma.utils.rotmat_geodesic_distance_naive` is well-behaved, and returns *Not-a-Number* only for 0.0 angle where gradient is mathematically undefined.

    .. image:: rotmat_geodesic_distance_zero.svg
    
    .. image:: rotmat_geodesic_distance_grads_zero.svg


Computation efficiency
    *RoMa* favors code clarity, but aims to be reasonably efficient.

Syntactic sugar
    *RoMa* aims to be easy-to-use with a simple syntax, and support for an arbitrary number of batch dimensions to let users focus on their applications.    

API Documentation
=================

Mappings
----------
.. automodule:: roma.mappings
   :members:

.. automodule:: roma.euler
   :members:   

Utils
----------
.. automodule:: roma.utils
   :members:

.. _spatial-transformations:

Spatial transformations
-------------------------
.. automodule:: roma.transforms
   :members:
   :inherited-members:

Advanced
===============

Running unit tests
-------------------
from source repository::

    python -m unittest

Building Sphinx documentation
-----------------------------
From source repository::

    ./build_doc.sh   

License
=======
*RoMa*, Copyright (c) 2020 NAVER Corp., is licensed under the 3-Clause BSD License (see `license <https://github.com/naver/roma/blob/master/LICENSE>`_).

Bits of code were adapted from SciPy. Documentation is generated, distributed and displayed with the support of Sphinx and other materials (see `notice <https://github.com/naver/roma/blob/master/NOTICE>`_).

Changelog
==========
Unreleased:
    - :func:`~roma.euler.euler_to_unitquat()`, :func:`~roma.euler.euler_to_rotvec()`, :func:`~roma.euler.euler_to_rotmat()` and :func:`~roma.transforms.RigidUnitQuat.to_homogeneous()` are compatible with ``torch.vmap``.
Version 1.8.1:
    - ``import roma`` no longer imports Dynamo (``torch._dynamo``) with PyTorch >= 2.4, which took several seconds.
    - :func:`~roma.euler.unitquat_to_euler()` (and the other conversions to Euler angles) and :func:`~roma.utils.unitquat_slerp()` no longer rely on boolean-mask indexing, which avoids device synchronizations and makes :func:`~roma.utils.unitquat_slerp()` compatible with ``torch.vmap``.
    - Fixed :func:`~roma.utils.unitquat_slerp()` for steps far outside [0,1], which gave inaccurate or NaN results when extrapolating from nearby or identical quaternions.
Version 1.8.0:
    - Added :func:`~roma.mappings.special_procrustes_unitquat()`, returning the unit quaternion of the rotation matrix computed by :func:`~roma.mappings.special_procrustes()` for 3x3 matrices, directly with Horn's closed-form method.
    - Added :func:`~roma.utils.rigid_points_registration_unitquat()` and :func:`~roma.utils.rigid_vectors_registration_unitquat()`, variants of :func:`~roma.utils.rigid_points_registration()` and :func:`~roma.utils.rigid_vectors_registration()` for 3D data returning the rotation as a unit quaternion, based on :func:`~roma.mappings.special_procrustes_unitquat()`.
    - :func:`~roma.mappings.rotmat_to_unitquat()` no longer relies on data-dependent indexing (Markley's formulation of Shepperd's method), which avoids device synchronizations and supports ``torch.compile(fullgraph=True)`` with older PyTorch versions.
Version 1.7.1:
    - Improved broadcasting for affine transformations (:class:`~roma.transforms.Affine`, :class:`~roma.transforms.Isometry`, :class:`~roma.transforms.Rigid` and :class:`~roma.transforms.RigidUnitQuat`). The batch shape of a transformation is available as its new :code:`batch_shape` attribute. :code:`len()` of a transformation without batch dimensions now raises a :code:`TypeError`.
    - Fixed ``torch.compile(fullgraph=True)`` with backpropagation through :func:`~roma.mappings.procrustes()`, :func:`~roma.mappings.special_procrustes()` and :func:`~roma.mappings.symmatrix_to_projective_point()` (requires PyTorch >= 2.5 with Horn's method, and PyTorch >= 2.11 with the SVD-based method).
Version 1.7.0:
    - Rewrote :func:`~roma.utils.unitquat_slerp()` with a faster and more accurate formulation, with well-defined first and second order derivatives for all inputs (including identical quaternions). :func:`~roma.utils.rotvec_slerp()` and :func:`~roma.utils.rotmat_slerp()` benefit from these changes.
    - :func:`~roma.utils.unitquat_slerp_fast()` is now a deprecated alias of :func:`~roma.utils.unitquat_slerp()`.
    - Fixed :func:`~roma.mappings.sinc()` for negative inputs and :func:`~roma.mappings.inv_sinc()` for inputs with a small or negative sine (e.g. angles close to :math:`\pi`), which were previously affected by a clamping of the denominator. This restores accurate long-arc interpolation in :func:`~roma.utils.unitquat_slerp()`.
    - :func:`~roma.mappings.special_procrustes()` and :func:`~roma.mappings.procrustes()` with ``force_rotation=True`` use a closed-form solution based on Horn's quaternion formulation for 3x3 matrices, scaling better with the batch size than the SVD (significantly faster for large batches). The algorithm can be selected with the new ``method`` argument (``"auto"``, ``"svd"`` or ``"horn"``).
    - :func:`~roma.mappings.symmatrix_to_projective_point()` and :func:`~roma.mappings.symmatrixvec_to_unitquat()` rely on the same closed-form solution instead of a batched eigendecomposition, with a new ``gradient_eps`` argument damping the derivatives when the solution is ill-conditioned. They scale better with the batch size and support single precision inputs reliably. The algorithm can be selected with the new ``method`` argument (``"auto"``, ``"eigh"`` or ``"horn"``).
    - :func:`~roma.mappings.symmatrix_to_projective_point()` now assumes symmetric input matrices: for a non-symmetric input, the default ``method="horn"`` considers its symmetric part instead of its lower triangular part (still the case with ``method="eigh"``). With both methods, the gradient with respect to the input matrix is symmetric.
    - Under autocast, :func:`~roma.mappings.symmatrix_to_projective_point()` and :func:`~roma.mappings.symmatrixvec_to_unitquat()` cast their inputs to float32 (except float64 ones) and return float32 outputs, consistently with :func:`~roma.mappings.procrustes()`.
    - The ``gradient_eps`` damping of :func:`~roma.mappings.procrustes()` derivatives now uses a smooth pseudo-inverse :math:`t / (t^2 + gradient\_eps^2)` instead of a hard threshold.
Version 1.6.1:
    - Minor compatibility fix for torch < 2.4
Version 1.6:
    - Added forward-mode differentiation (jvp) support for :func:`~roma.mappings.procrustes()` and :func:`~roma.mappings.special_procrustes()`, including compatibility with ``torch.func`` transforms (``jvp``, ``jacfwd``, ``vmap``).
    - PyTorch 2.0 or above is now required.
Version 1.5.7:
    - Changes in ``roma.procrustes`` for better graph tracing support.
Version 1.5.6:
    - Optional generator argument for random sampling functions.
    - Changes for better graph tracing and vmap compatibility.
Version 1.5.5:
    - Replaced most empty tensor initializations followed by indexing assignments by direct tensor constructions for better vmap compatibility.
    - Removed support for re-using existing buffers in :meth:`~roma.transforms.Affine.to_homogeneous()`.
    - Rewrote rotvec/unitquat conversion routines for small angles.
Version 1.5.4:
    - Cast inputs of :func:`~roma.mappings.procrustes()` to float32 when using autocast.
Version 1.5.3:
    - Introduced ``roma.Isometry.identity`` and ``roma.Isometry.identity_like`` (``roma.Isometry.Identity`` is now deprecated).
    - Minor fixes.
Version 1.5.2:
    - Use raw docstrings to avoid 'SyntaxWarning: invalid escape sequence' messages with Python>=3.12 (thanks chenzhek for the suggestion).
Version 1.5.1:
    - Syntactic sugar for :ref:`spatial-transformations`: support for default linear or translation parts, identity transformations and batch dimension squeezing.
Version 1.5.0:
    - Added Euler angles mappings.
Version 1.4.5:
    - 3-Clause BSD Licensing.
Version 1.4.4:
    - Added :func:`~roma.utils.identity_quat()`.
Version 1.4.3: 
    - Fix normalization bug in :func:`~roma.utils.quat_composition()` (thanks jamiesalter for reporting).
Version 1.4.2:
    - Fix for :func:`~roma.utils.quat_action()` to support arbitrary devices and types.
    - Added conversion functions between Rigid and RigidUnitQuat.
Version 1.4.1:
    - Added XYZW / WXYZ quaternion conversion routines: :func:`~roma.mappings.quat_xyzw_to_wxyz()` and :func:`~roma.mappings.quat_wxyz_to_xyzw()`.
    - Added :func:`~roma.utils.rotvec_geodesic_distance()`.
Version 1.4.0:
    - Added the :ref:`spatial-transformations` module.
Version 1.3.4:
    - Use default `torch.svd` with pytorch versions greater than 1.8 (efficiency issue compared to `torch_batch_svd` solved in this PR: https://github.com/pytorch/pytorch/pull/48436).
Version 1.3.3:
    - :func:`~roma.mappings.procrustes()` can optionally return singular values, for advanced uses.
    - :func:`~roma.utils.rigid_points_registration()` and :func:`~roma.utils.rigid_vectors_registration()` can optionally return scaling estimations.
    - Added :func:`unitquat_geodesic_distance()`.
Version 1.3.2:
    - Simplified backpropagation of :func:`~roma.mappings.procrustes()`.
    - Support for optional weights in :func:`~roma.utils.rigid_points_registration()` and :func:`~roma.utils.rigid_vectors_registration()`.
    - Fix for :func:`~roma.utils.random_unitquat()` to support initialization on arbitrary device.
Version 1.3.1:
    - Removed spurious code in :func:`~roma.mappings.procrustes()`.
    - Replaced warning about missing 'torch_batch_svd' module by a test function: :func:`~roma.utils.is_torch_batch_svd_available()`.
    - Added :func:`roma.utils.unitquat_slerp_fast()`.
    - Improved documentation and tests.
Version 1.3.0:
    - Added :func:`roma.utils.quat_action()`.
    - Change of underlying algorithm for :func:`~roma.utils.random_unitquat()` to avoid potential divisions by 0.
    - Fix of :func:`roma.utils.unitquat_slerp()` which was always performing interpolation along the shortest arc regardless of the value of the ``shortest_path`` argument (renamed ``shortest_arc`` in the new version).
Version 1.2.7:
    - Fix of :func:`~roma.internal.unflatten_batch_dims()` to ensure compatibility with PyTorch 1.6.0.
    - Fix of :func:`~symmatrixvec_to_unitquat()` that was not producing a lower triangular matrix.
Version 1.2.6:
    - Added an optional `regularization` argument to :func:`~roma.mappings.special_procrustes()`.
    - Added an optional `clamping` argument to :func:`~roma.utils.rotmat_geodesic_distance()`.
    - Fix: :func:`~roma.mappings.rotvec_to_rotmat` no longer produces nonfinite gradient for null rotation vectors.
Version 1.2.5:
    - Added an optional `regularization` argument for Procrustes orthonormalization.
    - Added a rigid registration example in the documentation.
Version 1.2.4:
    - Procrustes: automatic fallback to vanilla SVD decomposition for large dimensions.
Version 1.2.3:
    - Improved support for double precision tensors.
Version 1.2.2:
    - Added :func:`~roma.utils.rigid_points_registration()` and :func:`~roma.utils.rigid_vectors_registration()`.
    - Added :func:`~roma.utils.rotmat_slerp()`.
    - Circumvented a deprecation warning with :func:`torch.symeig()` when using recent PyTorch versions.
Version 1.2.1:
    - Open-source release.