/*
 * This file is part of the Visual Computing Library (VCL) release under the
 * MIT license.
 *
 * Copyright (c) 2018 Basil Fierz
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */
#pragma once

// VCL configuration
#include <vcl/config/global.h>
#include <vcl/config/eigen.h>
#include <vcl/config/cuda.h>

// C++ standard library
#include <array>

// VCL
#include <vcl/compute/cuda/buffer.h>
#include <vcl/compute/cuda/context.h>
#include <vcl/compute/cuda/module.h>
#include <vcl/math/cuda/conjugategradientscontext.h>
#include <vcl/math/solver/cuda/poissonvector.h>

namespace Vcl::Mathematics::Solver::Cuda
{
	/*!
	 * \brief CUDA CG context for the 3D Poisson problem (k·Δ + o)·u = f.
	 *
	 * The CUDA solvers are float-only: the stencil, the unknowns, the right-hand
	 * side and every device-side temporary are float. Unlike the CPU contexts in
	 * vcl.math, they have no Real template parameter. Use the CPU contexts for
	 * double precision.
	 */
	class Poisson3DCgCtx : public ConjugateGradientsContext
	{
		using vector_t = Eigen::Matrix<float, Eigen::Dynamic, 1>;
		using map_t = Eigen::Map<vector_t>;
		using const_map_t = Eigen::Map<const vector_t>;

	public:
		Poisson3DCgCtx(
			ref_ptr<Compute::Context> ctx,
			ref_ptr<Compute::CommandQueue> queue,
			const Eigen::Vector3ui& dim);
		~Poisson3DCgCtx() override;

		void setData(map_t unknowns, const_map_t rhs);
		void setData(ref_ptr<Compute::Cuda::Buffer> unknowns, ref_ptr<Compute::Cuda::Buffer> rhs);

		//! \brief Create the poisson stencil
		//! \param h Grid spacing
		//! \param k Scaling constant
		//! \param o Diagonal offset
		//! \param skip Blocked cells
		void updatePoissonStencil(float h, float k, float o, Eigen::Map<const Eigen::Matrix<unsigned char, Eigen::Dynamic, 1>> skip);
		void updatePoissonStencil(float h, float k, float o, const Compute::Cuda::Buffer& skip);

		//! \name Access internal solver state
		//! \{
		std::array<ref_ptr<Compute::Cuda::Buffer>, 7> matrix() const { return _laplacian; }

		//! \returns How the unknowns were passed. If host-mapped, the context owns
		//!          the device buffer; otherwise it borrows the caller's buffer.
		PoissonVectorBinding unknownsBinding() const { return _unknowns.binding; }

		//! \returns How the right-hand side was passed. If host-mapped, the context
		//!          owns the device buffer; otherwise it borrows the caller's buffer.
		PoissonVectorBinding rhsBinding() const { return _rhs.binding; }
		//! \}

		//! \name Interface implementation
		//! \{
		void computeInitialResidual() override;
		void computeQ() override;

		//! Compute the residual, then copy the solution to the host memory
		//! passed to `setData`. Device buffers passed by the caller keep the
		//! solution, and nothing is copied.
		void finish(double* residual = nullptr) override;
		//! \}

	private:
		//! Dimensions of the grid
		Eigen::Vector3ui _dim;

		//! Current error
		float _error{ 0 };

		//! Laplacian matrix (center, x(l/r), y(l/r), z(l/r))
		std::array<ref_ptr<Compute::Cuda::Buffer>, 7> _laplacian;

		//! Unknowns (solution vector)
		PoissonVector<float> _unknowns;

		//! Right-hand side
		PoissonVector<const float> _rhs;
	};
}
