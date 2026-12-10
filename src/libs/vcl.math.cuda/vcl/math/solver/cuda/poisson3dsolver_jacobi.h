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
#include <optional>

// VCL
#include <vcl/compute/cuda/buffer.h>
#include <vcl/compute/cuda/context.h>
#include <vcl/compute/cuda/module.h>
#include <vcl/math/solver/cuda/poissonstencil3d.h>
#include <vcl/math/solver/cuda/poissonvector.h>
#include <vcl/math/solver/jacobi.h>

namespace Vcl::Mathematics::Solver::Cuda
{
	/*!
	 * \brief CUDA Jacobi context for the 3D Poisson problem (k·Δ + o)·u = f.
	 *
	 * The CUDA solvers are float-only: the stencil, the unknowns, the right-hand
	 * side and every device-side temporary are float. Unlike the CPU contexts in
	 * vcl.math, they have no Real template parameter. Use the CPU contexts for
	 * double precision.
	 */
	class Poisson3DJacobiCtx : public JacobiContext
	{
		using vector_t = Eigen::Matrix<float, Eigen::Dynamic, 1>;
		using map_t = Eigen::Map<vector_t>;
		using const_map_t = Eigen::Map<const vector_t>;

	public:
		Poisson3DJacobiCtx(
			ref_ptr<Compute::Context> ctx,
			ref_ptr<Compute::CommandQueue> queue,
			const Eigen::Vector3ui& dim);
		~Poisson3DJacobiCtx() override;

		void setData(map_t unknowns, const_map_t rhs);
		void setData(ref_ptr<Compute::Cuda::Buffer> unknowns, ref_ptr<Compute::Cuda::Buffer> rhs);

		//! \brief Create the poisson stencil
		//! \param h Grid spacing
		//! \param k Stencil scale
		//! \param o Diagonal shift
		//! \param skip Skip mask, one entry per cell
		void updatePoissonStencil(float h, float k, float o, PoissonStencil3D::skip_map_t skip);
		void updatePoissonStencil(float h, float k, float o, const Compute::Cuda::Buffer& skip);

		//! \name Access internal solver state
		//! \{
		const PoissonStencil3D& stencil() const { return _stencil; }

		//! \returns How the unknowns were passed. If host-mapped, the context owns
		//!          the device buffer; otherwise it borrows the caller's buffer.
		PoissonVectorBinding unknownsBinding() const { return _vectors.unknowns().binding; }

		//! \returns How the right-hand side was passed. If host-mapped, the context
		//!          owns the device buffer; otherwise it borrows the caller's buffer.
		PoissonVectorBinding rhsBinding() const { return _vectors.rhs().binding; }
		//! \}

		//! \name Interface implementation
		//! \{
		int size() const override;
		void precompute() override;
		void updateSolution() override;
		//! \returns The residual ‖f − A·u‖₂ over the active cells of the current solution
		double computeError() override;
		void finish(double* residual) override;
		//! \}

	private:
		//! Runs one Jacobi sweep from the unknowns into the 'next' buffer. Sums the
		//! squared residual of the unknowns over the active cells into the error buffer.
		void launchUpdate();

		//! Residual of the current solution, once computed
		std::optional<double> _residual;

		// Device context
		ref_ptr<Compute::Context> _ownerCtx;

		//! Commandqueue the execution uses
		ref_ptr<Compute::CommandQueue> _queue;

		//! Stencil of the problem, with the grid dimensions
		PoissonStencil3D _stencil;

		//! Unknowns (solution vector) and right-hand side
		PoissonVectors _vectors;

		//! Temporary buffer for the updated solution
		ref_ptr<Compute::Cuda::Buffer> _next;

		//! Buffer to accumulate the solver error
		ref_ptr<Compute::Cuda::Buffer> _dev_error;
	};
}
