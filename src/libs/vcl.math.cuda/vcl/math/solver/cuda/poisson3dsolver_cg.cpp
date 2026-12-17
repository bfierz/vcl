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
#include <vcl/math/solver/cuda/poisson3dsolver_cg.h>

// VCL
#include <vcl/compute/cuda/commandqueue.h>

// Generated kernel launch wrappers
#include "poisson3dsolver_cg_module.h"

namespace Vcl::Mathematics::Solver::Cuda
{
	Poisson3DCgCtx::Poisson3DCgCtx(
		ref_ptr<Compute::Context> ctx,
		ref_ptr<Compute::CommandQueue> queue,
		const Eigen::Vector3ui& dim)
	: ConjugateGradientsContext(ctx, queue, dim.x() * dim.y() * dim.z())
	, _stencil(ctx, queue, dim)
	, _vectors(ctx, queue)
	{
	}

	void Poisson3DCgCtx::setData(map_t unknowns, const_map_t rhs)
	{
		_vectors.setData(unknowns.data(), rhs.data(), size());
		_devX = _vectors.unknowns().device;
	}

	void Poisson3DCgCtx::setData(ref_ptr<Compute::Cuda::Buffer> unknowns, ref_ptr<Compute::Cuda::Buffer> rhs)
	{
		_vectors.setData(std::move(unknowns), std::move(rhs));
		_devX = _vectors.unknowns().device;
	}

	void Poisson3DCgCtx::updatePoissonStencil(float h, float k, float o, PoissonStencil3D::skip_map_t skip)
	{
		_stencil.update(h, k, o, skip);
	}

	void Poisson3DCgCtx::updatePoissonStencil(float h, float k, float o, const Compute::Cuda::Buffer& skip)
	{
		_stencil.update(h, k, o, skip);
	}

	void Poisson3DCgCtx::computeInitialResidual()
	{
		const auto& dim = _stencil.dim();
		VCL_CU_SAFE_CALL(ComputeInitialResidual(
			_stencil.gridSize(),
			_stencil.blockSize(),
			0,
			*static_pointer_cast<Compute::Cuda::CommandQueue>(_queue),

			// Kernel parameters
			dim.x(),
			dim.y(),
			dim.z(),
			_stencil.view(),
			reinterpret_cast<float*>(_vectors.rhs().device->devicePtr()),
			reinterpret_cast<float*>(_vectors.unknowns().device->devicePtr()),
			reinterpret_cast<float*>(_devResidual->devicePtr()),
			reinterpret_cast<float*>(_devDirection->devicePtr())));
	}

	void Poisson3DCgCtx::computeQ()
	{
		const auto& dim = _stencil.dim();
		VCL_CU_SAFE_CALL(ComputeQ(
			_stencil.gridSize(),
			_stencil.blockSize(),
			0,
			*static_pointer_cast<Compute::Cuda::CommandQueue>(_queue),

			// Kernel parameters
			dim.x(),
			dim.y(),
			dim.z(),
			_stencil.view(),
			reinterpret_cast<float*>(_devDirection->devicePtr()),
			reinterpret_cast<float*>(_devQ->devicePtr())));
	}

	void Poisson3DCgCtx::finish(double* residual)
	{
		ConjugateGradientsContext::finish(residual);
		_vectors.copyUnknownsToHost();
	}
}
