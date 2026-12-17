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
#include <vcl/math/solver/cuda/poisson3dsolver_jacobi.h>

// C++ standard library
#include <cmath>

// VCL
#include <vcl/compute/cuda/commandqueue.h>

// Generated kernel launch wrappers
#include "poisson3dsolver_jacobi_module.h"

namespace Vcl::Mathematics::Solver::Cuda
{
	Poisson3DJacobiCtx::Poisson3DJacobiCtx(
		ref_ptr<Compute::Context> ctx,
		ref_ptr<Compute::CommandQueue> queue,
		const Eigen::Vector3ui& dim)
	: _ownerCtx(ctx)
	, _queue(queue)
	, _stencil(ctx, queue, dim)
	, _vectors(ctx, queue)
	{
		_next = static_pointer_cast<Compute::Cuda::Buffer>(_ownerCtx->createBuffer(Compute::BufferAccess::None, size() * sizeof(float)));
		_dev_error = static_pointer_cast<Compute::Cuda::Buffer>(_ownerCtx->createBuffer(Compute::BufferAccess::None, sizeof(float)));
	}

	Poisson3DJacobiCtx::~Poisson3DJacobiCtx()
	{
		_ownerCtx->release(_next);
		_ownerCtx->release(_dev_error);
	}

	void Poisson3DJacobiCtx::setData(map_t unknowns, const_map_t rhs)
	{
		_vectors.setData(unknowns.data(), rhs.data(), size());
	}

	void Poisson3DJacobiCtx::setData(ref_ptr<Compute::Cuda::Buffer> unknowns, ref_ptr<Compute::Cuda::Buffer> rhs)
	{
		_vectors.setData(std::move(unknowns), std::move(rhs));
	}

	void Poisson3DJacobiCtx::updatePoissonStencil(float h, float k, float o, PoissonStencil3D::skip_map_t skip)
	{
		_stencil.update(h, k, o, skip);
	}

	void Poisson3DJacobiCtx::updatePoissonStencil(float h, float k, float o, const Compute::Cuda::Buffer& skip)
	{
		_stencil.update(h, k, o, skip);
	}

	int Poisson3DJacobiCtx::size() const
	{
		return _stencil.size();
	}

	void Poisson3DJacobiCtx::precompute()
	{
		_residual.reset();
	}

	void Poisson3DJacobiCtx::updateSolution()
	{
		launchUpdate();
		_queue->copy(_vectors.unknowns().device, _next);
		_residual.reset();
	}

	void Poisson3DJacobiCtx::launchUpdate()
	{
		// Reset error counter
		float zero = 0.0f;
		_queue->fill(_dev_error, &zero, sizeof(float));

		const auto& dim = _stencil.dim();
		VCL_CU_SAFE_CALL(PoissonUpdateSolution(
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
			reinterpret_cast<float*>(_next->devicePtr()),
			reinterpret_cast<float*>(_dev_error->devicePtr())));
	}

	double Poisson3DJacobiCtx::computeError()
	{
		if (!_residual)
		{
			// The update kernel sums the squared residual of the unknowns it reads.
			// Run it into the scratch buffer without copying back, so that the sum
			// belongs to the current solution, not to the one before the last update.
			launchUpdate();

			float sum = 0;
			_queue->read(&sum, _dev_error, true);
			_residual = std::sqrt(static_cast<double>(sum));
		}
		return *_residual;
	}

	void Poisson3DJacobiCtx::finish(double* residual)
	{
		if (residual != nullptr)
			*residual = computeError();

		_vectors.copyUnknownsToHost();
	}
}
