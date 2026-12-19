/*
 * This file is part of the Visual Computing Library (VCL) release under the
 * MIT license.
 *
 * Copyright (c) 2026 Basil Fierz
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
#include <vcl/math/solver/cuda/poissonstencil3d.h>

// VCL
#include <vcl/compute/cuda/commandqueue.h>
#include <vcl/math/solver/poisson.h>
#include <vcl/math/ceil.h>

// Generated kernel launch wrappers
#include "poisson3dsolver_module.h"

namespace Vcl::Mathematics::Solver::Cuda
{
	PoissonStencil3D::PoissonStencil3D(
		ref_ptr<Compute::Context> ctx,
		ref_ptr<Compute::CommandQueue> queue,
		const Eigen::Vector3ui& dim)
	: _ownerCtx(std::move(ctx))
	, _queue(std::move(queue))
	, _dim(dim)
	{
		for (auto& buf : _coefficients)
			buf = static_pointer_cast<Compute::Cuda::Buffer>(_ownerCtx->createBuffer(Compute::BufferAccess::None, size() * sizeof(float)));
	}

	PoissonStencil3D::~PoissonStencil3D()
	{
		for (auto& buf : _coefficients)
			_ownerCtx->release(buf);
	}

	void PoissonStencil3D::update(float h, float k, float o, skip_map_t skip)
	{
		using map_t = Eigen::Map<Eigen::VectorXf>;

		std::array<Eigen::VectorXf, 7> coeffs;
		for (auto& c : coeffs)
			c.resize(size());

		makePoissonStencil(
			_dim, h, k, o, map_t{ coeffs[Centre].data(), size() },
			map_t{ coeffs[XLeft].data(), size() }, map_t{ coeffs[XRight].data(), size() },
			map_t{ coeffs[YLeft].data(), size() }, map_t{ coeffs[YRight].data(), size() },
			map_t{ coeffs[ZLeft].data(), size() }, map_t{ coeffs[ZRight].data(), size() },
			skip);

		for (size_t i = 0; i < coeffs.size(); i++)
			_queue->write(_coefficients[i], coeffs[i].data(), true);
	}

	void PoissonStencil3D::update(float h, float k, float o, const Compute::Cuda::Buffer& skip)
	{
		VCL_CU_SAFE_CALL(MakePoissonStencil(
			gridSize(),
			blockSize(),
			0,
			*static_pointer_cast<Compute::Cuda::CommandQueue>(_queue),

			// Kernel parameters
			dim3(_dim.x(), _dim.y(), _dim.z()),
			h,
			k,
			o,
			view(),
			reinterpret_cast<const unsigned char*>(skip.devicePtr())));
	}

	PoissonStencil3DView PoissonStencil3D::view() const
	{
		const auto ptr = [this](Coefficient c) { return reinterpret_cast<float*>(_coefficients[c]->devicePtr()); };
		return { ptr(Centre), ptr(XLeft), ptr(XRight), ptr(YLeft), ptr(YRight), ptr(ZLeft), ptr(ZRight) };
	}

	dim3 PoissonStencil3D::blockSize() const
	{
		// Has to be multiple of 16 (memory alignment) and 32 (warp size)
		return { 8, 8, 4 };
	}

	dim3 PoissonStencil3D::gridSize() const
	{
		const dim3 block_size = blockSize();
		return {
			ceil(_dim.x(), block_size.x) / block_size.x,
			ceil(_dim.y(), block_size.y) / block_size.y,
			ceil(_dim.z(), block_size.z) / block_size.z
		};
	}
}
