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
#include <vcl/math/solver/poisson.h>
#include <vcl/math/ceil.h>

CUresult MakePoissonStencil(dim3 gridDim, dim3 blockDim, unsigned int dynamicSharedMemory, CUstream stream, dim3 dim, float h, float a, float offset, float* __restrict Ac, float* __restrict Ax_l, float* __restrict Ax_r, float* __restrict Ay_l, float* __restrict Ay_r, float* __restrict Az_l, float* __restrict Az_r, const unsigned char* __restrict skip);
CUresult ComputeInitialResidual(dim3 gridDim, dim3 blockDim, unsigned int dynamicSharedMemory, CUstream stream, const unsigned int X, const unsigned int Y, const unsigned int Z, const float* __restrict Ac, const float* __restrict Ax_l, const float* __restrict Ax_r, const float* __restrict Ay_l, const float* __restrict Ay_r, const float* __restrict Az_l, const float* __restrict Az_r, const float* __restrict rhs, const float* __restrict unknowns, float* __restrict residual, float* __restrict direction);
CUresult ComputeQ(dim3 gridDim, dim3 blockDim, unsigned int dynamicSharedMemory, CUstream stream, const unsigned int X, const unsigned int Y, const unsigned int Z, const float* __restrict Ac, const float* __restrict Ax_l, const float* __restrict Ax_r, const float* __restrict Ay_l, const float* __restrict Ay_r, const float* __restrict Az_l, const float* __restrict Az_r, const float* __restrict direction, float* __restrict q);

namespace Vcl::Mathematics::Solver::Cuda
{
	Poisson3DCgCtx::Poisson3DCgCtx(
		ref_ptr<Compute::Context> ctx,
		ref_ptr<Compute::CommandQueue> queue,
		const Eigen::Vector3ui& dim)
	: ConjugateGradientsContext(ctx, queue, dim.x() * dim.y() * dim.z())
	, _dim(dim)
	{
		// Create buffers
		size_t size = dim.x() * dim.y() * dim.z();

		for (auto& buf : _laplacian)
			buf = static_pointer_cast<Compute::Cuda::Buffer>(_ownerCtx->createBuffer(Compute::BufferAccess::None, size * sizeof(float)));
	}

	Poisson3DCgCtx::~Poisson3DCgCtx()
	{
		for (auto& buf : _laplacian)
			_ownerCtx->release(buf);

		_unknowns.release(*_ownerCtx);
		_rhs.release(*_ownerCtx);
	}

	void Poisson3DCgCtx::setData(map_t unknowns, const_map_t rhs)
	{
		_unknowns.mapHost(*_ownerCtx, unknowns.data(), size());
		_rhs.mapHost(*_ownerCtx, rhs.data(), size());

		_queue->write(_unknowns.device, unknowns.data(), true);
		_queue->write(_rhs.device, rhs.data(), true);

		_devX = _unknowns.device;
	}

	void Poisson3DCgCtx::setData(ref_ptr<Compute::Cuda::Buffer> unknowns, ref_ptr<Compute::Cuda::Buffer> rhs)
	{
		_unknowns.borrowDevice(*_ownerCtx, unknowns);
		_rhs.borrowDevice(*_ownerCtx, rhs);

		_devX = _unknowns.device;
	}

	void Poisson3DCgCtx::updatePoissonStencil(float h, float k, float o, Eigen::Map<const Eigen::Matrix<unsigned char, Eigen::Dynamic, 1>> skip)
	{
		using Vcl::Mathematics::Solver::makePoissonStencil;

		Eigen::VectorXf Ac{ _dim.x() * _dim.y() * _dim.z() };
		Eigen::VectorXf Ax_l{ _dim.x() * _dim.y() * _dim.z() };
		Eigen::VectorXf Ax_r{ _dim.x() * _dim.y() * _dim.z() };
		Eigen::VectorXf Ay_l{ _dim.x() * _dim.y() * _dim.z() };
		Eigen::VectorXf Ay_r{ _dim.x() * _dim.y() * _dim.z() };
		Eigen::VectorXf Az_l{ _dim.x() * _dim.y() * _dim.z() };
		Eigen::VectorXf Az_r{ _dim.x() * _dim.y() * _dim.z() };

		makePoissonStencil(
			_dim, h, k, o, map_t{ Ac.data(), Ac.size() },
			map_t{ Ax_l.data(), Ax_l.size() }, map_t{ Ax_r.data(), Ax_r.size() },
			map_t{ Ay_l.data(), Ay_l.size() }, map_t{ Ay_r.data(), Ay_r.size() },
			map_t{ Az_l.data(), Az_l.size() }, map_t{ Az_r.data(), Az_r.size() },
			skip);

		_queue->write(_laplacian[0], Ac.data(), true);
		_queue->write(_laplacian[1], Ax_l.data(), true);
		_queue->write(_laplacian[2], Ax_r.data(), true);
		_queue->write(_laplacian[3], Ay_l.data(), true);
		_queue->write(_laplacian[4], Ay_r.data(), true);
		_queue->write(_laplacian[5], Az_l.data(), true);
		_queue->write(_laplacian[6], Az_r.data(), true);
	}

	void Poisson3DCgCtx::updatePoissonStencil(float h, float k, float o, const Compute::Cuda::Buffer& skip)
	{
		// Compute block and grid size
		// Has to be multiple of 16 (memory alignment) and 32 (warp size)
		const dim3 block_size = { 8, 8, 4 };
		const dim3 grid_size = {
			ceil(_dim.x(), block_size.x) / block_size.x,
			ceil(_dim.y(), block_size.y) / block_size.y,
			ceil(_dim.z(), block_size.z) / block_size.z
		};

		VCL_CU_SAFE_CALL(MakePoissonStencil(
			grid_size,
			block_size,
			0,
			*static_pointer_cast<Compute::Cuda::CommandQueue>(_queue),

			// Kernel parameters
			dim3(_dim.x(), _dim.y(), _dim.z()),
			h,
			k,
			o,
			reinterpret_cast<float*>(_laplacian[0]->devicePtr()),
			reinterpret_cast<float*>(_laplacian[1]->devicePtr()),
			reinterpret_cast<float*>(_laplacian[2]->devicePtr()),
			reinterpret_cast<float*>(_laplacian[3]->devicePtr()),
			reinterpret_cast<float*>(_laplacian[4]->devicePtr()),
			reinterpret_cast<float*>(_laplacian[5]->devicePtr()),
			reinterpret_cast<float*>(_laplacian[6]->devicePtr()),
			reinterpret_cast<const unsigned char*>(skip.devicePtr())));
	}

	void Poisson3DCgCtx::computeInitialResidual()
	{
		// Compute block and grid size
		// Has to be multiple of 16 (memory alignment) and 32 (warp size)
		const dim3 block_size = { 8, 8, 4 };
		const dim3 grid_size = {
			ceil(_dim.x(), block_size.x) / block_size.x,
			ceil(_dim.y(), block_size.y) / block_size.y,
			ceil(_dim.z(), block_size.z) / block_size.z
		};

		VCL_CU_SAFE_CALL(ComputeInitialResidual(
			grid_size,
			block_size,
			0,
			*static_pointer_cast<Compute::Cuda::CommandQueue>(_queue),

			// Kernel parameters
			_dim.x(),
			_dim.y(),
			_dim.z(),
			reinterpret_cast<float*>(_laplacian[0]->devicePtr()),
			reinterpret_cast<float*>(_laplacian[1]->devicePtr()),
			reinterpret_cast<float*>(_laplacian[2]->devicePtr()),
			reinterpret_cast<float*>(_laplacian[3]->devicePtr()),
			reinterpret_cast<float*>(_laplacian[4]->devicePtr()),
			reinterpret_cast<float*>(_laplacian[5]->devicePtr()),
			reinterpret_cast<float*>(_laplacian[6]->devicePtr()),
			reinterpret_cast<float*>(_rhs.device->devicePtr()),
			reinterpret_cast<float*>(_unknowns.device->devicePtr()),
			reinterpret_cast<float*>(_devResidual->devicePtr()),
			reinterpret_cast<float*>(_devDirection->devicePtr())));
	}

	void Poisson3DCgCtx::computeQ()
	{
		// Compute block and grid size
		// Has to be multiple of 16 (memory alignment) and 32 (warp size)
		const dim3 block_size = { 8, 8, 4 };
		const dim3 grid_size = {
			ceil(_dim.x(), block_size.x) / block_size.x,
			ceil(_dim.y(), block_size.y) / block_size.y,
			ceil(_dim.z(), block_size.z) / block_size.z
		};

		VCL_CU_SAFE_CALL(ComputeQ(
			grid_size,
			block_size,
			0,
			*static_pointer_cast<Compute::Cuda::CommandQueue>(_queue),

			// Kernel parameters
			_dim.x(),
			_dim.y(),
			_dim.z(),
			reinterpret_cast<float*>(_laplacian[0]->devicePtr()),
			reinterpret_cast<float*>(_laplacian[1]->devicePtr()),
			reinterpret_cast<float*>(_laplacian[2]->devicePtr()),
			reinterpret_cast<float*>(_laplacian[3]->devicePtr()),
			reinterpret_cast<float*>(_laplacian[4]->devicePtr()),
			reinterpret_cast<float*>(_laplacian[5]->devicePtr()),
			reinterpret_cast<float*>(_laplacian[6]->devicePtr()),
			reinterpret_cast<float*>(_devDirection->devicePtr()),
			reinterpret_cast<float*>(_devQ->devicePtr())));
	}

	void Poisson3DCgCtx::finish(double* residual)
	{
		ConjugateGradientsContext::finish(residual);

		if (_unknowns.isHostMapped())
			_queue->read(_unknowns.host, _unknowns.device, true);
	}
}
