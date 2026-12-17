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
#pragma once

// VCL configuration
#include <vcl/config/global.h>
#include <vcl/config/eigen.h>
#include <vcl/config/cuda.h>

// C++ standard library
#include <array>

// CUDA
#include <cuda_runtime.h>

// VCL
#include <vcl/compute/cuda/buffer.h>
#include <vcl/compute/commandqueue.h>
#include <vcl/compute/context.h>
#include <vcl/math/solver/cuda/poissonstencil3dview.h>

namespace Vcl::Mathematics::Solver::Cuda
{
	/*!
	 * \brief Stencil of the 3D Poisson problem (k·Δ + o)·u = f on the device
	 *
	 * Owns one device buffer per coefficient, each with one float per grid cell.
	 * The CUDA Poisson contexts share it.
	 */
	class PoissonStencil3D
	{
	public:
		using skip_map_t = Eigen::Map<const Eigen::Matrix<unsigned char, Eigen::Dynamic, 1>>;

		PoissonStencil3D(
			ref_ptr<Compute::Context> ctx,
			ref_ptr<Compute::CommandQueue> queue,
			const Eigen::Vector3ui& dim);
		~PoissonStencil3D();

		PoissonStencil3D(const PoissonStencil3D&) = delete;
		PoissonStencil3D& operator=(const PoissonStencil3D&) = delete;

		//! \returns The dimensions of the grid
		const Eigen::Vector3ui& dim() const { return _dim; }

		//! \returns The number of grid cells
		int size() const { return static_cast<int>(_dim.x() * _dim.y() * _dim.z()); }

		//! \brief Build the stencil on the host and upload it
		//! \param h Grid spacing
		//! \param k Stencil scale
		//! \param o Diagonal shift
		//! \param skip Skip mask, one entry per cell
		void update(float h, float k, float o, skip_map_t skip);

		//! \brief Build the stencil on the device
		//! \param h Grid spacing
		//! \param k Stencil scale
		//! \param o Diagonal shift
		//! \param skip Skip mask on the device, one byte per cell
		void update(float h, float k, float o, const Compute::Cuda::Buffer& skip);

		//! \returns The coefficient buffers in the order Ac, Ax_l, Ax_r, Ay_l, Ay_r, Az_l, Az_r
		const std::array<ref_ptr<Compute::Cuda::Buffer>, 7>& coefficients() const { return _coefficients; }

		//! \returns The device pointers of the coefficients, to pass to a kernel
		PoissonStencil3DView view() const;

		//! \returns The thread block size of the kernels working on the grid
		dim3 blockSize() const;

		//! \returns The number of thread blocks covering the grid
		dim3 gridSize() const;

	private:
		//! Slots of the coefficient buffers
		enum Coefficient
		{
			Centre,
			XLeft,
			XRight,
			YLeft,
			YRight,
			ZLeft,
			ZRight
		};

		//! Context owning the buffers
		ref_ptr<Compute::Context> _ownerCtx;

		//! Queue uploading and building the stencil
		ref_ptr<Compute::CommandQueue> _queue;

		//! Dimensions of the grid
		Eigen::Vector3ui _dim;

		//! Coefficient buffers, indexed by Coefficient
		std::array<ref_ptr<Compute::Cuda::Buffer>, 7> _coefficients;
	};
}
