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

// C++ standard library
#include <type_traits>
#include <utility>

// VCL
#include <vcl/compute/cuda/buffer.h>
#include <vcl/compute/cuda/context.h>
#include <vcl/compute/commandqueue.h>

namespace Vcl::Mathematics::Solver::Cuda
{
	//! How the caller passed a vector of a CUDA Poisson solver
	enum class PoissonVectorBinding
	{
		//! No data was set yet
		None,

		//! The caller passed host memory. The context borrows it and owns the
		//! device buffer it allocated as a working copy.
		HostMapped,

		//! The caller passed a device buffer. The context borrows it, and there
		//! is no host memory.
		BorrowedDevice
	};

	//! \brief One vector of a CUDA Poisson solver (unknowns or right-hand side)
	//!
	//! \tparam T `float` for the unknowns, `const float` for the right-hand side
	template<typename T>
	struct PoissonVector
	{
		//! Device buffer the solver works on
		ref_ptr<Compute::Cuda::Buffer> device;

		//! Host memory the caller passed in, nullptr unless the vector is host-mapped
		T* host{ nullptr };

		//! How the caller passed the vector
		PoissonVectorBinding binding{ PoissonVectorBinding::None };

		//! \returns True if the caller passed host memory
		bool isHostMapped() const { return binding == PoissonVectorBinding::HostMapped; }

		//! \returns True if the context allocated `device` and must release it.
		//!          Only host-mapped vectors get a device buffer of their own.
		bool ownsDevice() const { return isHostMapped(); }

		//! Use host memory, with a device buffer the context allocated
		void mapHost(Compute::Context& ctx, T* data, size_t size)
		{
			release(ctx);
			device = static_pointer_cast<Compute::Cuda::Buffer>(ctx.createBuffer(Compute::BufferAccess::None, size * sizeof(std::remove_const_t<T>)));
			host = data;
			binding = PoissonVectorBinding::HostMapped;
		}

		//! Use the caller's device buffer
		void borrowDevice(Compute::Context& ctx, ref_ptr<Compute::Cuda::Buffer> buffer)
		{
			release(ctx);
			device = buffer;
			binding = PoissonVectorBinding::BorrowedDevice;
		}

		//! Release the device buffer if the context owns it, and forget the data
		void release(Compute::Context& ctx)
		{
			if (ownsDevice() && device)
				ctx.release(device);
			device = nullptr;
			host = nullptr;
			binding = PoissonVectorBinding::None;
		}
	};

	//! \brief The unknowns and the right-hand side of a CUDA Poisson solver
	//!
	//! Binds both vectors the way the caller passed them, and releases the
	//! device buffers it owns.
	class PoissonVectors
	{
	public:
		PoissonVectors(ref_ptr<Compute::Context> ctx, ref_ptr<Compute::CommandQueue> queue)
		: _ownerCtx(std::move(ctx))
		, _queue(std::move(queue))
		{
		}
		~PoissonVectors()
		{
			_unknowns.release(*_ownerCtx);
			_rhs.release(*_ownerCtx);
		}

		PoissonVectors(const PoissonVectors&) = delete;
		PoissonVectors& operator=(const PoissonVectors&) = delete;

		//! Use host memory of 'size' floats each, and upload it to device buffers the solver owns
		void setData(float* unknowns, const float* rhs, size_t size)
		{
			_unknowns.mapHost(*_ownerCtx, unknowns, size);
			_rhs.mapHost(*_ownerCtx, rhs, size);

			_queue->write(_unknowns.device, unknowns, true);
			_queue->write(_rhs.device, rhs, true);
		}

		//! Use the caller's device buffers
		void setData(ref_ptr<Compute::Cuda::Buffer> unknowns, ref_ptr<Compute::Cuda::Buffer> rhs)
		{
			_unknowns.borrowDevice(*_ownerCtx, std::move(unknowns));
			_rhs.borrowDevice(*_ownerCtx, std::move(rhs));
		}

		//! Copy the unknowns back to the host memory passed to 'setData', if any
		void copyUnknownsToHost()
		{
			if (_unknowns.isHostMapped())
				_queue->read(_unknowns.host, _unknowns.device, true);
		}

		const PoissonVector<float>& unknowns() const { return _unknowns; }
		const PoissonVector<const float>& rhs() const { return _rhs; }

	private:
		//! Context owning the device buffers
		ref_ptr<Compute::Context> _ownerCtx;

		//! Queue uploading and reading back the vectors
		ref_ptr<Compute::CommandQueue> _queue;

		//! Unknowns (solution vector)
		PoissonVector<float> _unknowns;

		//! Right-hand side
		PoissonVector<const float> _rhs;
	};
}
