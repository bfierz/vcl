/*
 * This file is part of the Visual Computing Library (VCL) release under the
 * MIT license.
 *
 * Copyright (c) 2014-2015 Basil Fierz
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
#include <vcl/math/solver/conjugategradients.h>

// Select the reduction method
#define VCL_MATH_CG_CUDA_SHUFFLE_ATOMICS 1
#define VCL_MATH_CG_CUDA_SHUFFLE 0
#define VCL_MATH_CG_CUDA_BASIC 0

#ifdef VCL_CUDA_SUPPORT
namespace Vcl::Mathematics::Solver::Cuda
{
	class ConjugateGradientsContext : public Vcl::Mathematics::Solver::ConjugateGradientsContext
	{
	public:
		ConjugateGradientsContext(ref_ptr<Compute::Context> ctx, ref_ptr<Compute::CommandQueue> queue, int size);
		~ConjugateGradientsContext() override;

	public:
		int size() const override;

	public:
		virtual void setX(ref_ptr<Compute::Buffer> x);

	public:
		// d = r = b - A*x
		void computeInitialResidual() override = 0;

		// q = A*d
		void computeQ() override = 0;

		// d_r = dot(r, r)
		// d_g = dot(d, q)
		// d_b = dot(r, q)
		// d_a = dot(q, q)
		void reduceVectors() override;

		// alpha = d_r / d_g;
		// beta = (d_r - 2.0f * alpha * d_b + alpha * alpha * d_a) / d_r;
		// x = x + alpha * d
		// r = r - alpha * q
		// d = r + beta * d
		void updateVectors() override;

		//! Reads the reductions of the last iteration back from the device
		//! \returns The residual ‖f − A·u‖₂ over the active cells, sqrt(abs(beta * d_r))
		double computeError() override;

		//! Called after the last iteration. Writes the residual of the solution
		void finish(double* residual = nullptr) override;

	protected:
		ref_ptr<Compute::Context> context() { return _ownerCtx; }

	private:
		//! Allocate internal memory structures
		void init();

		//! Free internal memory structures
		void destroy();

	protected:
		// Device context
		ref_ptr<Compute::Context> _ownerCtx;

		//! Commandqueue the execution uses
		ref_ptr<Compute::CommandQueue> _queue;

		std::array<ref_ptr<Compute::Cuda::Buffer>, 2> _reduceBuffersR;
		std::array<ref_ptr<Compute::Cuda::Buffer>, 2> _reduceBuffersG;
		std::array<ref_ptr<Compute::Cuda::Buffer>, 2> _reduceBuffersB;
		std::array<ref_ptr<Compute::Cuda::Buffer>, 2> _reduceBuffersA;

		float* _hostR;
		float* _hostG;
		float* _hostB;
		float* _hostA;

	private: // Problem configuration
		unsigned int _size;

	protected:
		ref_ptr<Compute::Cuda::Buffer> _devX;
		ref_ptr<Compute::Cuda::Buffer> _devDirection;
		ref_ptr<Compute::Cuda::Buffer> _devQ;
		ref_ptr<Compute::Cuda::Buffer> _devResidual;

	protected:
		//! Residual to reduce for the CG solver
		//ref_ptr<Compute::Cuda::Buffer> _cgResidual;

		//! Update direction for the CG solver
		//ref_ptr<Compute::Cuda::Buffer> _cgDirection;
	};
}
#endif // VCL_CUDA_SUPPORT
