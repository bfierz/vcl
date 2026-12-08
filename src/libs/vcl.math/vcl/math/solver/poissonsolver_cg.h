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

// C++ standard library
#include <utility>

// VCL
#include <vcl/math/solver/conjugategradients.h>
#include <vcl/math/solver/eigenconjugategradientscontext.h>
#include <vcl/math/solver/poissonstencil.h>

namespace Vcl::Mathematics::Solver
{
	/*!
	 * \brief Conjugate gradients context for the Poisson problem (k·Δ + o)·u = f on an N-dimensional grid.
	 *
	 * Masked cells keep their value: their residual and their entry of A·d are zero.
	 */
	template<typename Real, int N>
	class PoissonCgCtx : public EigenCgBaseContext<Real, Eigen::Dynamic>
	{
		using real_t = Real;
		using stencil_t = PoissonStencil<Real, N>;
		using vector_t = typename stencil_t::vector_t;
		using map_t = Eigen::Map<vector_t>;

	public:
		explicit PoissonCgCtx(typename stencil_t::dim_t dim)
		: PoissonCgCtx{ stencil_t{ dim } }
		{
		}

	public:
		void setData(map_t unknowns, map_t rhs)
		{
			this->setX(unknowns);
			new (&_rhs) map_t(rhs);
		}

		void updatePoissonStencil(real_t h, real_t k, real_t o, typename stencil_t::skip_t skip)
		{
			_stencil.update(h, k, o, skip);
		}

	public:
		// d = r = b - A*x
		void computeInitialResidual() override
		{
			const auto& Ac = _stencil.centre();
			const auto& x = this->_x;

			// r = (b - A x)
			_stencil.forEachCell(x, [&](Eigen::Index index, real_t q) {
				this->_res[index] = (Ac[index] != 0) ? (_rhs[index] - (Ac[index] * x[index] + q)) : 0;
			});

			this->_dir = this->_res;
		}

		// q = A*d
		void computeQ() override
		{
			const auto& Ac = _stencil.centre();
			const auto& d = this->_dir;

			_stencil.forEachCell(d, [&](Eigen::Index index, real_t q) {
				this->_q[index] = (Ac[index] != 0) ? (Ac[index] * d[index] + q) : 0;
			});
		}

	private:
		explicit PoissonCgCtx(stencil_t stencil)
		: EigenCgBaseContext<Real, Eigen::Dynamic>{ static_cast<size_t>(stencil.size()) }
		, _stencil{ std::move(stencil) }
		, _rhs{ nullptr, _stencil.size() }
		{
		}

		//! Stencil of the problem
		stencil_t _stencil;

		//! Right-hand side
		map_t _rhs;
	};
}
