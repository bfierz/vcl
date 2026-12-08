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
#include <cmath>
#include <optional>

// VCL
#include <vcl/math/solver/jacobi.h>
#include <vcl/math/solver/poissonstencil.h>

namespace Vcl::Mathematics::Solver
{
	/*!
	 * \brief Jacobi context for the Poisson problem (k·Δ + o)·u = f on an N-dimensional grid.
	 *
	 * Masked cells keep their value. The residual is ‖f − A·u‖₂ over the active cells.
	 */
	template<typename Real, int N>
	class PoissonJacobiCtx : public JacobiContext
	{
		using real_t = Real;
		using stencil_t = PoissonStencil<Real, N>;
		using vector_t = typename stencil_t::vector_t;
		using map_t = Eigen::Map<vector_t>;

	public:
		explicit PoissonJacobiCtx(typename stencil_t::dim_t dim)
		: _stencil{ dim }
		, _unknowns{ nullptr, _stencil.size() }
		, _rhs{ nullptr, _stencil.size() }
		{
			_next.setZero(_stencil.size());
		}

	public:
		void setData(map_t unknowns, map_t rhs)
		{
			new (&_unknowns) map_t(unknowns);
			new (&_rhs) map_t(rhs);
		}

		void updatePoissonStencil(real_t h, real_t k, real_t o, typename stencil_t::skip_t skip)
		{
			_stencil.update(h, k, o, skip);
		}

	public:
		int size() const override
		{
			return static_cast<int>(_stencil.size());
		}

	public:
		void precompute() override
		{
			_residual.reset();
		}

		// A x = b
		// -> A = D + R
		// -> x^{n+1} = D^-1 (b - R x^{n})
		void updateSolution() override
		{
			const auto& Ac = _stencil.centre();

			// x^{n+1} = D^-1 (b - R x^{n})
			//                -------------
			//                      q
			_stencil.forEachCell(_unknowns, [&](Eigen::Index index, real_t q) {
				_next[index] = (Ac[index] != 0) ? (_rhs[index] - q) / Ac[index] : _unknowns[index];
			});

			_unknowns = _next;
			_residual.reset();
		}

		//! \returns The residual ‖f − A·u‖₂ over the active cells of the current solution
		double computeError() override
		{
			if (!_residual)
				_residual = residualNorm();
			return *_residual;
		}

		//! Ends the solver and writes the residual of the solution
		void finish(double* residual) override
		{
			if (residual != nullptr)
				*residual = computeError();
		}

	private:
		//! \returns The residual ‖f − A·u‖₂ over the active cells
		real_t residualNorm() const
		{
			const auto& Ac = _stencil.centre();

			real_t acc = 0;
			_stencil.forEachCell(_unknowns, [&](Eigen::Index index, real_t q) {
				if (Ac[index] != 0)
				{
					const real_t e = _rhs[index] - (Ac[index] * _unknowns[index] + q);
					acc += e * e;
				}
			});

			return std::sqrt(acc);
		}

		//! Stencil of the problem
		stencil_t _stencil;

		//! Residual of the current solution, once computed
		std::optional<real_t> _residual;

		//! Unknowns u, updated in place
		map_t _unknowns;

		//! Right-hand side
		map_t _rhs;

		//! Temporary buffer for the updated solution
		vector_t _next;
	};
}
