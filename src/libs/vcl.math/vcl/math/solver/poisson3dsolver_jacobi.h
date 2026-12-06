/*
 * This file is part of the Visual Computing Library (VCL) release under the
 * MIT license.
 *
 * Copyright (c) 2014-2016 Basil Fierz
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
#include <array>
#include <cmath>

// VCL
#include <vcl/math/solver/jacobi.h>
#include <vcl/math/solver/poisson.h>

namespace Vcl::Mathematics::Solver
{
	template<typename Real>
	class Poisson3DJacobiCtx : public JacobiContext
	{
		using real_t = Real;
		using vector_t = Eigen::Matrix<real_t, Eigen::Dynamic, 1>;
		using map_t = Eigen::Map<vector_t>;

	public:
		Poisson3DJacobiCtx(Eigen::Vector3ui dim)
		: _dim(dim)
		, _unknowns(nullptr, dim.x() * dim.y() * dim.z())
		, _rhs(nullptr, dim.x() * dim.y() * dim.z())
		{
			_next.setZero(dim.x() * dim.y() * dim.z());
			for (auto& A : _laplacian)
			{
				A.resize(_dim.x() * _dim.y() * _dim.z());
			}
		}

	public:
		void setData(map_t unknowns, map_t rhs)
		{
			new (&_unknowns) map_t(unknowns);
			new (&_rhs) map_t(rhs);
		}

		void updatePoissonStencil(real_t h, real_t k, real_t o, Eigen::Map<const Eigen::Matrix<unsigned char, Eigen::Dynamic, 1>> skip)
		{
			auto& Ac = _laplacian[0];
			auto& Ax_l = _laplacian[1];
			auto& Ax_r = _laplacian[2];
			auto& Ay_l = _laplacian[3];
			auto& Ay_r = _laplacian[4];
			auto& Az_l = _laplacian[5];
			auto& Az_r = _laplacian[6];

			makePoissonStencil(
				_dim, h, k, o, map_t{ Ac.data(), Ac.size() },
				map_t{ Ax_l.data(), Ax_l.size() }, map_t{ Ax_r.data(), Ax_r.size() },
				map_t{ Ay_l.data(), Ay_l.size() }, map_t{ Ay_r.data(), Ay_r.size() },
				map_t{ Az_l.data(), Az_l.size() }, map_t{ Az_r.data(), Az_r.size() },
				skip);
		}

	public:
		int size() const override
		{
			return _dim.x() * _dim.y() * _dim.z();
		}

	public:
		//
		void precompute() override
		{
			_hasError = false;
		}

		// A x = b
		// -> A = D + R
		// -> x^{n+1} = D^-1 (b - R x^{n})
		void updateSolution() override
		{
			auto X = static_cast<const ptrdiff_t>(_dim.x());
			auto Y = static_cast<const ptrdiff_t>(_dim.y());
			auto Z = static_cast<const ptrdiff_t>(_dim.z());

			const auto& Ac = _laplacian[0];

			auto& unknowns = _unknowns;
			auto& rhs = _rhs;

			// x^{n+1} = D^-1 (b - R x^{n})
			//                -------------
			//                      q
			ptrdiff_t index = 0;
			for (ptrdiff_t sz = 0; sz < Z; sz++)
			{
				for (ptrdiff_t sy = 0; sy < Y; sy++)
				{
					for (ptrdiff_t sx = 0; sx < X; sx++, index++)
					{
						const float q = neighbourSum(index, sx, sy, sz);
						_next[index] = (Ac[index] != 0) ? (rhs[index] - q) / Ac[index] : unknowns[index];
					}
				}
			}

			unknowns = _next;
			_hasError = false;
		}

		//! \returns The residual |b - A x| over the active cells of the current solution
		double computeError() override
		{
			if (!_hasError)
			{
				_error = residualNorm();
				_hasError = true;
			}
			return _error;
		}

		//! Ends the solver and writes the residual of the solution
		void finish(double* residual) override
		{
			if (residual)
				*residual = computeError();
		}

	private:
		//! Sum of the neighbour terms of the stencil at a cell, R x^{n}.
		//! A missing neighbour on the grid edge counts as zero.
		float neighbourSum(ptrdiff_t index, ptrdiff_t sx, ptrdiff_t sy, ptrdiff_t sz) const
		{
			auto X = static_cast<ptrdiff_t>(_dim.x());
			auto Y = static_cast<ptrdiff_t>(_dim.y());
			auto Z = static_cast<ptrdiff_t>(_dim.z());

			const auto& unknowns = _unknowns;
			const auto& Ax_l = _laplacian[1];
			const auto& Ax_r = _laplacian[2];
			const auto& Ay_l = _laplacian[3];
			const auto& Ay_r = _laplacian[4];
			const auto& Az_l = _laplacian[5];
			const auto& Az_r = _laplacian[6];

			float q = 0;
			if (sx > 0)
				q += unknowns[index - 1] * Ax_l[index];
			if (sx < X - 1)
				q += unknowns[index + 1] * Ax_r[index];
			if (sy > 0)
				q += unknowns[index - X] * Ay_l[index];
			if (sy < Y - 1)
				q += unknowns[index + X] * Ay_r[index];
			if (sz > 0)
				q += unknowns[index - X * Y] * Az_l[index];
			if (sz < Z - 1)
				q += unknowns[index + X * Y] * Az_r[index];
			return q;
		}

		//! \returns The residual |b - A x| over the active cells
		double residualNorm() const
		{
			auto X = static_cast<ptrdiff_t>(_dim.x());
			auto Y = static_cast<ptrdiff_t>(_dim.y());
			auto Z = static_cast<ptrdiff_t>(_dim.z());

			const auto& Ac = _laplacian[0];
			const auto& unknowns = _unknowns;
			const auto& rhs = _rhs;

			double acc = 0;
			ptrdiff_t index = 0;
			for (ptrdiff_t sz = 0; sz < Z; sz++)
			{
				for (ptrdiff_t sy = 0; sy < Y; sy++)
				{
					for (ptrdiff_t sx = 0; sx < X; sx++, index++)
					{
						if (Ac[index] != 0)
						{
							const float e = rhs[index] - (Ac[index] * unknowns[index] + neighbourSum(index, sx, sy, sz));
							acc += double(e) * double(e);
						}
					}
				}
			}

			return std::sqrt(acc);
		}

	private:
		//! Dimensions of the grid
		Eigen::Vector3ui _dim;

		//! Residual of the current solution, valid while _hasError is set
		double _error{ 0 };
		bool _hasError{ false };

		//! Laplacian matrix (center, x(l/r), y(l/r), z(l/r))
		std::array<vector_t, 7> _laplacian;

		//! Left-hand side
		map_t _unknowns;

		//! Right-hand side
		map_t _rhs;

		//! Temporary buffer for the updated solution
		vector_t _next;
	};
}
