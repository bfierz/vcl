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
#include <limits>
#include <vector>

//! What a solve reported
struct PoissonSolveResult
{
	int iterations;
	double residual;
};

//! Residual of a Poisson problem, computed in double precision
struct PoissonResidual
{
	//! ‖f − A·u‖₂ over the active cells
	double norm;

	//! Bound on the error of evaluating 'norm' in float: the L2 norm over the
	//! active cells of float epsilon times the sum of magnitudes of the terms.
	double floatRounding;

	//! How far a reported residual may be from 'norm'. Solvers work in float, and
	//! CG reports its recursively updated residual, which can drift from f − A·u
	//! by about the rounding of evaluating f − A·u.
	double tolerance() const { return 1e-3 * norm + 4 * floatRounding; }
};

/*!
 * \brief Residual ‖f − A·u‖₂ over the active cells of (k·Δ + o)·u = f.
 *
 * Applies the 7-point stencil straight from the problem definition, in double
 * precision, without the solvers' stencil builder: for an active cell i,
 * (A·u)_i = o·u_i + k/h² · Σ (u_n − u_i) over the neighbours n that exist on
 * the grid. Masked neighbours contribute their fixed value. Masked cells are
 * not part of the norm. A 1D or 2D grid passes 1 for the missing extents.
 */
template<typename Real>
PoissonResidual poissonResidual(
	unsigned int nx,
	unsigned int ny,
	unsigned int nz,
	double h,
	double k,
	double o,
	const Eigen::Matrix<Real, Eigen::Dynamic, 1>& u,
	const Eigen::Matrix<Real, Eigen::Dynamic, 1>& f,
	const std::vector<unsigned char>& skip)
{
	const double s = k / (h * h);
	const auto at = [&](unsigned int x, unsigned int y, unsigned int z) {
		return static_cast<Eigen::Index>((z * ny + y) * nx + x);
	};

	double sum = 0;
	double rounding = 0;
	for (unsigned int z = 0; z < nz; z++)
	{
		for (unsigned int y = 0; y < ny; y++)
		{
			for (unsigned int x = 0; x < nx; x++)
			{
				const auto i = at(x, y, z);
				if (skip[i] != 0)
					continue;

				const double ui = u(i);
				double laplace = 0;
				double magnitude = 0;
				const auto add = [&](Eigen::Index n) {
					laplace += double(u(n)) - ui;
					magnitude += std::abs(double(u(n))) + std::abs(ui);
				};
				if (x > 0)
					add(at(x - 1, y, z));
				if (x + 1 < nx)
					add(at(x + 1, y, z));
				if (y > 0)
					add(at(x, y - 1, z));
				if (y + 1 < ny)
					add(at(x, y + 1, z));
				if (z > 0)
					add(at(x, y, z - 1));
				if (z + 1 < nz)
					add(at(x, y, z + 1));

				const double r = double(f(i)) - (o * ui + s * laplace);
				sum += r * r;

				const double e = std::numeric_limits<float>::epsilon() * (std::abs(double(f(i))) + std::abs(o * ui) + std::abs(s) * magnitude);
				rounding += e * e;
			}
		}
	}

	return { std::sqrt(sum), std::sqrt(rounding) };
}
