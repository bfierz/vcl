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
#include <vector>

// Manufactured solution u = x^2 + y^2 + z^2 + 1 on [0, 1]^3. It is nonzero on the whole
// Dirichlet boundary, and the 7-point stencil is exact for quadratics, so the discrete
// solution equals u at every cell. The skip mask masks the outermost layer. The initial
// guess 'lhs' holds u on the masked cells and zero on the active cells.
inline void createPoisson3DDirichletProblem(unsigned int nr_pts, float& h, Eigen::VectorXf& rhs, Eigen::VectorXf& sol, Eigen::VectorXf& lhs, std::vector<unsigned char>& skip)
{
	// Domain [0, 1] x [0, 1] x [0, 1]
	h = 1.0f / static_cast<float>(nr_pts - 1);

	const auto n = static_cast<Eigen::VectorXf::Index>(nr_pts);
	rhs.setZero(n * n * n);
	sol.setZero(n * n * n);
	lhs.setZero(n * n * n);
	skip.assign(n * n * n, 0);
	for (Eigen::VectorXf::Index k = 0; k < n; k++)
	{
		for (Eigen::VectorXf::Index j = 0; j < n; j++)
		{
			for (Eigen::VectorXf::Index i = 0; i < n; i++)
			{
				const auto idx = k * n * n + j * n + i;
				const float x = i * h;
				const float y = j * h;
				const float z = k * h;
				sol(idx) = x * x + y * y + z * z + 1;

				// rhs = -Laplace(u)
				rhs(idx) = -6;

				if (i == 0 || i == n - 1 || j == 0 || j == n - 1 || k == 0 || k == n - 1)
				{
					skip[idx] = 1;
					lhs(idx) = sol(idx);
				}
			}
		}
	}
}

// The problem from createPoisson3DDirichletProblem with an obstacle: a box of masked
// cells inside the grid, holding u. Active cells lie between the obstacle and the
// grid edge on every side. The box has different extents along each axis, so mixing
// up two axes moves it. The stencil is still exact for u, so the discrete solution
// equals u at every cell. Needs nr_pts >= 8.
inline void createPoisson3DObstacleProblem(unsigned int nr_pts, float& h, Eigen::VectorXf& rhs, Eigen::VectorXf& sol, Eigen::VectorXf& lhs, std::vector<unsigned char>& skip)
{
	createPoisson3DDirichletProblem(nr_pts, h, rhs, sol, lhs, skip);

	const auto n = static_cast<Eigen::VectorXf::Index>(nr_pts);
	for (Eigen::VectorXf::Index k = n / 4; k < 3 * n / 4; k++)
	{
		for (Eigen::VectorXf::Index j = 3 * n / 8; j < 3 * n / 4; j++)
		{
			for (Eigen::VectorXf::Index i = n / 4; i < n / 2; i++)
			{
				const auto idx = k * n * n + j * n + i;
				skip[idx] = 1;
				lhs(idx) = sol(idx);
			}
		}
	}
}
