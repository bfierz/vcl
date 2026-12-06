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

// VCL
#include <vcl/compute/cuda/commandqueue.h>
#include <vcl/compute/cuda/context.h>
#include <vcl/compute/cuda/device.h>
#include <vcl/compute/cuda/platform.h>
#include <vcl/math/math.h>

// Google test
#include <gtest/gtest.h>

inline unsigned int createPoisson3DProblem(float& h, Eigen::VectorXf& rhs, Eigen::VectorXf& sol, std::vector<unsigned char>& boundary)
{
	using Vcl::Mathematics::pi;

	// Number of points
	unsigned int nr_pts = 16;

	// Domain [0, 1] x [0, 1] x [0, 1]
	h = 1.0f / static_cast<float>(nr_pts - 1);

	// Right-hand side and exact solution of the poisson problem
	rhs.setZero(nr_pts * nr_pts * nr_pts);
	sol.setZero(nr_pts * nr_pts * nr_pts);
	boundary.assign(nr_pts * nr_pts * nr_pts, 0);
	for (Eigen::VectorXf::Index k = 0; k < static_cast<Eigen::VectorXf::Index>(nr_pts); k++)
	{
		for (Eigen::VectorXf::Index j = 0; j < static_cast<Eigen::VectorXf::Index>(nr_pts); j++)
		{
			for (Eigen::VectorXf::Index i = 0; i < static_cast<Eigen::VectorXf::Index>(nr_pts); i++)
			{
				float x = 0 + i * h;
				float y = 0 + j * h;
				float z = 0 + k * h;
				sol(k * nr_pts * nr_pts + j * nr_pts + i) = sin(pi<float>() * x) * sin(pi<float>() * y) * sin(pi<float>() * z);
				rhs(k * nr_pts * nr_pts + j * nr_pts + i) = 3 * pi<float>() * pi<float>() * sin(pi<float>() * x) * sin(pi<float>() * y) * sin(pi<float>() * z);

				if (i == 0 || i == nr_pts - 1 || j == 0 || j == nr_pts - 1 || k == 0 || k == nr_pts - 1)
					boundary[k * nr_pts * nr_pts + j * nr_pts + i] = 1;
			}
		}
	}

	return nr_pts;
}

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

extern Vcl::owner_ptr<Vcl::Compute::Cuda::Context> default_ctx;

// Turns a problem with rhs = -Laplace(sol) into one for (k * Laplace + o) * sol = rhs.
// Masked cells get a nonzero right-hand side that the solver has to ignore.
inline void shiftPoissonProblem(float k, float o, Eigen::VectorXf& rhs, const Eigen::VectorXf& sol, const std::vector<unsigned char>& skip)
{
	for (Eigen::VectorXf::Index i = 0; i < rhs.size(); i++)
	{
		if (skip[i] != 0)
			rhs(i) = 1;
		else
			rhs(i) = -k * rhs(i) + o * sol(i);
	}
}

template<typename Solver, typename Ctx, typename Dim>
void runPoissonTest(Dim dim, float h, Eigen::VectorXf& lhs, Eigen::VectorXf& rhs, const Eigen::VectorXf& sol, const std::vector<unsigned char>& skip, int max_iters, float eps, float k = -1, float o = 0)
{
	using namespace Vcl::Compute::Cuda;

	const Eigen::VectorXf initial = lhs;

	auto queue = default_ctx->defaultQueue();

	Eigen::Map<Eigen::VectorXf> x(lhs.data(), lhs.size());
	Eigen::Map<const Eigen::VectorXf> y(rhs.data(), rhs.size());

	Ctx ctx{ default_ctx, queue, dim };
	ctx.updatePoissonStencil(h, k, o, { skip.data(), (int64_t)skip.size() });
	ctx.setData(x, y);

	// Execute the poisson solver
	Solver solver;
	//solver.setIterationChunkSize(max_iters);
	solver.setMaxIterations(max_iters);

	double residual = 0;
	solver.solve(&ctx, &residual);

	// Check for the solution
	Eigen::VectorXf err;
	err.setZero(sol.size());
	for (Eigen::VectorXf::Index i = 0; i < sol.size(); i++)
	{
		err(i) = fabs(lhs(i) - sol(i));
	}

	Eigen::VectorXf::Index max_err_idx;
	EXPECT_LE(err.maxCoeff(&max_err_idx), eps) << "Maximum error at index " << max_err_idx;

	// Masked cells keep their initial value
	for (Eigen::VectorXf::Index i = 0; i < lhs.size(); i++)
	{
		if (skip[i] != 0)
			EXPECT_EQ(lhs(i), initial(i)) << "Masked cell " << i << " changed";
	}
}