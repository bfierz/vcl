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

// Tests
#include "../vcl.math/poisson_residual.h"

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

/*!
 * Solves the problem in place of 'lhs', and checks that the reported residual is
 * ‖f − A·u‖₂ of the returned solution. 'precision' is the solver's eps; 0 keeps
 * the solver's default.
 */
template<typename Solver, typename Ctx>
PoissonSolveResult solvePoisson(Eigen::Vector3ui dim, float h, float k, float o, Eigen::VectorXf& lhs, Eigen::VectorXf& rhs, const std::vector<unsigned char>& skip, int max_iters, double precision = 0)
{
	using namespace Vcl::Compute::Cuda;

	auto queue = default_ctx->defaultQueue();

	Eigen::Map<Eigen::VectorXf> x(lhs.data(), lhs.size());
	Eigen::Map<const Eigen::VectorXf> y(rhs.data(), rhs.size());

	Ctx ctx{ default_ctx, queue, dim };
	ctx.updatePoissonStencil(h, k, o, { skip.data(), (int64_t)skip.size() });
	ctx.setData(x, y);

	// Execute the poisson solver
	Solver solver;
	solver.setMaxIterations(max_iters);
	if (precision > 0)
		solver.setPrecision(precision);

	double residual = -1;
	solver.solve(&ctx, &residual);

	// The reported residual is the one of the returned solution
	const auto expected = poissonResidual(dim.x(), dim.y(), dim.z(), h, k, o, lhs, rhs, skip);
	EXPECT_NEAR(residual, expected.norm, expected.tolerance()) << "Reported residual";

	return { solver.nrIterations(), residual };
}

/*!
 * Solves the problem with solvePoisson, then checks the solution against 'sol'
 * to within 'solution_tol' and that masked cells kept their initial value.
 */
template<typename Solver, typename Ctx>
PoissonSolveResult runPoissonTest(Eigen::Vector3ui dim, float h, Eigen::VectorXf& lhs, Eigen::VectorXf& rhs, const Eigen::VectorXf& sol, const std::vector<unsigned char>& skip, int max_iters, float solution_tol, float k = -1, float o = 0, double precision = 0)
{
	const Eigen::VectorXf initial = lhs;

	const auto result = solvePoisson<Solver, Ctx>(dim, h, k, o, lhs, rhs, skip, max_iters, precision);

	// Check for the solution
	Eigen::VectorXf err;
	err.setZero(sol.size());
	for (Eigen::VectorXf::Index i = 0; i < sol.size(); i++)
	{
		err(i) = fabs(lhs(i) - sol(i));
	}

	Eigen::VectorXf::Index max_err_idx;
	EXPECT_LE(err.maxCoeff(&max_err_idx), solution_tol) << "Maximum error at index " << max_err_idx;

	// Masked cells keep their initial value
	for (Eigen::VectorXf::Index i = 0; i < lhs.size(); i++)
	{
		if (skip[i] != 0)
		{
			EXPECT_EQ(lhs(i), initial(i)) << "Masked cell " << i << " changed";
		}
	}

	return result;
}