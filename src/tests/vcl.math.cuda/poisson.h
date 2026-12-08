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
#include "../vcl.math/poisson_problem.h"
#include "../vcl.math/poisson_residual.h"

// Google test
#include <gtest/gtest.h>

inline unsigned int createPoisson3DProblem(float& h, Eigen::VectorXf& rhs, Eigen::VectorXf& sol, std::vector<unsigned char>& boundary)
{
	return makePoisson3DProblem(16, h, rhs, sol, boundary);
}

extern Vcl::owner_ptr<Vcl::Compute::Cuda::Context> default_ctx;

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

	expectSolutionNear(lhs, sol, solution_tol);
	expectMaskedCellsUnchanged(lhs, initial, skip);

	return result;
}
