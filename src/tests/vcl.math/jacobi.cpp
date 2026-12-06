/*
 * This file is part of the Visual Computing Library (VCL) release under the
 * MIT license.
 *
 * Copyright (c) 2018 Basil Fierz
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

// VCL configuration
#include <vcl/config/global.h>
#include <vcl/config/eigen.h>

// C++ standard library
#include <random>

// Include the relevant parts from the library
#include <vcl/math/solver/jacobi.h>
#include <vcl/math/solver/eigenjacobicontext.h>

VCL_BEGIN_EXTERNAL_HEADERS
// Google test
#include <gtest/gtest.h>
VCL_END_EXTERNAL_HEADERS

TEST(Jacobi, Identity)
{
	using namespace Vcl::Mathematics::Solver;

	Eigen::MatrixXf A = Eigen::MatrixXf::Identity(10, 10);
	Eigen::VectorXf b = Eigen::VectorXf::Ones(10);
	Eigen::VectorXf x = Eigen::VectorXf::Zero(10);
	for (int i = 0; i < 10; i++)
		b[i] = static_cast<float>(i + 1);

	EigenJacobiContext<Eigen::MatrixXf> ctx{ &A, &b };

	Eigen::Map<Eigen::VectorXf> mx{ x.data(), x.size() };
	ctx.setX(mx);

	Jacobi solver;
	solver.setMaxIterations(10);

	double residual = 0;
	solver.solve(&ctx, &residual);

	EXPECT_DOUBLE_EQ(residual, 0.0);
}

TEST(Jacobi, ReportsResidualNormBelowPrecision)
{
	using namespace Vcl::Mathematics::Solver;

	// Diagonally dominant, so Jacobi converges, a little faster than halving the error each step
	const int n = 8;
	Eigen::MatrixXd A = Eigen::MatrixXd::Zero(n, n);
	Eigen::VectorXd b(n);
	for (int i = 0; i < n; i++)
	{
		A(i, i) = 4;
		if (i > 0)
			A(i, i - 1) = -1;
		if (i < n - 1)
			A(i, i + 1) = -1;
		b(i) = i + 1;
	}
	Eigen::VectorXd x = Eigen::VectorXd::Zero(n);

	EigenJacobiContext<Eigen::MatrixXd> ctx{ &A, &b };
	ctx.setX({ x.data(), x.size() });

	const int max_iters = 100;
	const double eps = 1e-6;

	Jacobi solver;
	solver.setMaxIterations(max_iters);
	solver.setPrecision(eps);

	double residual = -1;
	solver.solve(&ctx, &residual);

	EXPECT_LT(solver.nrIterations(), max_iters);
	EXPECT_LT(residual, eps);

	// The reported residual is the one of the returned solution
	const double expected = (b - A * x).norm();
	EXPECT_NEAR(residual, expected, 1e-12);
}
