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

// VCL configuration
#include <vcl/config/global.h>
#include <vcl/config/eigen.h>

// Include the relevant parts from the library
#include <vcl/math/solver/poisson1dsolver_cg.h>
#include <vcl/math/solver/poisson1dsolver_jacobi.h>

// Tests
#include "poisson.h"

VCL_BEGIN_EXTERNAL_HEADERS
// Google test
#include <gtest/gtest.h>
VCL_END_EXTERNAL_HEADERS

TEST(Poisson1D, MakeStencilShiftsOnlyActiveCells)
{
	using namespace Vcl::Mathematics::Solver;
	using map_t = Eigen::Map<Eigen::VectorXf>;

	// 4 cells, h = 0.5 and k = -2: every neighbour coefficient is k / h^2 = -8,
	// so the Laplacian part of Ac is 8 times the number of neighbours.
	const float o = 1.5f;
	const int n = 4;

	// Mask the left end and one cell away from the grid edge
	std::vector<unsigned char> skip = { 1, 0, 1, 0 };

	Eigen::VectorXf Ac(n), Ax_l(n), Ax_r(n);
	makePoissonStencil<float>(
		n, 0.5f, -2.0f, o,
		map_t{ Ac.data(), n }, map_t{ Ax_l.data(), n }, map_t{ Ax_r.data(), n },
		{ skip.data(), n });

	// Masked cells have an empty stencil, regardless of o
	for (int idx : { 0, 2 })
	{
		EXPECT_EQ(Ac[idx], 0.0f) << "Masked cell " << idx;
		EXPECT_EQ(Ax_l[idx], 0.0f);
		EXPECT_EQ(Ax_r[idx], 0.0f);
	}

	// Active cell away from the grid edge: two neighbours
	EXPECT_FLOAT_EQ(Ac[1], 16.0f + o);
	EXPECT_FLOAT_EQ(Ax_l[1], -8.0f);
	EXPECT_FLOAT_EQ(Ax_r[1], -8.0f);

	// Active right end: one neighbour, on the left
	EXPECT_FLOAT_EQ(Ac[3], 8.0f + o);
	EXPECT_FLOAT_EQ(Ax_l[3], -8.0f);
	EXPECT_FLOAT_EQ(Ax_r[3], 0.0f);
}

TEST(Poisson1D, SimpleJacobiIdentityReference)
{
	using namespace Vcl::Mathematics::Solver;

	float h;
	Eigen::VectorXf rhs, sol;
	std::vector<unsigned char> skip;
	unsigned int nr_pts = createPoisson1DProblem(h, rhs, sol, skip);

	Eigen::VectorXf lhs = sol;
	runPoissonTest<Jacobi, GenericPoissonJacobiCtx, unsigned int>(nr_pts, h, lhs, rhs, sol, skip, 1, 1e-5f);
}

TEST(Poisson1D, SimpleJacobiReference)
{
	using namespace Vcl::Mathematics::Solver;

	float h;
	Eigen::VectorXf rhs, sol;
	std::vector<unsigned char> skip;
	unsigned int nr_pts = createPoisson1DProblem(h, rhs, sol, skip);

	Eigen::VectorXf lhs;
	lhs.setZero(sol.size());
	runPoissonTest<Jacobi, GenericPoissonJacobiCtx, unsigned int>(nr_pts, h, lhs, rhs, sol, skip, 1000, 5e-3f);
}

TEST(Poisson1D, SimpleJacobiNoBlockerIdentity)
{
	using namespace Vcl::Mathematics::Solver;

	float h;
	Eigen::VectorXf rhs, sol;
	std::vector<unsigned char> skip;
	unsigned int nr_pts = createPoisson1DProblem(h, rhs, sol, skip);

	Eigen::VectorXf lhs = sol;
	runPoissonTest<Jacobi, Poisson1DJacobiCtx<float>, unsigned int>(nr_pts, h, lhs, rhs, sol, skip, 1, 1e-5f);
}

TEST(Poisson1D, SimpleJacobiNoBlocker)
{
	using namespace Vcl::Mathematics::Solver;

	float h;
	Eigen::VectorXf rhs, sol;
	std::vector<unsigned char> skip;
	unsigned int nr_pts = createPoisson1DProblem(h, rhs, sol, skip);

	// Jacobi needs about 1500 iterations on 31 active cells
	const int max_iters = 3000;
	const double eps = 1e-2;

	Eigen::VectorXf lhs;
	lhs.setZero(sol.size());
	const auto result = runPoissonTest<Jacobi, Poisson1DJacobiCtx<float>, unsigned int>(nr_pts, h, lhs, rhs, sol, skip, max_iters, 1e-3f, -1, 0, eps);
	EXPECT_LT(result.iterations, max_iters);
	EXPECT_LT(result.residual, eps);
}

TEST(Poisson1D, JacobiReportsResidualWhenCapEqualsChunkSize)
{
	using namespace Vcl::Mathematics::Solver;

	float h;
	Eigen::VectorXf rhs, sol;
	std::vector<unsigned char> skip;
	unsigned int nr_pts = createPoisson1DProblem(h, rhs, sol, skip);

	Eigen::VectorXf lhs;
	lhs.setZero(sol.size());

	Poisson1DJacobiCtx<float> ctx{ nr_pts };
	ctx.updatePoissonStencil(h, -1, 0, { skip.data(), static_cast<int64_t>(skip.size()) });
	ctx.setData({ lhs.data(), lhs.size() }, { rhs.data(), rhs.size() });

	Jacobi solver;
	solver.setMaxIterations(10);
	solver.setIterationChunkSize(10);

	double residual = -1;
	solver.solve(&ctx, &residual);

	const auto expected = poissonResidual(nr_pts, 1, 1, h, -1, 0, lhs, rhs, skip);
	EXPECT_EQ(solver.nrIterations(), 10);
	EXPECT_NEAR(residual, expected.norm, expected.tolerance());
}

TEST(Poisson1D, SimpleCgNoBlockerIdentity)
{
	using namespace Vcl::Mathematics::Solver;

	float h;
	Eigen::VectorXf rhs, sol;
	std::vector<unsigned char> skip;
	unsigned int nr_pts = createPoisson1DProblem(h, rhs, sol, skip);

	Eigen::VectorXf lhs = sol;
	runPoissonTest<ConjugateGradients, Poisson1DCgCtx<float>, unsigned int>(nr_pts, h, lhs, rhs, sol, skip, 1, 5e-5f);
}

TEST(Poisson1D, SimpleCgNoBlocker)
{
	using namespace Vcl::Mathematics::Solver;

	float h;
	Eigen::VectorXf rhs, sol;
	std::vector<unsigned char> skip;
	unsigned int nr_pts = createPoisson1DProblem(h, rhs, sol, skip);

	Eigen::VectorXf lhs;
	lhs.setZero(nr_pts);
	runPoissonTest<ConjugateGradients, Poisson1DCgCtx<float>, unsigned int>(nr_pts, h, lhs, rhs, sol, skip, nr_pts, 3e-4f);
}

TEST(Poisson1D, SimpleJacobiScaledAndShifted)
{
	using namespace Vcl::Mathematics::Solver;

	float h;
	Eigen::VectorXf rhs, sol;
	std::vector<unsigned char> skip;
	unsigned int nr_pts = createPoisson1DProblem(h, rhs, sol, skip);

	const float k = -2.0f;
	const float o = 5.0f;
	shiftPoissonProblem(k, o, rhs, sol, skip);

	Eigen::VectorXf lhs;
	lhs.setZero(sol.size());
	runPoissonTest<Jacobi, Poisson1DJacobiCtx<float>, unsigned int>(nr_pts, h, lhs, rhs, sol, skip, 1000, 5e-3f, k, o);
}

TEST(Poisson1D, SimpleCgScaledAndShifted)
{
	using namespace Vcl::Mathematics::Solver;

	float h;
	Eigen::VectorXf rhs, sol;
	std::vector<unsigned char> skip;
	unsigned int nr_pts = createPoisson1DProblem(h, rhs, sol, skip);

	const float k = -2.0f;
	const float o = 5.0f;
	shiftPoissonProblem(k, o, rhs, sol, skip);

	Eigen::VectorXf lhs;
	lhs.setZero(sol.size());
	runPoissonTest<ConjugateGradients, Poisson1DCgCtx<float>, unsigned int>(nr_pts, h, lhs, rhs, sol, skip, nr_pts, 3e-4f, k, o);
}

// A residual of 1e-9 is far below what float arithmetic reaches on this stencil
// (|k| / h^2 = 1024), so these pass only if the context computes in double.
TEST(Poisson1D, JacobiInDouble)
{
	using namespace Vcl::Mathematics::Solver;

	float h;
	Eigen::VectorXf rhs, sol;
	std::vector<unsigned char> skip;
	unsigned int nr_pts = createPoisson1DProblem(h, rhs, sol, skip);

	runDoublePoissonTest<Jacobi, Poisson1DJacobiCtx<double>, unsigned int>(nr_pts, h, rhs, skip, 20000, 1e-9);
}

TEST(Poisson1D, CgInDouble)
{
	using namespace Vcl::Mathematics::Solver;

	float h;
	Eigen::VectorXf rhs, sol;
	std::vector<unsigned char> skip;
	unsigned int nr_pts = createPoisson1DProblem(h, rhs, sol, skip);

	runDoublePoissonTest<ConjugateGradients, Poisson1DCgCtx<double>, unsigned int>(nr_pts, h, rhs, skip, nr_pts, 1e-9);
}
