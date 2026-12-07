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

// C++ standard library
#include <random>

// Include the relevant parts from the library
#include <vcl/math/solver/poisson3dsolver_cg.h>
#include <vcl/math/solver/poisson3dsolver_jacobi.h>

// Tests
#include "poisson.h"
#include "poisson_dirichlet.h"

VCL_BEGIN_EXTERNAL_HEADERS
// Google test
#include <gtest/gtest.h>
VCL_END_EXTERNAL_HEADERS

TEST(Poisson3D, MakeStencilShiftsOnlyActiveCells)
{
	using namespace Vcl::Mathematics::Solver;
	using map_t = Eigen::Map<Eigen::VectorXf>;

	// 3x3x3 grid, h = 0.5 and k = -2: every neighbour coefficient is k / h^2 = -8,
	// so the Laplacian part of Ac is 8 times the number of neighbours.
	const Eigen::Vector3ui dim{ 3, 3, 3 };
	const float o = 1.5f;
	const int n = 27;

	// Mask the corner (0, 0, 0) and the centre (1, 1, 1)
	std::vector<unsigned char> skip(n, 0);
	skip[0] = 1;
	skip[13] = 1;

	Eigen::VectorXf Ac(n), Ax_l(n), Ax_r(n), Ay_l(n), Ay_r(n), Az_l(n), Az_r(n);
	makePoissonStencil<float>(
		dim, 0.5f, -2.0f, o,
		map_t{ Ac.data(), n }, map_t{ Ax_l.data(), n }, map_t{ Ax_r.data(), n },
		map_t{ Ay_l.data(), n }, map_t{ Ay_r.data(), n },
		map_t{ Az_l.data(), n }, map_t{ Az_r.data(), n },
		{ skip.data(), n });

	// Masked cells have an empty stencil, regardless of o
	for (int idx : { 0, 13 })
	{
		EXPECT_EQ(Ac[idx], 0.0f) << "Masked cell " << idx;
		EXPECT_EQ(Ax_l[idx], 0.0f);
		EXPECT_EQ(Ax_r[idx], 0.0f);
		EXPECT_EQ(Ay_l[idx], 0.0f);
		EXPECT_EQ(Ay_r[idx], 0.0f);
		EXPECT_EQ(Az_l[idx], 0.0f);
		EXPECT_EQ(Az_r[idx], 0.0f);
	}

	// Active corner (2, 2, 2): three neighbours, all on the left
	EXPECT_FLOAT_EQ(Ac[26], 24.0f + o);
	EXPECT_FLOAT_EQ(Ax_l[26], -8.0f);
	EXPECT_FLOAT_EQ(Ax_r[26], 0.0f);
	EXPECT_FLOAT_EQ(Ay_l[26], -8.0f);
	EXPECT_FLOAT_EQ(Ay_r[26], 0.0f);
	EXPECT_FLOAT_EQ(Az_l[26], -8.0f);
	EXPECT_FLOAT_EQ(Az_r[26], 0.0f);

	// Active cell (1, 0, 0) on the grid edge: four neighbours
	EXPECT_FLOAT_EQ(Ac[1], 32.0f + o);
	EXPECT_FLOAT_EQ(Ax_l[1], -8.0f);
	EXPECT_FLOAT_EQ(Ax_r[1], -8.0f);
	EXPECT_FLOAT_EQ(Ay_l[1], 0.0f);
	EXPECT_FLOAT_EQ(Ay_r[1], -8.0f);
	EXPECT_FLOAT_EQ(Az_l[1], 0.0f);
	EXPECT_FLOAT_EQ(Az_r[1], -8.0f);

	// Active face centre (1, 1, 0): five neighbours
	EXPECT_FLOAT_EQ(Ac[4], 40.0f + o);
}

TEST(Poisson3D, SimpleJacobiNoBlockerIdentity)
{
	using namespace Vcl::Mathematics::Solver;

	float h;
	Eigen::VectorXf rhs, sol;
	std::vector<unsigned char> skip;
	unsigned int nr_pts = createPoisson3DProblem(h, rhs, sol, skip);

	Eigen::VectorXf lhs = sol;
	runPoissonTest<Jacobi, Poisson3DJacobiCtx<float>, Eigen::Vector3ui>({ nr_pts, nr_pts, nr_pts }, h, lhs, rhs, sol, skip, 1, 2e-3f);
}

TEST(Poisson3D, SimpleJacobiNoBlocker)
{
	using namespace Vcl::Mathematics::Solver;

	float h;
	Eigen::VectorXf rhs, sol;
	std::vector<unsigned char> skip;
	unsigned int nr_pts = createPoisson3DProblem(h, rhs, sol, skip);

	const int max_iters = 200;
	const double eps = 1e-2;

	Eigen::VectorXf lhs;
	lhs.setZero(sol.size());
	const auto result = runPoissonTest<Jacobi, Poisson3DJacobiCtx<float>, Eigen::Vector3ui>({ nr_pts, nr_pts, nr_pts }, h, lhs, rhs, sol, skip, max_iters, 2e-2f, -1, 0, eps);
	EXPECT_LT(result.iterations, max_iters);
	EXPECT_LT(result.residual, eps);
}

TEST(Poisson3D, JacobiKeepsNonzeroDirichletBoundary)
{
	using namespace Vcl::Mathematics::Solver;

	const unsigned int nr_pts = 8;
	float h;
	Eigen::VectorXf rhs, sol, lhs;
	std::vector<unsigned char> skip;
	createPoisson3DDirichletProblem(nr_pts, h, rhs, sol, lhs, skip);

	runPoissonTest<Jacobi, Poisson3DJacobiCtx<float>, Eigen::Vector3ui>({ nr_pts, nr_pts, nr_pts }, h, lhs, rhs, sol, skip, 1000, 1e-4f);
}

TEST(Poisson3D, JacobiWithBlocker)
{
	using namespace Vcl::Mathematics::Solver;

	const unsigned int nr_pts = 8;
	float h;
	Eigen::VectorXf rhs, sol, lhs;
	std::vector<unsigned char> skip;
	createPoisson3DObstacleProblem(nr_pts, h, rhs, sol, lhs, skip);

	runPoissonTest<Jacobi, Poisson3DJacobiCtx<float>, Eigen::Vector3ui>({ nr_pts, nr_pts, nr_pts }, h, lhs, rhs, sol, skip, 1000, 1e-4f);
}

TEST(Poisson3D, CgWithBlocker)
{
	using namespace Vcl::Mathematics::Solver;

	const unsigned int nr_pts = 8;
	float h;
	Eigen::VectorXf rhs, sol, lhs;
	std::vector<unsigned char> skip;
	createPoisson3DObstacleProblem(nr_pts, h, rhs, sol, lhs, skip);

	runPoissonTest<ConjugateGradients, Poisson3DCgCtx<float>, Eigen::Vector3ui>({ nr_pts, nr_pts, nr_pts }, h, lhs, rhs, sol, skip, nr_pts * nr_pts * nr_pts, 1e-4f);
}

TEST(Poisson3D, SimpleCgNoBlockerIdentity)
{
	using namespace Vcl::Mathematics::Solver;

	float h;
	Eigen::VectorXf rhs, sol;
	std::vector<unsigned char> skip;
	unsigned int nr_pts = createPoisson3DProblem(h, rhs, sol, skip);

	Eigen::VectorXf lhs = sol;
	runPoissonTest<ConjugateGradients, Poisson3DCgCtx<float>, Eigen::Vector3ui>({ nr_pts, nr_pts, nr_pts }, h, lhs, rhs, sol, skip, 1, 2e-2f);
}

TEST(Poisson3D, SimpleCgNoBlocker)
{
	using namespace Vcl::Mathematics::Solver;

	float h;
	Eigen::VectorXf rhs, sol;
	std::vector<unsigned char> skip;
	unsigned int nr_pts = createPoisson3DProblem(h, rhs, sol, skip);

	Eigen::VectorXf lhs;
	lhs.setZero(sol.size());
	runPoissonTest<ConjugateGradients, Poisson3DCgCtx<float>, Eigen::Vector3ui>({ nr_pts, nr_pts, nr_pts }, h, lhs, rhs, sol, skip, nr_pts * nr_pts * nr_pts, 2e-2f);
}

TEST(Poisson3D, CgReportsResidualNormBeforeConvergence)
{
	using namespace Vcl::Mathematics::Solver;

	// CG needs a few dozen iterations on this problem
	const unsigned int nr_pts = 16;
	float h;
	Eigen::VectorXf rhs, sol, lhs;
	std::vector<unsigned char> skip;
	createPoisson3DDirichletProblem(nr_pts, h, rhs, sol, lhs, skip);

	// Stop long before convergence, where the residual is well above 1. There its
	// norm and its square differ by far more than the tolerance solvePoisson
	// compares the reported residual with.
	const int max_iters = 3;

	const auto result = solvePoisson<ConjugateGradients, Poisson3DCgCtx<float>, Eigen::Vector3ui>({ nr_pts, nr_pts, nr_pts }, h, -1, 0, lhs, rhs, skip, max_iters);
	EXPECT_EQ(result.iterations, max_iters);
	EXPECT_GT(result.residual, 2.0);
}

TEST(Poisson3D, CgStopsWhenResidualIsBelowPrecision)
{
	using namespace Vcl::Mathematics::Solver;

	// CG reduces the residual of this problem gradually, over a few dozen iterations
	const unsigned int nr_pts = 16;
	float h;
	Eigen::VectorXf rhs, sol, lhs;
	std::vector<unsigned char> skip;
	createPoisson3DDirichletProblem(nr_pts, h, rhs, sol, lhs, skip);

	// The precision is compared against the residual norm, not its square
	const int max_iters = 200;
	const double eps = 1e-2;

	const auto result = runPoissonTest<ConjugateGradients, Poisson3DCgCtx<float>, Eigen::Vector3ui>({ nr_pts, nr_pts, nr_pts }, h, lhs, rhs, sol, skip, max_iters, 1e-3f, -1, 0, eps);
	EXPECT_LT(result.iterations, max_iters);
	EXPECT_LT(result.residual, eps);
}

TEST(Poisson3D, SimpleJacobiScaledAndShifted)
{
	using namespace Vcl::Mathematics::Solver;

	float h;
	Eigen::VectorXf rhs, sol;
	std::vector<unsigned char> skip;
	unsigned int nr_pts = createPoisson3DProblem(h, rhs, sol, skip);

	const float k = -2.0f;
	const float o = 5.0f;
	shiftPoissonProblem(k, o, rhs, sol, skip);

	Eigen::VectorXf lhs;
	lhs.setZero(sol.size());
	runPoissonTest<Jacobi, Poisson3DJacobiCtx<float>, Eigen::Vector3ui>({ nr_pts, nr_pts, nr_pts }, h, lhs, rhs, sol, skip, 1000, 2e-2f, k, o);
}

TEST(Poisson3D, SimpleCgScaledAndShifted)
{
	using namespace Vcl::Mathematics::Solver;

	float h;
	Eigen::VectorXf rhs, sol;
	std::vector<unsigned char> skip;
	unsigned int nr_pts = createPoisson3DProblem(h, rhs, sol, skip);

	const float k = -2.0f;
	const float o = 5.0f;
	shiftPoissonProblem(k, o, rhs, sol, skip);

	Eigen::VectorXf lhs;
	lhs.setZero(sol.size());
	runPoissonTest<ConjugateGradients, Poisson3DCgCtx<float>, Eigen::Vector3ui>({ nr_pts, nr_pts, nr_pts }, h, lhs, rhs, sol, skip, nr_pts * nr_pts * nr_pts, 2e-2f, k, o);
}

// A residual of 1e-9 is far below what float arithmetic reaches on this stencil,
// so these pass only if the context computes in double.
TEST(Poisson3D, JacobiInDouble)
{
	using namespace Vcl::Mathematics::Solver;

	float h;
	Eigen::VectorXf rhs, sol;
	std::vector<unsigned char> skip;
	unsigned int nr_pts = createPoisson3DProblem(h, rhs, sol, skip);

	runDoublePoissonTest<Jacobi, Poisson3DJacobiCtx<double>, Eigen::Vector3ui>({ nr_pts, nr_pts, nr_pts }, h, rhs, skip, 1000, 1e-9);
}

TEST(Poisson3D, CgInDouble)
{
	using namespace Vcl::Mathematics::Solver;

	float h;
	Eigen::VectorXf rhs, sol;
	std::vector<unsigned char> skip;
	unsigned int nr_pts = createPoisson3DProblem(h, rhs, sol, skip);

	runDoublePoissonTest<ConjugateGradients, Poisson3DCgCtx<double>, Eigen::Vector3ui>({ nr_pts, nr_pts, nr_pts }, h, rhs, skip, nr_pts * nr_pts * nr_pts, 1e-9);
}
