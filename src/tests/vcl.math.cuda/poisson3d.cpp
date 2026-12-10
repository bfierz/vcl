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
#include <algorithm>
#include <array>
#include <cmath>
#include <random>
#include <utility>
#include <vector>

// Include the relevant parts from the library
#include <vcl/math/solver/poisson3dsolver_cg.h>
#include <vcl/math/solver/poisson3dsolver_jacobi.h>
#include <vcl/math/solver/cuda/poisson3dsolver_cg.h>
#include <vcl/math/solver/cuda/poisson3dsolver_jacobi.h>

// Tests
#include "poisson.h"
#include "../vcl.math/poisson_dirichlet.h"

// Google test
#include <gtest/gtest.h>

TEST(Poisson3DCuda, MakeStencil)
{
	using namespace Vcl::Core;
	using namespace Vcl::Compute::Cuda;
	using namespace Vcl::Mathematics::Solver;

	using Vcl::Compute::BufferAccess;
	using Vcl::Compute::BufferView;

	auto queue = default_ctx->defaultQueue();

	std::vector<unsigned char> skip_cpu(10 * 10 * 10, 0);
	for (int z = 0; z < 10; z++)
		for (int y = 0; y < 10; y++)
			for (int x = 0; x < 10; x++)
			{
				int idx = 10 * 10 * z + 10 * y + x;
				if ((z > 0 && z < 4) || (z > 5 && z < 9) ||
					(y > 0 && y < 4) || (y > 5 && y < 9) ||
					(x > 0 && x < 4) || (x > 5 && x < 9))
					skip_cpu[idx] = 1;
			}
	auto skip_dev = static_pointer_cast<Buffer>(default_ctx->createBuffer(BufferAccess::None, 10 * 10 * 10 * sizeof(unsigned char)));
	queue->write(BufferView{ skip_dev }, skip_cpu.data(), false);

	Cuda::Poisson3DJacobiCtx ctx_cpu{ default_ctx, queue, { 10, 10, 10 } };
	ctx_cpu.updatePoissonStencil(0.1f, -1, 0, { skip_cpu.data(), (int64_t)skip_cpu.size() });

	Cuda::Poisson3DJacobiCtx ctx_dev{ default_ctx, queue, { 10, 10, 10 } };
	ctx_dev.updatePoissonStencil(0.1f, -1, 0, *skip_dev);

	const auto& stencil_cpu = ctx_cpu.stencil().coefficients();
	const auto& stencil_dev = ctx_dev.stencil().coefficients();

	for (int i = 0; i < 7; i++)
	{
		std::vector<float> buf_cpu(10 * 10 * 10, 0);
		std::vector<float> buf_dev(10 * 10 * 10, 0);
		queue->read(buf_cpu.data(), stencil_cpu[i], false);
		queue->read(buf_dev.data(), stencil_dev[i], true);

		EXPECT_TRUE(std::equal(std::begin(buf_cpu), std::end(buf_cpu), std::begin(buf_dev), [](float a, float b) { return Vcl::Mathematics::equal(a, b); }));
	}

	default_ctx->release(skip_dev);
}

TEST(Poisson3DCuda, MakeStencilShiftsOnlyActiveCells)
{
	using namespace Vcl::Core;
	using namespace Vcl::Compute::Cuda;
	using namespace Vcl::Mathematics::Solver;

	using Vcl::Compute::BufferAccess;
	using Vcl::Compute::BufferView;

	auto queue = default_ctx->defaultQueue();

	// 3x3x3 grid, h = 0.5 and k = -2: every neighbour coefficient is k / h^2 = -8,
	// so the Laplacian part of Ac is 8 times the number of neighbours.
	const float o = 1.5f;
	const int n = 27;

	// Mask the corner (0, 0, 0) and the centre (1, 1, 1)
	std::vector<unsigned char> skip_cpu(n, 0);
	skip_cpu[0] = 1;
	skip_cpu[13] = 1;
	auto skip_dev = static_pointer_cast<Buffer>(default_ctx->createBuffer(BufferAccess::None, n * sizeof(unsigned char)));
	queue->write(BufferView{ skip_dev }, skip_cpu.data(), false);

	// Stencil built on the host and by the stencil kernel
	Cuda::Poisson3DJacobiCtx ctx_cpu{ default_ctx, queue, { 3, 3, 3 } };
	ctx_cpu.updatePoissonStencil(0.5f, -2.0f, o, { skip_cpu.data(), n });

	Cuda::Poisson3DJacobiCtx ctx_dev{ default_ctx, queue, { 3, 3, 3 } };
	ctx_dev.updatePoissonStencil(0.5f, -2.0f, o, *skip_dev);

	for (const auto& stencil : { ctx_cpu.stencil().coefficients(), ctx_dev.stencil().coefficients() })
	{
		// Ac, Ax_l, Ax_r, Ay_l, Ay_r, Az_l, Az_r
		std::array<std::vector<float>, 7> coeffs;
		for (int i = 0; i < 7; i++)
		{
			// Fill with a value the stencil never produces, so an unwritten coefficient shows up
			coeffs[i].assign(n, -1.0f);
			queue->read(coeffs[i].data(), stencil[i], true);
		}

		// Masked cells have an empty stencil, regardless of o
		for (int idx : { 0, 13 })
			for (int i = 0; i < 7; i++)
				EXPECT_EQ(coeffs[i][idx], 0.0f) << "Masked cell " << idx << ", coefficient " << i;

		// Active corner (2, 2, 2): three neighbours, all on the left
		const std::array<float, 7> corner = { 24.0f + o, -8.0f, 0.0f, -8.0f, 0.0f, -8.0f, 0.0f };
		for (int i = 0; i < 7; i++)
			EXPECT_FLOAT_EQ(coeffs[i][26], corner[i]) << "Corner cell, coefficient " << i;

		// Active cell (1, 0, 0) on the grid edge: four neighbours
		const std::array<float, 7> edge = { 32.0f + o, -8.0f, -8.0f, 0.0f, -8.0f, 0.0f, -8.0f };
		for (int i = 0; i < 7; i++)
			EXPECT_FLOAT_EQ(coeffs[i][1], edge[i]) << "Edge cell, coefficient " << i;

		// Active face centre (1, 1, 0): five neighbours
		EXPECT_FLOAT_EQ(coeffs[0][4], 40.0f + o);
	}

	default_ctx->release(skip_dev);
}

TEST(Poisson3DCuda, SimpleJacobiNoBlockerIdentity)
{
	using namespace Vcl::Mathematics::Solver;

	float h;
	Eigen::VectorXf rhs, sol;
	std::vector<unsigned char> skip;
	unsigned int nr_pts = createPoisson3DProblem(h, rhs, sol, skip);

	Eigen::VectorXf lhs = sol;
	runPoissonTest<Jacobi, Cuda::Poisson3DJacobiCtx>({ nr_pts, nr_pts, nr_pts }, h, lhs, rhs, sol, skip, 1, 1e-4f);
}

TEST(Poisson3DCuda, SimpleJacobiNoBlocker)
{
	using namespace Vcl::Mathematics::Solver;

	float h;
	Eigen::VectorXf rhs, sol;
	std::vector<unsigned char> skip;
	unsigned int nr_pts = createPoisson3DProblem(h, rhs, sol, skip);

	// The CPU solver needs about 500 iterations
	const int max_iters = 1000;
	const double eps = 1e-2;

	Eigen::VectorXf lhs;
	lhs.setZero(nr_pts * nr_pts * nr_pts);
	const auto result = runPoissonTest<Jacobi, Cuda::Poisson3DJacobiCtx>({ nr_pts, nr_pts, nr_pts }, h, lhs, rhs, sol, skip, max_iters, 5e-3f, -1, 0, eps);
	EXPECT_LT(result.iterations, max_iters);
	EXPECT_LT(result.residual, eps);
}

TEST(Poisson3DCuda, JacobiKeepsNonzeroDirichletBoundary)
{
	using namespace Vcl::Mathematics::Solver;

	const unsigned int nr_pts = 16;
	float h;
	Eigen::VectorXf rhs, sol, lhs;
	std::vector<unsigned char> skip;
	createPoisson3DDirichletProblem(nr_pts, h, rhs, sol, lhs, skip);

	runPoissonTest<Jacobi, Cuda::Poisson3DJacobiCtx>({ nr_pts, nr_pts, nr_pts }, h, lhs, rhs, sol, skip, 1000, 1e-4f);
}

// Runs a solver for at most 'iterations' iterations and returns the solution.
// The default precision (double epsilon) is far below the true error a float solve
// reaches. CG may still stop early once its recursively updated residual drops below
// it, but by then the solution has stopped changing.
template<typename Solver, typename Ctx, typename... CtxArgs>
Eigen::VectorXf runSolverIterations(int iterations, float h, const Eigen::VectorXf& initial, Eigen::VectorXf& rhs, const std::vector<unsigned char>& skip, CtxArgs&&... ctx_args)
{
	Eigen::VectorXf lhs = initial;
	Ctx ctx{ std::forward<CtxArgs>(ctx_args)... };
	ctx.updatePoissonStencil(h, -1, 0, { skip.data(), (int64_t)skip.size() });
	ctx.setData({ lhs.data(), lhs.size() }, { rhs.data(), rhs.size() });

	Solver solver;
	solver.setMaxIterations(iterations);
	solver.solve(&ctx);

	return lhs;
}

// Expects a CUDA solution to match the CPU solution of the same problem cell by cell,
// within 'tolerance' scaled by the magnitude of the CPU value (at least 1). Masked
// cells must keep their initial value exactly.
void expectMatchesCpu(const Eigen::VectorXf& lhs_cuda, const Eigen::VectorXf& lhs_cpu, const Eigen::VectorXf& initial, const std::vector<unsigned char>& skip, float tolerance)
{
	for (Eigen::VectorXf::Index i = 0; i < lhs_cpu.size(); i++)
	{
		if (skip[i])
			EXPECT_EQ(lhs_cuda(i), initial(i)) << "Masked cell " << i << " changed";
		else
			EXPECT_NEAR(lhs_cuda(i), lhs_cpu(i), tolerance * std::max(1.0f, std::abs(lhs_cpu(i)))) << "Cell " << i;
	}
}

TEST(Poisson3DCuda, JacobiUpdatesActiveGridEdgeLikeCpu)
{
	using namespace Vcl::Mathematics::Solver;

	// Not a multiple of the kernel's 8x8x4 block, so some threads fall outside the grid
	const Eigen::Vector3ui dim{ 12, 10, 9 };
	const auto X = static_cast<Eigen::VectorXf::Index>(dim.x());
	const auto Y = static_cast<Eigen::VectorXf::Index>(dim.y());
	const auto Z = static_cast<Eigen::VectorXf::Index>(dim.z());
	const float h = 0.1f;

	// The grid edge is active. Only an obstacle of masked cells in the middle
	// holds a fixed Dirichlet value, which makes the problem well-posed.
	std::vector<unsigned char> skip(X * Y * Z, 0);
	Eigen::VectorXf rhs(X * Y * Z);
	Eigen::VectorXf initial(X * Y * Z);
	for (Eigen::VectorXf::Index z = 0; z < Z; z++)
	{
		for (Eigen::VectorXf::Index y = 0; y < Y; y++)
		{
			for (Eigen::VectorXf::Index x = 0; x < X; x++)
			{
				const auto idx = X * Y * z + X * y + x;
				const bool obstacle = (4 <= x && x < 7) && (4 <= y && y < 6) && (3 <= z && z < 6);
				skip[idx] = obstacle ? 1 : 0;
				initial(idx) = obstacle ? 2.0f : 0.0f;
				rhs(idx) = 1.0f + 0.1f * static_cast<float>(x + 2 * y + 3 * z);
			}
		}
	}

	const int iterations = 50;
	const Eigen::VectorXf lhs_cpu = runSolverIterations<Jacobi, Poisson3DJacobiCtx<float>>(iterations, h, initial, rhs, skip, dim);
	const Eigen::VectorXf lhs_cuda = runSolverIterations<Jacobi, Cuda::Poisson3DJacobiCtx>(iterations, h, initial, rhs, skip, default_ctx, default_ctx->defaultQueue(), dim);

	expectMatchesCpu(lhs_cuda, lhs_cpu, initial, skip, 1e-5f);
}

// CPU vs CUDA agreement. Each solver runs twice on the same problem: stopped well
// before convergence, which compares the iterations themselves, and run to
// convergence, which compares the answers. On this problem a float CPU solve differs
// from a double one by at most about 2.5e-6, relative to max(1, |u|). The tolerances
// leave room above that for fused multiply-adds on the GPU, and, for CG, for the
// CUDA reductions summing in a different order than the CPU loops.
template<typename Solver, typename CpuCtx, typename CudaCtx>
void runCpuCudaAgreementTest(int partial_iterations, float partial_tolerance, int converged_iterations, float converged_tolerance)
{
	float h;
	Eigen::VectorXf rhs, sol;
	std::vector<unsigned char> skip;
	const unsigned int nr_pts = createPoisson3DProblem(h, rhs, sol, skip);
	const Eigen::Vector3ui dim{ nr_pts, nr_pts, nr_pts };
	const Eigen::VectorXf initial = Eigen::VectorXf::Zero(rhs.size());

	for (const auto& [iterations, tolerance] : { std::pair{ partial_iterations, partial_tolerance }, std::pair{ converged_iterations, converged_tolerance } })
	{
		SCOPED_TRACE(testing::Message() << iterations << " iterations");

		const Eigen::VectorXf lhs_cpu = runSolverIterations<Solver, CpuCtx>(iterations, h, initial, rhs, skip, dim);
		const Eigen::VectorXf lhs_cuda = runSolverIterations<Solver, CudaCtx>(iterations, h, initial, rhs, skip, default_ctx, default_ctx->defaultQueue(), dim);

		// Guard against two backends that agree because neither did anything
		EXPECT_FALSE(lhs_cpu.isZero(0)) << "The CPU solve left the initial guess unchanged";

		expectMatchesCpu(lhs_cuda, lhs_cpu, initial, skip, tolerance);
	}
}

TEST(Poisson3DCuda, JacobiAgreesWithCpu)
{
	using namespace Vcl::Mathematics::Solver;

	runCpuCudaAgreementTest<Jacobi, Poisson3DJacobiCtx<float>, Cuda::Poisson3DJacobiCtx>(50, 1e-5f, 1000, 5e-5f);
}

TEST(Poisson3DCuda, CgAgreesWithCpu)
{
	using namespace Vcl::Mathematics::Solver;

	runCpuCudaAgreementTest<ConjugateGradients, Poisson3DCgCtx<float>, Cuda::Poisson3DCgCtx>(10, 1e-4f, 16 * 16 * 16, 1e-4f);
}

TEST(Poisson3DCuda, JacobiWithBlocker)
{
	using namespace Vcl::Mathematics::Solver;

	const unsigned int nr_pts = 16;
	float h;
	Eigen::VectorXf rhs, sol, lhs;
	std::vector<unsigned char> skip;
	createPoisson3DObstacleProblem(nr_pts, h, rhs, sol, lhs, skip);

	runPoissonTest<Jacobi, Cuda::Poisson3DJacobiCtx>({ nr_pts, nr_pts, nr_pts }, h, lhs, rhs, sol, skip, 1000, 1e-4f);
}

TEST(Poisson3DCuda, CgWithBlocker)
{
	using namespace Vcl::Mathematics::Solver;

	const unsigned int nr_pts = 16;
	float h;
	Eigen::VectorXf rhs, sol, lhs;
	std::vector<unsigned char> skip;
	createPoisson3DObstacleProblem(nr_pts, h, rhs, sol, lhs, skip);

	runPoissonTest<ConjugateGradients, Cuda::Poisson3DCgCtx>({ nr_pts, nr_pts, nr_pts }, h, lhs, rhs, sol, skip, nr_pts * nr_pts * nr_pts, 1e-4f);
}

TEST(Poisson3DCuda, SimpleCgNoBlockerIdentity)
{
	using namespace Vcl::Mathematics::Solver;

	float h;
	Eigen::VectorXf rhs, sol;
	std::vector<unsigned char> skip;
	unsigned int nr_pts = createPoisson3DProblem(h, rhs, sol, skip);

	Eigen::VectorXf lhs = sol;
	runPoissonTest<ConjugateGradients, Cuda::Poisson3DCgCtx>({ nr_pts, nr_pts, nr_pts }, h, lhs, rhs, sol, skip, 1, 2e-2f);
}

TEST(Poisson3DCuda, SimpleCgNoBlocker)
{
	using namespace Vcl::Mathematics::Solver;

	float h;
	Eigen::VectorXf rhs, sol;
	std::vector<unsigned char> skip;
	unsigned int nr_pts = createPoisson3DProblem(h, rhs, sol, skip);

	Eigen::VectorXf lhs;
	lhs.setZero(nr_pts * nr_pts * nr_pts);
	runPoissonTest<ConjugateGradients, Cuda::Poisson3DCgCtx>({ nr_pts, nr_pts, nr_pts }, h, lhs, rhs, sol, skip, nr_pts * nr_pts * nr_pts, 2e-2f);
}

TEST(Poisson3DCuda, CgReportsResidualNormBeforeConvergence)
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

	const auto result = solvePoisson<ConjugateGradients, Cuda::Poisson3DCgCtx>({ nr_pts, nr_pts, nr_pts }, h, -1, 0, lhs, rhs, skip, max_iters);
	EXPECT_EQ(result.iterations, max_iters);
	EXPECT_GT(result.residual, 2.0);
}

TEST(Poisson3DCuda, CgStopsWhenResidualIsBelowPrecision)
{
	using namespace Vcl::Mathematics::Solver;

	// CG reduces the residual of this problem gradually; the CPU solver needs about 40 iterations
	const unsigned int nr_pts = 16;
	float h;
	Eigen::VectorXf rhs, sol, lhs;
	std::vector<unsigned char> skip;
	createPoisson3DDirichletProblem(nr_pts, h, rhs, sol, lhs, skip);

	// The precision is compared against the residual norm, not its square
	const int max_iters = 200;
	const double eps = 1e-2;

	const auto result = runPoissonTest<ConjugateGradients, Cuda::Poisson3DCgCtx>({ nr_pts, nr_pts, nr_pts }, h, lhs, rhs, sol, skip, max_iters, 1e-3f, -1, 0, eps);
	EXPECT_LT(result.iterations, max_iters);
	EXPECT_LT(result.residual, eps);
}

TEST(Poisson3DCuda, SimpleJacobiScaledAndShifted)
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
	lhs.setZero(nr_pts * nr_pts * nr_pts);
	runPoissonTest<Jacobi, Cuda::Poisson3DJacobiCtx>({ nr_pts, nr_pts, nr_pts }, h, lhs, rhs, sol, skip, 1000, 5e-3f, k, o);
}

TEST(Poisson3DCuda, SimpleCgReturnsResultToHost)
{
	using namespace Vcl::Mathematics::Solver;

	float h;
	Eigen::VectorXf rhs, sol;
	std::vector<unsigned char> skip;
	unsigned int nr_pts = createPoisson3DProblem(h, rhs, sol, skip);

	// Start from zero, so a result that never leaves the device stays all zeros
	Eigen::VectorXf lhs;
	lhs.setZero(nr_pts * nr_pts * nr_pts);
	const Eigen::VectorXf initial = lhs;

	auto queue = default_ctx->defaultQueue();
	Cuda::Poisson3DCgCtx ctx{ default_ctx, queue, { nr_pts, nr_pts, nr_pts } };
	ctx.updatePoissonStencil(h, -1, 0, { skip.data(), static_cast<int64_t>(skip.size()) });
	ctx.setData(Eigen::Map<Eigen::VectorXf>{ lhs.data(), lhs.size() }, Eigen::Map<const Eigen::VectorXf>{ rhs.data(), rhs.size() });

	ConjugateGradients solver;
	solver.setMaxIterations(10);

	double residual = 0;
	solver.solve(&ctx, &residual);

	EXPECT_FALSE(lhs.isZero(0)) << "The solution was not copied back to the host";
	EXPECT_NE(lhs, initial) << "The host buffer still holds the initial guess";
}

TEST(Poisson3DCuda, SimpleCgKeepsResultInDeviceBuffer)
{
	using namespace Vcl::Core;
	using namespace Vcl::Compute::Cuda;
	using namespace Vcl::Mathematics::Solver;

	using Vcl::Compute::BufferAccess;
	using Vcl::Compute::BufferView;

	float h;
	Eigen::VectorXf rhs, sol;
	std::vector<unsigned char> skip;
	unsigned int nr_pts = createPoisson3DProblem(h, rhs, sol, skip);
	const auto n = static_cast<size_t>(rhs.size());

	auto queue = default_ctx->defaultQueue();

	// Start from zero, so a solve that leaves the device buffer alone keeps it all zeros
	const Eigen::VectorXf initial = Eigen::VectorXf::Zero(n);
	auto unknowns_dev = static_pointer_cast<Buffer>(default_ctx->createBuffer(BufferAccess::None, n * sizeof(float)));
	auto rhs_dev = static_pointer_cast<Buffer>(default_ctx->createBuffer(BufferAccess::None, n * sizeof(float)));
	queue->write(BufferView{ unknowns_dev }, initial.data(), false);
	queue->write(BufferView{ rhs_dev }, rhs.data(), true);

	{
		Cuda::Poisson3DCgCtx ctx{ default_ctx, queue, { nr_pts, nr_pts, nr_pts } };
		ctx.updatePoissonStencil(h, -1, 0, { skip.data(), static_cast<int64_t>(skip.size()) });
		ctx.setData(unknowns_dev, rhs_dev);
		EXPECT_EQ(ctx.unknownsBinding(), Cuda::PoissonVectorBinding::BorrowedDevice);

		ConjugateGradients solver;
		solver.setMaxIterations(10);

		// There is no host memory to copy to, so finishing the solve must not try.
		// This is a regression guard: before the fix the result also stayed on the
		// device. A copy to the missing host map would fault here.
		double residual = 0;
		solver.solve(&ctx, &residual);
	}

	Eigen::VectorXf result = Eigen::VectorXf::Constant(n, -1.0f);
	queue->read(result.data(), unknowns_dev, true);
	EXPECT_FALSE(result.isZero(0)) << "The solution did not reach the device buffer";
	EXPECT_NE(result, initial) << "The device buffer still holds the initial guess";

	default_ctx->release(rhs_dev);
	default_ctx->release(unknowns_dev);
}
