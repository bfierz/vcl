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

// VCL configuration
#include <vcl/config/global.h>
#include <vcl/config/eigen.h>

// C++ standard library
#include <vector>

// Google benchmark
#include "benchmark/benchmark.h"

// VCL
#include <vcl/math/solver/conjugategradients.h>
#include <vcl/math/solver/jacobi.h>
#include <vcl/math/solver/poisson2dsolver_cg.h>
#include <vcl/math/solver/poisson2dsolver_jacobi.h>
#include <vcl/math/solver/poisson3dsolver_cg.h>
#include <vcl/math/solver/poisson3dsolver_jacobi.h>

namespace
{
	//! Number of solver iterations per benchmark run. Fixed, so that every run does the same work.
	constexpr int Iterations = 100;

	unsigned int cellCount(const Eigen::Vector2ui& dim) { return dim.x() * dim.y(); }
	unsigned int cellCount(const Eigen::Vector3ui& dim) { return dim.x() * dim.y() * dim.z(); }

	//! Skip mask that masks the cells on the grid edge (fixed Dirichlet values) and leaves all other cells active
	std::vector<unsigned char> edgeSkipMask(const Eigen::Vector2ui& dim)
	{
		std::vector<unsigned char> skip(cellCount(dim), 0);
		for (unsigned int y = 0; y < dim.y(); y++)
			for (unsigned int x = 0; x < dim.x(); x++)
				skip[y * dim.x() + x] = (x == 0 || y == 0 || x == dim.x() - 1 || y == dim.y() - 1) ? 1 : 0;
		return skip;
	}
	std::vector<unsigned char> edgeSkipMask(const Eigen::Vector3ui& dim)
	{
		std::vector<unsigned char> skip(cellCount(dim), 0);
		for (unsigned int z = 0; z < dim.z(); z++)
			for (unsigned int y = 0; y < dim.y(); y++)
				for (unsigned int x = 0; x < dim.x(); x++)
				{
					const bool edge = x == 0 || y == 0 || z == 0 || x == dim.x() - 1 || y == dim.y() - 1 || z == dim.z() - 1;
					skip[(z * dim.y() + y) * dim.x() + x] = edge ? 1 : 0;
				}
		return skip;
	}

	/*!
	 * Solves (-Δ)·u = 1 with zero Dirichlet values on the grid edge for a
	 * fixed number of iterations. The precision is set to zero so that the
	 * solver never stops early.
	 */
	template<typename Solver, typename Ctx, typename Dim>
	void solvePoisson(benchmark::State& state, Dim dim)
	{
		const auto n = static_cast<Eigen::Index>(cellCount(dim));
		const float h = 1.0f / static_cast<float>(dim.x() - 1);
		const auto skip = edgeSkipMask(dim);
		Eigen::Map<const Eigen::Matrix<unsigned char, Eigen::Dynamic, 1>> skip_map(skip.data(), n);

		Eigen::VectorXf rhs = Eigen::VectorXf::Ones(n);
		Eigen::VectorXf lhs(n);

		Ctx ctx{ dim };
		ctx.updatePoissonStencil(h, -1.0f, 0.0f, skip_map);

		Solver solver;
		solver.setMaxIterations(Iterations);
		solver.setPrecision(0);

		for (auto _ : state)
		{
			lhs.setZero();
			ctx.setData({ lhs.data(), n }, { rhs.data(), n });
			solver.solve(&ctx);
			benchmark::DoNotOptimize(lhs.data());
			benchmark::ClobberMemory();
		}

		state.SetItemsProcessed(state.iterations() * Iterations * n);
	}

	using namespace Vcl::Mathematics::Solver;

	const Eigen::Vector2ui Grid2D{ 256, 256 };
	const Eigen::Vector3ui Grid3D{ 48, 48, 48 };

	void BM_Poisson2DJacobi(benchmark::State& state) { solvePoisson<Jacobi, Poisson2DJacobiCtx<float>>(state, Grid2D); }
	void BM_Poisson2DCg(benchmark::State& state) { solvePoisson<ConjugateGradients, Poisson2DCgCtx<float>>(state, Grid2D); }
	void BM_Poisson3DJacobi(benchmark::State& state) { solvePoisson<Jacobi, Poisson3DJacobiCtx<float>>(state, Grid3D); }
	void BM_Poisson3DCg(benchmark::State& state) { solvePoisson<ConjugateGradients, Poisson3DCgCtx<float>>(state, Grid3D); }
}

BENCHMARK(BM_Poisson2DJacobi)->Unit(benchmark::kMillisecond);
BENCHMARK(BM_Poisson2DCg)->Unit(benchmark::kMillisecond);
BENCHMARK(BM_Poisson3DJacobi)->Unit(benchmark::kMillisecond);
BENCHMARK(BM_Poisson3DCg)->Unit(benchmark::kMillisecond);

BENCHMARK_MAIN();
