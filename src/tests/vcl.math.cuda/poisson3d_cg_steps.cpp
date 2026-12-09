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
#include <algorithm>
#include <cmath>
#include <vector>

// Include the relevant parts from the library
#include <vcl/math/solver/poisson3dsolver_cg.h>
#include <vcl/math/solver/cuda/poisson3dsolver_cg.h>

// Tests
#include "poisson.h"

// Google test
#include <gtest/gtest.h>

namespace
{
	using Index = Eigen::VectorXf::Index;

	//! Reads the CG vectors of the CPU context. Test-only: they are protected members.
	class CpuCgProbe : public Vcl::Mathematics::Solver::Poisson3DCgCtx<float>
	{
		using Base = Vcl::Mathematics::Solver::Poisson3DCgCtx<float>;

	public:
		using Base::Base;

		//! Residual vector r = f - A·u (the glossary's residual is its norm)
		Eigen::VectorXf residualVector() const { return _res; }
		Eigen::VectorXf direction() const { return _dir; }
		//! q = A·d
		Eigen::VectorXf q() const { return _q; }
	};

	//! Reads the CG device buffers of the CUDA context back to the host. Test-only:
	//! the buffers are protected members.
	class CudaCgProbe : public Vcl::Mathematics::Solver::Cuda::Poisson3DCgCtx
	{
		using Base = Vcl::Mathematics::Solver::Cuda::Poisson3DCgCtx;

	public:
		using Base::Base;

		//! Residual vector r = f - A·u (the glossary's residual is its norm)
		Eigen::VectorXf residualVector() const { return read(_devResidual); }
		Eigen::VectorXf direction() const { return read(_devDirection); }
		//! q = A·d
		Eigen::VectorXf q() const { return read(_devQ); }
		Eigen::VectorXf unknowns() const { return read(_devX); }

	private:
		Eigen::VectorXf read(const Vcl::ref_ptr<Vcl::Compute::Cuda::Buffer>& buffer) const
		{
			Eigen::VectorXf values = Eigen::VectorXf::Constant(size(), NAN);
			_queue->read(values.data(), buffer, true);
			return values;
		}
	};

	bool isOnGridEdge(const Eigen::Vector3ui& dim, Index x, Index y, Index z)
	{
		return x == 0 || y == 0 || z == 0 ||
			   x == dim.x() - 1 || y == dim.y() - 1 || z == dim.z() - 1;
	}

	//! Expects 'actual' to match 'expected' in every cell, grid edge included. The
	//! tolerance is relative to the largest magnitude in 'expected'. The stencil
	//! terms each cell sums are that large or a few times larger, so float rounding
	//! scales with it. On the problem below, the CPU kernels with and without
	//! fused multiply-adds differ by about 1/30 of the tolerance.
	void expectCellsMatch(const Eigen::VectorXf& actual, const Eigen::VectorXf& expected, const Eigen::Vector3ui& dim, float tolerance)
	{
		ASSERT_EQ(actual.size(), expected.size());

		const float scale = std::max(1.0f, expected.lpNorm<Eigen::Infinity>());
		const auto X = static_cast<Index>(dim.x());
		const auto Y = static_cast<Index>(dim.y());
		const auto Z = static_cast<Index>(dim.z());

		// Guard against a comparison that passes because the edge is all zeros
		int nonzero_edge_cells = 0;
		for (Index z = 0; z < Z; z++)
		{
			for (Index y = 0; y < Y; y++)
			{
				for (Index x = 0; x < X; x++)
				{
					const Index idx = X * Y * z + X * y + x;
					const bool edge = isOnGridEdge(dim, x, y, z);
					if (edge && expected(idx) != 0.0f)
						nonzero_edge_cells++;

					EXPECT_NEAR(actual(idx), expected(idx), tolerance * scale)
						<< "Cell (" << x << ", " << y << ", " << z << ")" << (edge ? " on the grid edge" : "");
				}
			}
		}
		EXPECT_GT(nonzero_edge_cells, 0) << "The expected values vanish on the grid edge";
	}
}

// Runs the CG kernels one step at a time on the CPU and CUDA contexts, and compares
// the residual vector, the direction and q = A·d after the first two steps.
// CgAgreesWithCpu compares only solutions, not these vectors, so it cannot tell
// which kernel is wrong. After one update, it checks that masked cells keep their value.
TEST(Poisson3DCuda, CgStepsMatchCpu)
{
	// Not a multiple of the kernels' 8x8x4 block, so some threads fall outside the grid
	const Eigen::Vector3ui dim{ 12, 10, 9 };
	const auto X = static_cast<Index>(dim.x());
	const auto Y = static_cast<Index>(dim.y());
	const auto Z = static_cast<Index>(dim.z());
	const auto n = X * Y * Z;
	const float h = 0.1f;
	const float k = -2.0f;
	const float o = 0.5f;

	// Relative to the largest magnitude, see expectCellsMatch
	const float tolerance = 1e-5f;

	// The grid edge is active. Only an obstacle of masked cells in the middle
	// holds a fixed Dirichlet value. The active unknowns vary from cell to cell, so every
	// neighbour term of the stencil changes the residual.
	std::vector<unsigned char> skip(n, 0);
	Eigen::VectorXf rhs(n);
	Eigen::VectorXf initial(n);
	for (Index z = 0; z < Z; z++)
	{
		for (Index y = 0; y < Y; y++)
		{
			for (Index x = 0; x < X; x++)
			{
				const Index idx = X * Y * z + X * y + x;
				const bool obstacle = (4 <= x && x < 7) && (4 <= y && y < 6) && (3 <= z && z < 6);
				skip[idx] = obstacle ? 1 : 0;
				initial(idx) = obstacle ? 2.0f : 1.0f + 0.05f * static_cast<float>((3 * x + 5 * y + 7 * z) % 11);
				rhs(idx) = 1.0f + 0.1f * static_cast<float>(x + 2 * y + 3 * z);
			}
		}
	}

	Eigen::VectorXf unknowns_cpu = initial;
	CpuCgProbe cpu{ dim };
	cpu.updatePoissonStencil(h, k, o, { skip.data(), n });
	cpu.setData({ unknowns_cpu.data(), n }, { rhs.data(), n });

	Eigen::VectorXf lhs_cuda = initial;
	CudaCgProbe cuda{ default_ctx, default_ctx->defaultQueue(), dim };
	cuda.updatePoissonStencil(h, k, o, { skip.data(), n });
	cuda.setData(Eigen::Map<Eigen::VectorXf>{ lhs_cuda.data(), n }, Eigen::Map<const Eigen::VectorXf>{ rhs.data(), n });

	// d = r = f - A·u
	cpu.computeInitialResidual();
	cuda.computeInitialResidual();
	{
		SCOPED_TRACE("Residual vector r = f - A·u");
		expectCellsMatch(cuda.residualVector(), cpu.residualVector(), dim, tolerance);
	}
	{
		SCOPED_TRACE("Direction d = r");
		expectCellsMatch(cuda.direction(), cpu.direction(), dim, tolerance);
	}

	// q = A·d
	cpu.computeQ();
	cuda.computeQ();
	{
		SCOPED_TRACE("q = A·d");
		expectCellsMatch(cuda.q(), cpu.q(), dim, tolerance);
	}

	// One update u += alpha·d. The direction is zero in masked cells, so they keep their value.
	cpu.reduceVectors();
	cpu.updateVectors();
	cuda.reduceVectors();
	cuda.updateVectors();

	const Eigen::VectorXf unknowns_cuda = cuda.unknowns();
	EXPECT_NE(unknowns_cuda, initial) << "The CUDA update left the unknowns unchanged";
	EXPECT_NE(unknowns_cpu, initial) << "The CPU update left the unknowns unchanged";
	{
		SCOPED_TRACE("CUDA unknowns");
		expectMaskedCellsUnchanged(unknowns_cuda, initial, skip);
	}
	{
		SCOPED_TRACE("CPU unknowns");
		expectMaskedCellsUnchanged(unknowns_cpu, initial, skip);
	}
}
