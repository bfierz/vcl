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

// Include the relevant parts from the library
#include <vcl/math/solver/poissonstencil.h>

VCL_BEGIN_EXTERNAL_HEADERS
// Google test
#include <gtest/gtest.h>
VCL_END_EXTERNAL_HEADERS

namespace
{
	//! Collects the neighbour terms q = R·x that forEachCell reports, by cell index
	template<typename Stencil>
	std::vector<float> neighbourTerms(const Stencil& stencil, const Eigen::VectorXf& x)
	{
		std::vector<float> q(x.size(), -1.0f);
		stencil.forEachCell(x, [&q](Eigen::Index index, float value) { q[index] = value; });
		return q;
	}
}

TEST(PoissonStencil, NamedCoefficientsOf2DGrid)
{
	using namespace Vcl::Mathematics::Solver;

	// 3x2 grid with h = 1 and k = 1: every neighbour coefficient is 1.
	// The cell (1, 1) is masked.
	std::vector<unsigned char> skip{ 0, 0, 0, 0, 1, 0 };
	PoissonStencil<float, 2> stencil{ Eigen::Vector2ui{ 3, 2 } };
	stencil.update(1.0f, 1.0f, 0.0f, { skip.data(), 6 });

	EXPECT_EQ(stencil.size(), 6);

	// Cell (1, 0) has neighbours left, right and above (+y). The cell above is
	// masked, but that empties only its own stencil, not this one.
	EXPECT_FLOAT_EQ(stencil.centre()[1], -3.0f);
	EXPECT_FLOAT_EQ(stencil.left(0)[1], 1.0f);
	EXPECT_FLOAT_EQ(stencil.right(0)[1], 1.0f);
	EXPECT_FLOAT_EQ(stencil.left(1)[1], 0.0f);
	EXPECT_FLOAT_EQ(stencil.right(1)[1], 1.0f);

	// The masked cell has an empty stencil
	EXPECT_EQ(stencil.centre()[4], 0.0f);
	EXPECT_EQ(stencil.left(0)[4], 0.0f);
	EXPECT_EQ(stencil.right(0)[4], 0.0f);
	EXPECT_EQ(stencil.left(1)[4], 0.0f);
	EXPECT_EQ(stencil.right(1)[4], 0.0f);
}

TEST(PoissonStencil, ForEachCellReportsNeighbourTermsOn1DGrid)
{
	using namespace Vcl::Mathematics::Solver;

	std::vector<unsigned char> skip(4, 0);
	PoissonStencil<float, 1> stencil{ 4u };
	stencil.update(1.0f, 1.0f, 0.0f, { skip.data(), 4 });

	const Eigen::VectorXf x = Eigen::VectorXf{ { 1.0f, 2.0f, 4.0f, 8.0f } };
	const std::vector<float> expected{ 2.0f, 5.0f, 10.0f, 4.0f };
	EXPECT_EQ(neighbourTerms(stencil, x), expected);
}

TEST(PoissonStencil, ForEachCellReportsNeighbourTermsOn2DGrid)
{
	using namespace Vcl::Mathematics::Solver;

	// 3x2 grid with h = 1 and k = 1, cell (1, 1) masked:
	//   x = | 3 4 5 |   (row y = 1)
	//       | 0 1 2 |   (row y = 0)
	std::vector<unsigned char> skip{ 0, 0, 0, 0, 1, 0 };
	PoissonStencil<float, 2> stencil{ Eigen::Vector2ui{ 3, 2 } };
	stencil.update(1.0f, 1.0f, 0.0f, { skip.data(), 6 });

	const Eigen::VectorXf x = Eigen::VectorXf::LinSpaced(6, 0.0f, 5.0f);
	const std::vector<float> expected{ 4.0f, 6.0f, 6.0f, 4.0f, 0.0f, 6.0f };
	EXPECT_EQ(neighbourTerms(stencil, x), expected);
}

TEST(PoissonStencil, ForEachCellReportsNeighbourTermsOn3DGrid)
{
	using namespace Vcl::Mathematics::Solver;

	// 2x2x2 grid with h = 1 and k = 1: each cell has one neighbour per axis.
	// With x = cell index, the neighbours of cell c are c^1, c^2 and c^4.
	std::vector<unsigned char> skip(8, 0);
	PoissonStencil<float, 3> stencil{ Eigen::Vector3ui{ 2, 2, 2 } };
	stencil.update(1.0f, 1.0f, 0.0f, { skip.data(), 8 });

	EXPECT_FLOAT_EQ(stencil.left(2)[4], 1.0f);
	EXPECT_FLOAT_EQ(stencil.right(2)[4], 0.0f);

	const Eigen::VectorXf x = Eigen::VectorXf::LinSpaced(8, 0.0f, 7.0f);
	const std::vector<float> expected{ 7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f };
	EXPECT_EQ(neighbourTerms(stencil, x), expected);
}

TEST(PoissonStencil, ForEachCellVisitsNothingOnEmptyGrid)
{
	using namespace Vcl::Mathematics::Solver;

	PoissonStencil<float, 2> stencil{ Eigen::Vector2ui{ 0, 3 } };
	const Eigen::VectorXf x;

	int visits = 0;
	stencil.forEachCell(x, [&visits](Eigen::Index, float) { visits++; });
	EXPECT_EQ(visits, 0);
}
