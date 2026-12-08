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
#pragma once

// VCL configuration
#include <vcl/config/global.h>
#include <vcl/config/eigen.h>

// C++ standard library
#include <array>
#include <cstddef>
#include <type_traits>
#include <utility>

// VCL
#include <vcl/core/contract.h>
#include <vcl/math/solver/poisson.h>

namespace Vcl::Mathematics::Solver
{
	//! Type of the grid dimensions of an N-dimensional Poisson problem:
	//! the cell count for 1D grids, a vector of cell counts per axis otherwise.
	template<int N>
	using PoissonGridDim = std::conditional_t<N == 1, unsigned int, Eigen::Matrix<unsigned int, N, 1>>;

	/*!
	 * \brief Stencil of the Poisson problem (k·Δ + o)·u = f on an N-dimensional grid.
	 *
	 * Owns the grid dimensions and one coefficient vector per stencil entry:
	 * the centre, then the left and right neighbour of each axis. Cells are
	 * stored with x running fastest, then y, then z. See makePoissonStencil for
	 * the coefficients and the mask semantics.
	 */
	template<typename Real, int N>
	class PoissonStencil
	{
		static_assert(N >= 1 && N <= 3, "Poisson stencils are defined for 1D, 2D and 3D grids");

	public:
		using real_t = Real;
		using vector_t = Eigen::Matrix<real_t, Eigen::Dynamic, 1>;
		using dim_t = PoissonGridDim<N>;
		using skip_t = Eigen::Map<const Eigen::Matrix<unsigned char, Eigen::Dynamic, 1>>;

		explicit PoissonStencil(dim_t dim)
		: _dim{ dim }
		{
			const auto ext = extents();
			const Eigen::Index cells = ext[0] * ext[1] * ext[2];
			for (auto& coeffs : _coeffs)
				coeffs.setZero(cells);
		}

		//! \returns The dimensions of the grid
		const dim_t& dim() const { return _dim; }

		//! \returns The number of cells of the grid
		Eigen::Index size() const { return centre().size(); }

		//! \returns The centre coefficient of every cell. A cell is active exactly when it is nonzero.
		const vector_t& centre() const { return _coeffs[CentreSlot]; }

		//! \returns The coefficient of every cell's left neighbour along \p axis
		const vector_t& left(int axis) const
		{
			VclRequire(0 <= axis && axis < N, "Axis is part of the grid");
			return _coeffs[leftSlot(axis)];
		}

		//! \returns The coefficient of every cell's right neighbour along \p axis
		const vector_t& right(int axis) const
		{
			VclRequire(0 <= axis && axis < N, "Axis is part of the grid");
			return _coeffs[rightSlot(axis)];
		}

		//! Rebuilds the coefficients of the problem (k·Δ + o)·u = f with grid spacing \p h and skip mask \p skip
		void update(real_t h, real_t k, real_t o, skip_t skip)
		{
			build(h, k, o, skip, std::make_index_sequence<NrSlots>{});
		}

		/*!
		 * \brief Visits every cell in storage order.
		 *
		 * Calls \p f(index, q) for each cell, where q = R·x is the sum of the
		 * cell's neighbour terms (the off-diagonal part of the stencil applied to
		 * \p x). A neighbour outside the grid counts as zero.
		 */
		template<typename Vector, typename Func>
		void forEachCell(const Vector& x, Func&& f) const
		{
			if (size() == 0)
				return;

			const auto ext = extents();
			const std::array<ptrdiff_t, 3> stride = { 1, ext[0], ext[0] * ext[1] };

			// Raw pointers keep the coefficient lookups out of the cell loop
			const real_t* xs = x.data();
			std::array<const real_t*, N> left_coeffs;
			std::array<const real_t*, N> right_coeffs;
			for (int axis = 0; axis < N; axis++)
			{
				left_coeffs[axis] = _coeffs[leftSlot(axis)].data();
				right_coeffs[axis] = _coeffs[rightSlot(axis)].data();
			}

			// Whether a cell has a neighbour on each side, per axis. The edge flags of
			// the x axis are constants of the visit below, so the inner loop over the
			// interior of a row has no edge checks.
			std::array<bool, N> has_left;
			std::array<bool, N> has_right;
			const auto visit = [&](ptrdiff_t index, bool x_left, bool x_right) {
				real_t q = 0;
				addNeighbours(q, xs, index, x_left, x_right, stride[0], left_coeffs[0], right_coeffs[0]);
				if constexpr (N > 1)
					addNeighbours(q, xs, index, has_left[1], has_right[1], stride[1], left_coeffs[1], right_coeffs[1]);
				if constexpr (N > 2)
					addNeighbours(q, xs, index, has_left[2], has_right[2], stride[2], left_coeffs[2], right_coeffs[2]);
				f(static_cast<Eigen::Index>(index), q);
			};

			const ptrdiff_t last_x = ext[0] - 1;
			ptrdiff_t row = 0;
			for (ptrdiff_t sz = 0; sz < ext[2]; sz++)
			{
				if constexpr (N > 2)
				{
					has_left[2] = sz > 0;
					has_right[2] = sz < ext[2] - 1;
				}
				for (ptrdiff_t sy = 0; sy < ext[1]; sy++, row += ext[0])
				{
					if constexpr (N > 1)
					{
						has_left[1] = sy > 0;
						has_right[1] = sy < ext[1] - 1;
					}

					visit(row, false, last_x > 0);
					for (ptrdiff_t sx = 1; sx < last_x; sx++)
						visit(row + sx, true, true);
					if (last_x > 0)
						visit(row + last_x, true, false);
				}
			}
		}

	private:
		//! Number of coefficient vectors: the centre and two neighbours per axis
		static constexpr int NrSlots = 2 * N + 1;

		//! Coefficient layout: centre, then (left, right) for x, y and z.
		//! It matches the parameter order of makePoissonStencil.
		static constexpr int CentreSlot = 0;
		static constexpr int leftSlot(int axis) { return 1 + 2 * axis; }
		static constexpr int rightSlot(int axis) { return leftSlot(axis) + 1; }

		//! \returns The cell count along each axis, 1 for the axes beyond N
		std::array<ptrdiff_t, 3> extents() const
		{
			if constexpr (N == 1)
				return { static_cast<ptrdiff_t>(_dim), 1, 1 };
			else if constexpr (N == 2)
				return { static_cast<ptrdiff_t>(_dim.x()), static_cast<ptrdiff_t>(_dim.y()), 1 };
			else
				return { static_cast<ptrdiff_t>(_dim.x()), static_cast<ptrdiff_t>(_dim.y()), static_cast<ptrdiff_t>(_dim.z()) };
		}

		//! Adds the terms of the two neighbours of the cell \p index along one axis,
		//! skipping a side that lies outside the grid. \p stride is the axis' index step.
		static void addNeighbours(real_t& q, const real_t* x, ptrdiff_t index, bool has_left, bool has_right, ptrdiff_t stride, const real_t* left, const real_t* right)
		{
			if (has_left)
				q += x[index - stride] * left[index];
			if (has_right)
				q += x[index + stride] * right[index];
		}

		template<size_t... Slot>
		void build(real_t h, real_t k, real_t o, skip_t skip, std::index_sequence<Slot...>)
		{
			using map_t = Eigen::Map<vector_t>;
			makePoissonStencil<real_t>(_dim, h, k, o, map_t{ _coeffs[Slot].data(), _coeffs[Slot].size() }..., skip);
		}

		//! Dimensions of the grid
		dim_t _dim;

		//! Coefficient vectors, laid out as described at CentreSlot
		std::array<vector_t, NrSlots> _coeffs;
	};
}
