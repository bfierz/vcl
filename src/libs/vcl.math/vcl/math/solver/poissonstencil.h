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
			const auto ext = extents();
			const std::array<ptrdiff_t, 3> stride = { 1, ext[0], ext[0] * ext[1] };

			ptrdiff_t index = 0;
			for (ptrdiff_t sz = 0; sz < ext[2]; sz++)
			{
				for (ptrdiff_t sy = 0; sy < ext[1]; sy++)
				{
					for (ptrdiff_t sx = 0; sx < ext[0]; sx++, index++)
					{
						real_t q = 0;
						addNeighbours<0>(q, x, index, sx, ext, stride);
						if constexpr (N > 1)
							addNeighbours<1>(q, x, index, sy, ext, stride);
						if constexpr (N > 2)
							addNeighbours<2>(q, x, index, sz, ext, stride);
						f(static_cast<Eigen::Index>(index), q);
					}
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

		//! Adds the terms of the two neighbours of the cell \p index along \p Axis,
		//! where \p s is the cell's position on that axis
		template<int Axis, typename Vector>
		void addNeighbours(real_t& q, const Vector& x, ptrdiff_t index, ptrdiff_t s, const std::array<ptrdiff_t, 3>& ext, const std::array<ptrdiff_t, 3>& stride) const
		{
			if (s > 0)
				q += x[index - stride[Axis]] * _coeffs[leftSlot(Axis)][index];
			if (s < ext[Axis] - 1)
				q += x[index + stride[Axis]] * _coeffs[rightSlot(Axis)][index];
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
