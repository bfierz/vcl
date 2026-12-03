/*
 * This file is part of the Visual Computing Library (VCL) release under the
 * MIT license.
 *
 * Copyright (c) 2014 Basil Fierz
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
#include <vcl/core/contract.h>

// C++ standard library
#include <iostream>

// C runtime library
#include <cstdarg>

#ifdef VCL_CONTRACT

VCL_BEGIN_EXTERNAL_HEADERS
#	include <fmt/format.h>
#	include <fmt/printf.h>
VCL_END_EXTERNAL_HEADERS

namespace Vcl::Assert
{
	enum class QueryAnswer
	{
		IgnoreOnce = 1,
		IgnoreForEver = 2,
		Debug = 3
	};

#	ifdef VCL_ABI_WINAPI

#		include <windows.h>

	// Register a windows hook to change the message box layout
	thread_local HHOOK hhk = nullptr;

	LRESULT CALLBACK CBTProc(INT nCode, WPARAM wParam, LPARAM lParam)
	{
		HWND hChildWnd; // msgbox is "child"
		// notification that a window is about to be activated
		// window handle is wParam
		if (nCode == HCBT_ACTIVATE)
		{
			// set window handles
			hChildWnd = (HWND)wParam;
			//to get the text of the Yes button
			UINT result;
			if (GetDlgItem(hChildWnd, IDIGNORE) != nullptr)
			{
				result = SetDlgItemTextA(hChildWnd, IDIGNORE, "Ignore forever");
			}
			if (GetDlgItem(hChildWnd, IDRETRY) != nullptr)
			{
				result = SetDlgItemTextA(hChildWnd, IDRETRY, "Ignore once");
			}
			if (GetDlgItem(hChildWnd, IDABORT) != nullptr)
			{
				result = SetDlgItemTextA(hChildWnd, IDABORT, "Debug");
			}

			// exit CBT hook
			UnhookWindowsHookEx(hhk);
		}
		// otherwise, continue with any possible chained hooks
		else
		{
			CallNextHookEx(hhk, nCode, wParam, lParam);
		}
		return 0;
	}

	INT CBTMessageBox(HWND hwnd, const char* message, const char* title, UINT type)
	{
		hhk = SetWindowsHookEx(WH_CBT, &CBTProc, 0, GetCurrentThreadId());
		return MessageBoxA(hwnd, message, title, type);
	}

	QueryAnswer queryUser(const char* title, const char* message)
	{
		// Without a debugger, the dialog blocks non-interactive runs (e.g. CI)
		// and breaking would raise an unhandled exception
		if (!IsDebuggerPresent())
		{
			std::cerr << title << ": " << message << std::endl;
			return QueryAnswer::IgnoreOnce;
		}

		int result = CBTMessageBox(nullptr, message, title, MB_ABORTRETRYIGNORE);

		if (result == IDIGNORE)
		{
			return QueryAnswer::IgnoreForEver;
		} else if (result == IDRETRY)
		{
			return QueryAnswer::IgnoreOnce;
		} else if (result == IDABORT)
		{
			return QueryAnswer::Debug;
		} else
		{
			return QueryAnswer::IgnoreOnce;
		}
	}
#	else

	QueryAnswer queryUser(const char* title, const char* message)
	{
		using namespace std;

		char answer = 0;
		cout << title << endl
			 << message << endl
			 << "(i)gnore for ever | ignore (o)nce | (d)ebug? ";

		while (true)
		{
			cin >> answer;
			switch (answer)
			{
			case 'i':
				return QueryAnswer::IgnoreForEver;
			case 'o':
				return QueryAnswer::IgnoreOnce;
			case 'd':
				return QueryAnswer::Debug;
			}
			cout << endl
				 << "Unexpected input('" << answer << "')! Choose either (i)gnore | (d)ebug: ";
		}
	}

#	endif

	bool handleAssert(const char* title, const char* message, bool* b)
	{
		QueryAnswer result = queryUser(title, message);

		switch (result)
		{
		case QueryAnswer::IgnoreForEver:
			*b = true;
			return false;

		case QueryAnswer::IgnoreOnce:
			*b = false;
			return false;

		case QueryAnswer::Debug:
			*b = false;
			return true;
		}

		*b = false;
		return false;
	}

	bool handleAssert(const char* type, const char* file, size_t line, const char* expr, const char* description, const char* note, bool& ignore)
	{
		if (note)
		{
			auto msgbuf = fmt::sprintf("%s in %s:%d:\n '%s' \n %s \n %s \n", type, file, line, expr, description, note);
			return handleAssert("Contract Violation", msgbuf.data(), &ignore);
		} else
		{
			auto msgbuf = fmt::sprintf("%s in %s:%d:\n '%s' \n %s \n", type, file, line, expr, description);
			return handleAssert("Contract Violation", msgbuf.data(), &ignore);
		}
	}

	bool handleAssert(const char* type, const char* file, size_t line, const char* expr, const char* description, const std::string& note, bool& ignore)
	{
		return handleAssert(type, file, line, expr, description, note.c_str(), ignore);
	}
}

#endif

namespace Vcl { namespace ThrowawayTidyGate {
	typedef int Index;
	const char* name = NULL;
}}
