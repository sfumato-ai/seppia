#include "core/os.h"

#include <cstdio>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <io.h>
#include <windows.h>
#else
#include <sys/ioctl.h>
#include <unistd.h>
#endif

namespace seppia::os {

bool is_tty(int fd) noexcept {
    if (fd < 0) return false;
#ifdef _WIN32
    return ::_isatty(fd) != 0;
#else
    return ::isatty(fd) != 0;
#endif
}

bool is_tty_stdout() noexcept {
#ifdef _WIN32
    return is_tty(::_fileno(stdout));
#else
    return is_tty(STDOUT_FILENO);
#endif
}

int terminal_cols() noexcept {
#ifdef _WIN32
    CONSOLE_SCREEN_BUFFER_INFO csbi{};
    if (::GetConsoleScreenBufferInfo(::GetStdHandle(STD_OUTPUT_HANDLE), &csbi)) {
        const int w = static_cast<int>(csbi.srWindow.Right - csbi.srWindow.Left + 1);
        return w >= 40 ? w : 0;
    }
    return 0;
#else
    struct winsize ws {};
    if (::ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) == 0 && ws.ws_col >= 40) {
        return static_cast<int>(ws.ws_col);
    }
    return 0;
#endif
}

bool enable_vt_output() noexcept {
#ifdef _WIN32
    HANDLE handle = ::GetStdHandle(STD_OUTPUT_HANDLE);
    if (handle == INVALID_HANDLE_VALUE || handle == nullptr) return false;
    DWORD mode = 0;
    if (::GetConsoleMode(handle, &mode) == 0) return false;
    if ((mode & ENABLE_VIRTUAL_TERMINAL_PROCESSING) != 0) return true;
    return ::SetConsoleMode(handle, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING) != 0;
#else
    return true;
#endif
}

bool enable_utf8_output() noexcept {
#ifdef _WIN32
    if (::GetConsoleOutputCP() == CP_UTF8) return true;
    return ::SetConsoleOutputCP(CP_UTF8) != 0;
#else
    return true;
#endif
}

}  // namespace seppia::os
