#include <cuda_runtime.h>

#include <csignal>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>

#ifdef __linux__
#include <sys/prctl.h>
#include <unistd.h>
#endif

namespace {

volatile std::sig_atomic_t g_stop = 0;

void on_signal(int) { g_stop = 1; }

[[noreturn]] void usage(const char* argv0) {
    std::fprintf(stderr, "usage: %s --leave-mib <MiB> [--device <id>]\n", argv0);
    std::exit(2);
}

}  // namespace

int main(int argc, char** argv) {
#ifdef __linux__
    const pid_t orig_ppid = ::getppid();
    (void)::prctl(PR_SET_PDEATHSIG, SIGKILL);
    if (::getppid() != orig_ppid) ::_exit(1);
#endif
    long long leave_mib = -1;
    int device = 0;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--leave-mib") == 0 && i + 1 < argc) {
            leave_mib = std::atoll(argv[++i]);
        } else if (std::strcmp(argv[i], "--device") == 0 && i + 1 < argc) {
            device = std::atoi(argv[++i]);
        } else {
            usage(argv[0]);
        }
    }
    if (leave_mib <= 0) usage(argv[0]);

    struct sigaction sa{};
    sa.sa_handler = on_signal;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    sigaction(SIGINT, &sa, nullptr);
    sigaction(SIGTERM, &sa, nullptr);
    sigaction(SIGHUP, &sa, nullptr);

    cudaError_t err = cudaSetDevice(device);
    if (err != cudaSuccess) {
        std::fprintf(stderr, "vram_balloon: cudaSetDevice(%d): %s\n", device, cudaGetErrorString(err));
        return 1;
    }

    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    err = cudaMemGetInfo(&free_bytes, &total_bytes);
    if (err != cudaSuccess) {
        std::fprintf(stderr, "vram_balloon: cudaMemGetInfo: %s\n", cudaGetErrorString(err));
        return 1;
    }

    constexpr std::size_t k_mib_bytes = std::size_t{1} << 20;
    const std::size_t leave_bytes = static_cast<std::size_t>(leave_mib) * k_mib_bytes;
    void* ptr = nullptr;
    std::size_t alloc_bytes = 0;
    if (free_bytes > leave_bytes) {
        alloc_bytes = ((free_bytes - leave_bytes) / k_mib_bytes) * k_mib_bytes;
        for (int tries = 0; tries < 8 && alloc_bytes > 0; ++tries) {
            err = cudaMalloc(&ptr, alloc_bytes);
            if (err == cudaSuccess) break;
            ptr = nullptr;
            alloc_bytes = alloc_bytes > 16 * k_mib_bytes ? alloc_bytes - 16 * k_mib_bytes : 0;
        }
        if (alloc_bytes > 0 && ptr == nullptr) {
            std::fprintf(stderr, "vram_balloon: cudaMalloc failed: %s\n", cudaGetErrorString(err));
            return 1;
        }
    }

    std::size_t after_free_bytes = 0;
    std::size_t after_total_bytes = 0;
    (void)cudaMemGetInfo(&after_free_bytes, &after_total_bytes);
    std::printf("READY free=%zu MiB allocated=%zu MiB total=%zu MiB\n", after_free_bytes / k_mib_bytes,
                alloc_bytes / k_mib_bytes, after_total_bytes / k_mib_bytes);
    std::fflush(stdout);

    const struct timespec tick{0, 100L * 1000L * 1000L};
    while (!g_stop) nanosleep(&tick, nullptr);

    if (ptr != nullptr) (void)cudaFree(ptr);
    (void)cudaDeviceReset();
    return 0;
}
