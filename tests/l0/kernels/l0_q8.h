#pragma once

#include "cuda/buffer.h"
#include "kernels/dense/dense.h"
#include "seppia/types.h"

namespace seppia::test::l0 {

class TestQ8Workspace {
  public:
    explicit TestQ8Workspace(Stream stream)
        : buf_(kernels::dense::q8_workspace_bytes()) {
        kernels::dense::init_q8_workspace(buf_.data(), buf_.bytes(), stream);
    }

    weights::Q8WorkspaceView view() const noexcept { return {buf_.data(), buf_.bytes()}; }

  private:
    cuda::DeviceBuffer buf_;
};

}  // namespace seppia::test::l0
