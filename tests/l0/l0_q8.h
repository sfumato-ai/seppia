#pragma once

#include "core/memory.h"
#include "kernels/dense/dense.h"
#include "seppia/types.h"

namespace seppia::test::l0 {

class TestQ8Workspace {
  public:
    explicit TestQ8Workspace(Stream stream)
        : buf_(kernels::dense::q8_workspace_bytes()),
          scope_(buf_.data(), buf_.bytes()) {
        kernels::dense::init_q8_workspace(buf_.data(), buf_.bytes(), stream);
    }

  private:
    cuda::DeviceBuffer buf_;
    kernels::dense::Q8WorkspaceScope scope_;
};

}  // namespace seppia::test::l0
