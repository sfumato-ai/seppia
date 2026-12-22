#pragma once

#include "seppia/draft.h"

#include <memory>

namespace seppia::draft {

std::unique_ptr<Drafter> make_suffix_drafter(const Settings& settings, int max_ctx_tokens,
                                             Stream stream, int vocab_size = 0);

}  // namespace seppia::draft
