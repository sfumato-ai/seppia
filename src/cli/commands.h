#pragma once

#include "seppia/engine.h"

#include <filesystem>

namespace seppia::cli {

int cmd_serve(int argc, char** argv);
int cmd_bench(int argc, char** argv);
int cmd_ppl(int argc, char** argv);
int cmd_validate(int argc, char** argv);
int cmd_warmup(int argc, char** argv);
int cmd_suffix_build(int argc, char** argv);
int cmd_doctor(int argc, char** argv);
int cmd_plan(int argc, char** argv);
int run_gpu_plan_dry_run(const Options& options, bool as_json = false,
                         const std::filesystem::path& json_out_path = {});

}
