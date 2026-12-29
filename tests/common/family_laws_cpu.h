#pragma once

#include "matrix_ledger.h"
#include "models/common/registry.h"
#include "synthetic/synthetic_api.h"

namespace seppia::test::laws {

void run_family_caps_contract(MatrixLedger& ledger);
void run_non_runtime_reject_contract(MatrixLedger& ledger);
void run_u4_host_contract(const models::Family& fam, const synthetic::SyntheticFamily* sf,
                          MatrixLedger& ledger);
void run_sdk_wire_replay_golden(MatrixLedger& ledger);

}  // namespace seppia::test::laws
