#pragma once
#include "../../../dsa_masked_scatter/register/op_host/dsa_masked_scatter_tiling.h"

namespace mk::operators {
struct DualBranchParams {
    DsaMaskedScatterTiling scatter;
    float qEps;
    float kvEps;
};
}
