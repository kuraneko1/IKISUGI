// hy4flash family scaffold: architecture verification rule (header-only, no GPU).
#include <cassert>
#include <iostream>

#include "../../src/hy4flash/hy4flash_arch.hpp"

int main() {
    using namespace strata::hy4flash;
    assert(verify_architecture("hy_v4_flash"));
    assert(!verify_architecture("hy_v4"));
    assert(!verify_architecture("qwen35moe"));
    assert(!verify_architecture(""));
    assert(kLayers == 42);
    assert(kRoutedExperts == 512);
    assert(kExpertsPerToken == 16);
    assert(kContextTokens == 1048576);
    std::cout << "hy4flash_arch_test ok\n";
    return 0;
}
