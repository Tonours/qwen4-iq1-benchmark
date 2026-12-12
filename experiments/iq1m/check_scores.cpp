#include "model/Qwen4PrefillScores.hpp"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <iostream>

#ifdef NDEBUG
#error "These checks require assertions enabled"
#endif

using splash::model::Qwen4PrefillScores;

int main() {
  constexpr uint32_t limit = SPLASH_MAXIMUM_CONTEXT_TOKENS;
  constexpr uint32_t width = ((limit + SPLASH_SPECULATIVE_SCRATCH_TOKENS) / BLOCK_INDEXER_BLOCK + 1 +
                              BLOCK_INDEXER_TILE_SLACK + 31) / 32 * 32;
  constexpr uint32_t fullRows = Qwen4PrefillScores::nativeRows(limit);
  static_assert(fullRows == 32 && width == 262176);
  static_assert(Qwen4PrefillScores::nativeRows(262144) == 256);
  constexpr uint64_t capacity = uint64_t{fullRows} * width;
  static_assert(capacity * sizeof(float) == 33558528);
  constexpr auto batch = [](uint64_t blocks) { return Qwen4PrefillScores{fullRows, width}.fit(blocks); };
  static_assert(batch(0).rows == fullRows && batch(0).stride == width);
  static_assert(batch(width + 1).rows == fullRows && batch(width + 1).stride == width);
  static_assert(batch(UINT64_MAX).rows == fullRows && batch(UINT64_MAX).stride == width);
  static_assert(batch(513).rows == 2048 && batch(513).stride == 544);
  static_assert(batch(114688 / 4).rows == 288 && batch(114688 / 4).stride == 28672);
  static_assert(batch(limit / 4).rows == fullRows);

  for (uint32_t blocks = 1; blocks <= width; ++blocks) {
    const auto [rows, stride] = batch(blocks);
    assert(stride >= blocks && stride <= width && stride % BLOCK_INDEXER_SCORE_BLOCKS == 0);
    assert(stride - blocks < BLOCK_INDEXER_SCORE_BLOCKS);
    assert(rows >= fullRows && rows <= SPLASH_PREFILL_TOKEN_BUDGET && rows % BLOCK_INDEXER_SCORE_ROWS == 0);
    assert(uint64_t{rows} * stride <= capacity);
    assert(rows == SPLASH_PREFILL_TOKEN_BUDGET || (uint64_t{rows} + BLOCK_INDEXER_SCORE_ROWS) * stride > capacity);
  }
  for (uint32_t end : {2052u, 2063u, 8192u, 32767u, 114687u, 114688u, 131073u, 300020u, limit}) {
    for (uint32_t count = 1; count <= SPLASH_PREFILL_TOKEN_BUDGET; ++count) {
      const auto [rows, stride] = batch(end / BLOCK_INDEXER_BLOCK);
      uint32_t written = 0;
      for (uint32_t offset = 0; offset < count; offset += rows) {
        const auto n = std::min(rows, count - offset);
        const auto complete = (end - count + offset + n) / BLOCK_INDEXER_BLOCK;
        assert(complete <= stride && uint64_t{n - 1} * stride + complete <= capacity);
        assert(offset == written);
        written += n;
      }
      assert(written == count);
    }
  }
  std::cout << "Checked " << width << " block counts and 18432 prompt tails.\n";
}
