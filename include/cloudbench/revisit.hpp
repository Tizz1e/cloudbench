#pragma once

#include "cloudbench/cloudbench.hpp"
#include <deque>
#include <limits>
#include <optional>

namespace cloudbench {

// Accumulate registered scans of an append-only map. A nonzero radius permits
// mutual unique, same-tag matches to earlier observations. Ambiguous points
// remain in the map. A zero radius preserves the exact update behavior.
class RevisitEncoder {
  public:
    static constexpr std::size_t max_update_bytes = 64 * 1024 * 1024;
    // An explicit alignment range permits larger displacements only after
    // finding a coherent translation. The radius still controls its residual.
    explicit RevisitEncoder(std::uint32_t radius_mm, std::uint32_t grid_mm = 0,
                            bool align_scans = false, std::uint32_t alignment_range_mm = 0);
    RevisitEncoder(std::uint32_t radius_mm, std::uint32_t grid_mm, bool align_scans,
                   std::uint32_t alignment_range_mm, MapPacking packing);
    // Optionally fit a small rotation around Z after testing a translation.
    RevisitEncoder(std::uint32_t radius_mm, std::uint32_t grid_mm, bool align_scans,
                   std::uint32_t alignment_range_mm, MapPacking packing, bool align_yaw);
    // One call per registered scan. A failed call leaves prior scans queued.
    void queue_scan(Block scan);
    // Emit one update for all queued scans. Call on the latency deadline even
    // if fewer than the usual number of scans arrived.
    Bytes flush();
    std::size_t pending_bytes() const noexcept { return pending.size(); }

  private:
    using Position = std::array<float, 3>;
    using Id = std::uint32_t;
    static constexpr Id no_entry = std::numeric_limits<Id>::max();
    static constexpr unsigned shard_bits = 6;
    struct Cell {
        std::array<std::int32_t, 3> xyz;
        std::uint8_t tag;
        bool operator==(const Cell &) const = default;
    };
    struct Bucket {
        std::uint32_t signature{};
        Id head = no_entry;
        std::uint32_t count() const noexcept;
    };
    struct Shard {
        std::vector<Bucket> buckets;
        std::size_t occupied = 0;
    };
    struct Entry {
        Position xyz;
        Id next;
        std::uint32_t claim;
    };
    std::optional<Cell> cell_for(const Position &xyz, std::uint8_t tag) const noexcept;
    static std::uint64_t cell_hash(const Cell &) noexcept;
    static std::uint32_t signature(const Cell &, std::uint64_t hash) noexcept;
    static std::size_t shard_for(std::uint64_t hash) noexcept;
    std::size_t slot(std::span<const Bucket>, const Cell &,
                     std::uint64_t hash) const noexcept;
    void reserve_cells(Shard &, std::size_t);
    const Bucket *find_cell(const Cell &) const noexcept;

    MapUpdateEncoder encoder;
    double radius;
    double alignment_range;
    double cell_width;
    bool align_scans;
    bool align_yaw;
    std::array<Shard, 1 << shard_bits> cells;
    std::deque<Entry> installed;
    std::uint32_t scan_epoch = 0;
    Bytes pending;
};

} // namespace cloudbench
