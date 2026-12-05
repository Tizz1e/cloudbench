#pragma once
#include <array>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <limits>
#include <span>
#include <string>
#include <vector>

namespace cloudbench {
using Bytes = std::vector<std::uint8_t>;
using View = std::span<const std::uint8_t>;

// Packed records begin with little-endian float32 XYZ, followed by arbitrary
// fixed-size attributes. The application agrees on their schema per stream.
struct Block {
    View records;
    std::uint32_t stride;
};
struct Decoded {
    Bytes records;
    std::uint32_t stride, input_count;
};

enum class Fidelity { exact, ordered_subset, geometry };

class Codec {
  public:
    virtual ~Codec() = default;
    virtual std::string name() const = 0;
    virtual Fidelity fidelity() const { return Fidelity::exact; }
    virtual Bytes encode(Block block) const = 0;
    virtual Decoded decode(View frame) const = 0;
};
class RawCodec final : public Codec {
  public:
    std::string name() const override;
    Bytes encode(Block) const override;
    Decoded decode(View) const override;
};
class ZstdCodec final : public Codec {
  public:
    std::string name() const override;
    Bytes encode(Block) const override;
    Decoded decode(View) const override;
};
class DeltaCodec final : public Codec {
  public:
    std::string name() const override;
    Bytes encode(Block) const override;
    Decoded decode(View) const override;
};
class MillimeterCodec final : public Codec {
  public:
    std::string name() const override;
    Bytes encode(Block) const override;
    Decoded decode(View) const override;
};
class DedupCodec final : public Codec {
  public:
    Fidelity fidelity() const override { return Fidelity::ordered_subset; }
    std::string name() const override;
    Bytes encode(Block) const override;
    Decoded decode(View) const override;
};

enum class MapPacking { millimeter, morton, morton_bcc, morton_bcc_compact };

// One encoder per ordered map stream. Positions must already share a frame.
// Input is packed XYZ+tag (13 bytes) or packed Livox (19 bytes). Output is a
// frame of new XYZ+tag records, or no bytes if the map has not changed.
// With Morton packing, a nonzero grid_mm enables bounded-error map updates.
// The body-centered variant requires a positive even grid edge in millimeters.
// The compact variant can use an extra exact Morton lane for collision exceptions.
class MapUpdateEncoder {
  public:
    static constexpr std::uint32_t record_size = 13;
    explicit MapUpdateEncoder(MapPacking packing = MapPacking::millimeter,
                              std::uint32_t grid_mm = 0);
    Bytes encode(Block);

  private:
    using Record = std::array<std::uint8_t, record_size>;
    struct Hash {
        std::size_t operator()(const Record &) const noexcept;
    };
    using PointId = std::uint32_t;
    static constexpr PointId no_point = std::numeric_limits<PointId>::max();
    struct StoredPoint {
        Record key;
        std::uint8_t negative_zero_axes = 0;
        Record original() const noexcept;
    };
    struct Shard {
        std::vector<PointId> point_ids;
        std::size_t count = 0;
    };
    struct RepresentativeShard {
        std::vector<std::uint32_t> hashes;
        std::vector<PointId> point_ids;
        std::size_t count = 0;
    };
    static constexpr unsigned shard_bits = 6;
    static std::size_t shard_index(std::size_t hash) noexcept;
    template <class Pool>
    static std::size_t slot(const Pool &, std::span<const PointId>, const Record &,
                            std::size_t hash) noexcept;
    template <class Pool>
    static void reserve_points(Shard &, const Pool &, std::size_t count);
    static std::uint32_t representative_hash(std::size_t hash) noexcept;
    static std::size_t representative_shard(std::uint32_t hash) noexcept;
    std::size_t representative_slot(const RepresentativeShard &, const Record &,
                                    std::uint32_t hash) const noexcept;
    static void reserve_representatives(RepresentativeShard &, std::size_t count);
    void erase_representative(const Record &) noexcept;
    MapPacking packing;
    std::uint32_t grid_mm;
    std::deque<StoredPoint> stored_points;
    std::array<Shard, 1 << shard_bits> seen;
    // Both indexes refer to the same stable points.
    std::array<RepresentativeShard, 1 << shard_bits> representatives;
};
Decoded decode_map_update(View frame);

// Return the complete frame extent from its 24-byte prefix, for a TCP reader.
std::size_t frame_size(View header);
struct Settings {
    std::size_t batch_points = 8192;
    double channel_bps = 2'000'000;
    std::uint32_t tcp_mss = 1460, tcp_ip_header = 40;
    // Applied cyclically, one entry per batch.
    std::vector<double> input_rates = {60'000};
    std::size_t repeats = 3;
};
struct GeometryMetrics {
    std::size_t unique_in{}, unique_out{}, missing{}, introduced{};
    double forward_mse{}, reverse_mse{}, hausdorff{};
};
GeometryMetrics compare_geometry(Block original, Block restored);
struct TaggedMapMetrics {
    std::size_t reference{}, received{}, matched{}, missing{}, extra{}, shifted{};
    double matched_rmse_m{}, max_shift_m{};
    std::size_t reference_duplicates{}, received_duplicates{};
};
// Maximum-cardinality one-to-one matching of same-tag positions. Blocks use
// the packed 13-byte XYZ+tag or 19-byte Livox layout. Tolerance is in meters.
TaggedMapMetrics compare_tagged_map(Block reference, Block received, double tolerance);
// Read the packed records in chunks to keep only the in-memory matching data.
TaggedMapMetrics compare_tagged_map_files(const std::filesystem::path &reference,
                                         const std::filesystem::path &received, double tolerance,
                                         std::uint32_t reference_stride = 13,
                                         std::uint32_t received_stride = 13);
struct Metrics {
    std::uint64_t points{}, retained{}, frames{}, frame_bytes{},
        network_bytes{};
    double ratio{}, bits_per_point{}, encode_mpps{}, decode_mpps{};
    double encode_p95_ms{}, decode_p95_ms{}, required_mbps{}, network_mbps{},
        capacity_pps{};
    double d1_rmse{}, hausdorff{}, chamfer_mse{};
    double e2e_p95_ms{}, queue_peak_ms{}, final_lag_ms{};
    // Exact set-based geometry checks; multiplicity is captured by retained.
    std::uint64_t lost_xyz{}, new_xyz{};
};
Metrics benchmark(const Codec &, Block, const Settings & = {});
} // namespace cloudbench
