#pragma once
#include <array>
#include <cstdint>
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
class LivoxRayCodec final : public Codec {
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
