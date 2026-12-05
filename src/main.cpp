#include "cloudbench/cloudbench.hpp"
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>

using namespace cloudbench;
int main(int argc, char **argv) try {
    if (argc < 3 || argc > 5) {
        std::cerr << "usage: cloudbench_cli PACKED_FILE RECORD_BYTES "
                     "[BATCH_POINTS] [REPEATS]\n";
        return 2;
    }
    auto stride = std::stoul(argv[2]);
    if (stride < 12 || stride > 4096)
        throw std::invalid_argument("invalid record width");
    std::ifstream input(argv[1], std::ios::binary | std::ios::ate);
    if (!input || input.tellg() <= 0)
        throw std::runtime_error("empty or unreadable input file");
    Bytes data(static_cast<size_t>(input.tellg()));
    input.seekg(0);
    if (!input.read(reinterpret_cast<char *>(data.data()), data.size()))
        throw std::runtime_error("short input read");
    Block b{data, static_cast<std::uint32_t>(stride)};
    Settings s;
    if (argc >= 4)
        s.batch_points = std::stoull(argv[3]);
    if (argc >= 5)
        s.repeats = std::stoull(argv[4]);
    RawCodec raw;
    ZstdCodec zstd;
    DeltaCodec delta;
    DedupCodec dedup;
    MillimeterCodec mm;
    LivoxRayCodec ray;
    const Codec *codecs[] = {&raw, &zstd, &delta, &mm, &dedup, &ray};
    std::cout
        << "profile,codec,points,retained,frames,frame_bytes,ratio,bpp,"
           "encode_mpps,decode_mpps,encode_p95_ms,decode_p95_ms,required_"
           "mbps,network_mbps,capacity_pps,e2e_p95_ms,queue_peak_ms,"
           "final_lag_ms,lost_xyz,new_xyz,d1_rmse,hausdorff,chamfer_mse\n";
    for (auto profile : {"60k", "1M", "burst"}) {
        s.input_rates = {60'000};
        if (std::string_view(profile) == "1M")
            s.input_rates = {1'000'000};
        if (std::string_view(profile) == "burst")
            s.input_rates = {60'000, 60'000, 1'000'000, 1'000'000};
        for (auto codec : codecs) {
            auto m = benchmark(*codec, b, s);
            std::cout << profile << ',' << codec->name() << ',' << m.points
                      << ',' << m.retained << ',' << m.frames << ','
                      << m.frame_bytes << ',' << m.ratio << ','
                      << m.bits_per_point << ',' << m.encode_mpps << ','
                      << m.decode_mpps << ',' << m.encode_p95_ms << ','
                      << m.decode_p95_ms << ',' << m.required_mbps << ','
                      << m.network_mbps << ',' << m.capacity_pps << ','
                      << m.e2e_p95_ms << ',' << m.queue_peak_ms << ','
                      << m.final_lag_ms << ',' << m.lost_xyz << ',' << m.new_xyz
                      << ',' << m.d1_rmse << ',' << m.hausdorff << ','
                      << m.chamfer_mse << '\n';
        }
    }
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
