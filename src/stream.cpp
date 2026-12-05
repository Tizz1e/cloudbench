#include "cloudbench/cloudbench.hpp"
#include <iostream>
#include <stdexcept>

using namespace cloudbench;
int main(int argc, char **argv) try {
    if (argc < 3)
        throw std::invalid_argument("cloudstream encode CODEC STRIDE [BATCH] | "
                                    "cloudstream decode CODEC");
    RawCodec raw;
    ZstdCodec zstd;
    DeltaCodec delta;
    MillimeterCodec mm;
    LivoxRayCodec ray;
    DedupCodec dedup;
    const Codec *available[] = {&raw, &zstd, &delta, &mm, &dedup, &ray};
    const Codec *codec = nullptr;
    for (auto c : available)
        if (c->name() == argv[2])
            codec = c;
    if (!codec)
        throw std::invalid_argument("unknown codec");
    std::string mode = argv[1];
    bool encoding = mode == "encode";
    if (!(encoding ? argc == 4 || argc == 5 : mode == "decode" && argc == 3))
        throw std::invalid_argument("invalid stream arguments");
    unsigned stride = 12;
    size_t read_size = 24;
    if (encoding) {
        auto width = std::stoul(argv[3]);
        auto batch = argc == 5 ? std::stoull(argv[4]) : 8192;
        if (width < 12 || width > 4096 || !batch ||
            batch > 64u * 1024 * 1024 / width)
            throw std::invalid_argument("invalid batch layout");
        stride = width;
        read_size = batch * stride;
    }
    Bytes buf(read_size);
    for (;;) {
        std::cin.read(reinterpret_cast<char *>(buf.data()), read_size);
        size_t got = std::cin.gcount();
        if (std::cin.bad())
            throw std::runtime_error("input error");
        if (!got)
            break;
        Bytes result;
        if (encoding) {
            result = codec->encode({View(buf).first(got), stride});
        } else {
            if (got != 24)
                throw std::runtime_error("short frame header");
            buf.resize(frame_size(View(buf).first(24)));
            auto tail = buf.size() - 24;
            if (tail &&
                !std::cin.read(reinterpret_cast<char *>(buf.data() + 24), tail))
                throw std::runtime_error("short frame payload");
            result = codec->decode(buf).records;
        }
        std::cout
            .write(reinterpret_cast<const char *>(result.data()), result.size())
            .flush();
        if (!std::cout)
            throw std::runtime_error("output error");
    }
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
