#include "cloudbench/cloudbench.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>
using namespace cloudbench;
Bytes read_bytes(const char *path) {
    std::ifstream in(path, std::ios::binary);
    if (!in)
        throw std::runtime_error("cannot open XYZ file");
    std::array<uint8_t, 64 * 1024> buffer;
    Bytes data;
    std::error_code size_error;
    const auto size = std::filesystem::file_size(path, size_error);
    if (!size_error && size <= data.max_size())
        data.reserve(static_cast<size_t>(size));
    while (in) {
        in.read(reinterpret_cast<char *>(buffer.data()), buffer.size());
        data.insert(data.end(), buffer.begin(), buffer.begin() + in.gcount());
    }
    if (in.bad())
        throw std::runtime_error("cannot read XYZ file");
    return data;
}
int main(int argc, char **argv) try {
    if ((argc == 5 || argc == 6) && std::string_view(argv[1]) == "tagged") {
        const auto stride = argc == 6 && std::string_view(argv[5]) == "19" ? 19u : 13u;
        if (argc == 6 && stride == 13 && std::string_view(argv[5]) != "13")
            throw std::invalid_argument("tagged reference stride must be 13 or 19");
        char *end = nullptr;
        const auto tolerance = std::strtod(argv[4], &end);
        if (end == argv[4] || *end != '\0')
            throw std::invalid_argument("invalid tagged map tolerance");
        const auto metrics = compare_tagged_map_files(argv[2], argv[3], tolerance, stride);
        std::cout << "reference,received,matched,missing,extra,shifted,"
                     "matched_rmse_m,max_shift_m,reference_duplicates,received_duplicates\n"
                  << metrics.reference << ',' << metrics.received << ',' << metrics.matched << ','
                  << metrics.missing << ',' << metrics.extra << ',' << metrics.shifted << ','
                  << std::setprecision(17) << metrics.matched_rmse_m << ',' << metrics.max_shift_m
                  << ',' << metrics.reference_duplicates << ',' << metrics.received_duplicates
                  << '\n';
        return 0;
    }
    if (argc != 3)
        throw std::runtime_error(
            "cloudquality ORIGINAL_XYZ_F32 DECODED_XYZ_F32 | "
            "cloudquality tagged REFERENCE RECEIVED TOLERANCE_M [REFERENCE_STRIDE]");
    auto src = read_bytes(argv[1]), out = read_bytes(argv[2]);
    auto g = compare_geometry({src, 12}, {out, 12});
    std::cout
        << "input,output,unique_in,unique_out,d1_rmse,hausdorff,chamfer_mse\n"
        << src.size() / 12 << ',' << out.size() / 12 << ',' << g.unique_in
        << ',' << g.unique_out << ','
        << std::sqrt(std::max(g.forward_mse, g.reverse_mse)) << ','
        << g.hausdorff << ',' << (g.forward_mse + g.reverse_mse) / 2 << '\n';
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
