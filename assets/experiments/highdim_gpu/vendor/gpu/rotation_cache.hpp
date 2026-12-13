#pragma once
#include "accel.hpp"
#include <cstdlib>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>

namespace exact_accel {
struct FileLock {
    int fd;
    explicit FileLock(const std::filesystem::path& file):fd(open(file.c_str(),O_CREAT|O_RDWR,0600)) {
        if (fd < 0 || flock(fd,LOCK_EX)) {
            if (fd >= 0) close(fd);
            throw std::runtime_error("Could not lock the BBOB rotation cache");
        }
    }
    ~FileLock() { close(fd); }
};

inline std::uint64_t mix(std::uint64_t hash, const std::vector<double>& row) {
    const auto* p = reinterpret_cast<const unsigned char*>(row.data());
    for (size_t j=0;j<row.size()*sizeof(double);++j) {
        hash ^= p[j];
        hash *= UINT64_C(1099511628211);
    }
    return hash;
}

inline constexpr std::uint64_t basis=UINT64_C(14695981039346656037);

inline Matrix read_rotation(const std::filesystem::path& path, int d) {
    namespace fs = std::filesystem;
    const size_t bytes=d*sizeof(double);
    if (!fs::exists(path) || fs::file_size(path)!=bytes*d+sizeof(std::uint64_t)) return {};
    std::ifstream in(path,std::ios::binary);
    std::uint64_t hash=basis,expected=0;
    Matrix m(d,std::vector<double>(d));
    for (auto& row:m) {
        in.read(reinterpret_cast<char*>(row.data()),bytes);
        hash=mix(hash,row);
    }
    in.read(reinterpret_cast<char*>(&expected),sizeof(expected));
    return in && hash==expected ? std::move(m) : Matrix{};
}

template<class Compute>
Matrix rotation(long seed, int d, Compute compute) {
    const char* location = std::getenv("SOEA_ROTATION_CACHE");
    if (!location || !*location) return compute(seed,d);
    namespace fs = std::filesystem;
    const auto version = "reference-exact-mgs-e9f8fd520c4ab71a4";
    const auto folder = fs::path(location)/version;
    fs::create_directories(folder);
    auto path=folder/(std::to_string(d)+"-"+std::to_string(seed)+".bin");
    FileLock lock(path.string()+".lock");
    const size_t bytes=d*sizeof(double);
    auto m=read_rotation(path,d);
    if (!m.empty()) return m;
    const char* shared=std::getenv("SOEA_ROTATION_CACHE_FALLBACK");
    if (shared && *shared)
        m=read_rotation(fs::path(shared)/version/path.filename(),d);
    if (m.empty()) m=compute(seed,d);
    const auto temporary=path.string()+".tmp."+std::to_string(getpid());
    std::ofstream out(temporary,std::ios::binary);
    std::uint64_t hash=basis;
    for (const auto& row:m) {
        out.write(reinterpret_cast<const char*>(row.data()),bytes);
        hash=mix(hash,row);
    }
    out.write(reinterpret_cast<const char*>(&hash),sizeof(hash));
    out.close();
    if (out) fs::rename(temporary,path);
    else fs::remove(temporary);
    return m;
}
}
