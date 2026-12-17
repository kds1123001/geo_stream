/* c_backend\geo_core.c */
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include "zstd.h"

#ifdef _WIN32
#define GEO_API __declspec(dllexport)
#define fseek_64 _fseeki64
#define ftell_64 _ftelli64
#else
#define GEO_API
#define fseek_64 fseeko
#define ftell_64 ftello
#endif

#pragma pack(push, 1)
typedef struct {
    char     magic[4];
    uint16_t version;
    uint16_t flags;
    uint64_t morton_code;
    uint8_t  lod_level;
    uint8_t  child_mask;
    uint16_t reserved;
    float    geometric_error;
    double   origin[3];
    float    scale[3];
    uint32_t payload_size;
} GtileHeader;

typedef struct {
    uint64_t morton_code;
    uint64_t file_offset;
    uint32_t byte_len;
    float    geometric_error;
} StreamIndexEntry;
#pragma pack(pop)

typedef char assert_header_size[(sizeof(GtileHeader) == 64) ? 1 : -1];

enum {
    GTILE_FLAG_ZSTD = 1u << 0,
    GTILE_FLAG_RGB  = 1u << 1
};

static inline uint64_t split_by_3(uint32_t a) {
    uint64_t x = a & 0x1FFFFFU;
    x = (x | x << 32) & 0x1F00000000FFFFULL;
    x = (x | x << 16) & 0x1F0000FF0000FFULL;
    x = (x | x << 8)  & 0x100F00F00F00F00FULL;
    x = (x | x << 4)  & 0x10C30C30C30C30C3ULL;
    x = (x | x << 2)  & 0x1249249249249249ULL;
    return x;
}

GEO_API uint64_t geo_morton3d(uint32_t x, uint32_t y, uint32_t z) {
    return split_by_3(x) | (split_by_3(y) << 1) | (split_by_3(z) << 2);
}

GEO_API const char* geo_zstd_version(void) {
    return ZSTD_versionString();
}

GEO_API size_t geo_encode_tile(
    const double* xyz,
    const uint8_t* rgb,
    size_t n_pts,
    uint64_t morton_code,
    uint8_t lod_level,
    uint8_t child_mask,
    float geometric_error,
    int zstd_level,
    uint8_t* out_buf,
    size_t out_cap
) {
    if (!xyz || n_pts == 0 || !out_buf || out_cap < sizeof(GtileHeader)) return 0;

    double min_p[3] = { xyz[0], xyz[1], xyz[2] };
    double max_p[3] = { xyz[0], xyz[1], xyz[2] };
    for (size_t i = 1; i < n_pts; i++) {
        for (int a = 0; a < 3; a++) {
            double v = xyz[i * 3 + a];
            if (!isfinite(v)) return 0;
            if (v < min_p[a]) min_p[a] = v;
            if (v > max_p[a]) max_p[a] = v;
        }
    }

    float scale[3];
    for (int a = 0; a < 3; a++) {
        double ext = max_p[a] - min_p[a];
        if (ext < 1e-6) ext = 1e-6;
        scale[a] = (float)(ext / 65535.0);
    }

    size_t xyz_bytes = n_pts * 3 * sizeof(uint16_t);
    size_t rgb_bytes = rgb ? (n_pts * sizeof(uint16_t)) : 0;
    size_t raw_bytes = xyz_bytes + rgb_bytes;

    uint8_t* raw_buf = (uint8_t*)malloc(raw_bytes);
    if (!raw_buf) return 0;

    uint16_t* q_xyz = (uint16_t*)raw_buf;
    for (size_t i = 0; i < n_pts; i++) {
        for (int a = 0; a < 3; a++) {
            double q = floor((xyz[i * 3 + a] - min_p[a]) / (double)scale[a] + 0.5);
            if (q < 0.0) q = 0.0;
            if (q > 65535.0) q = 65535.0;
            q_xyz[i * 3 + a] = (uint16_t)q;
        }
    }

    if (rgb) {
        uint16_t* rgb565 = (uint16_t*)(raw_buf + xyz_bytes);
        for (size_t i = 0; i < n_pts; i++) {
            uint16_t r = (uint16_t)(rgb[i * 3 + 0] >> 3) << 11;
            uint16_t g = (uint16_t)(rgb[i * 3 + 1] >> 2) << 5;
            uint16_t b = (uint16_t)(rgb[i * 3 + 2] >> 3);
            rgb565[i] = r | g | b;
        }
    }

    size_t payload_cap = out_cap - sizeof(GtileHeader);
    size_t comp_size = ZSTD_compress(
        out_buf + sizeof(GtileHeader),
        payload_cap,
        raw_buf,
        raw_bytes,
        zstd_level
    );

    uint16_t flags = rgb ? GTILE_FLAG_RGB : 0;
    if (!ZSTD_isError(comp_size) && comp_size < raw_bytes) {
        flags |= GTILE_FLAG_ZSTD;
    } else if (raw_bytes <= payload_cap) {
        memcpy(out_buf + sizeof(GtileHeader), raw_buf, raw_bytes);
        comp_size = raw_bytes;
    } else {
        free(raw_buf);
        return 0;
    }

    free(raw_buf);

    GtileHeader hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, "GTL1", 4);
    hdr.version = 1;
    hdr.flags = flags;
    hdr.morton_code = morton_code;
    hdr.lod_level = lod_level;
    hdr.child_mask = child_mask;
    hdr.geometric_error = geometric_error;
    hdr.origin[0] = min_p[0]; hdr.origin[1] = min_p[1]; hdr.origin[2] = min_p[2];
    hdr.scale[0] = scale[0];  hdr.scale[1] = scale[1];  hdr.scale[2] = scale[2];
    hdr.payload_size = (uint32_t)comp_size;
    memcpy(out_buf, &hdr, sizeof(GtileHeader));

    return sizeof(GtileHeader) + comp_size;
}

GEO_API size_t geo_decode_tile(
    const uint8_t* in_buf,
    size_t in_len,
    double* out_xyz,
    uint8_t* out_rgb,
    size_t max_pts
) {
    if (!in_buf || in_len < sizeof(GtileHeader) || !out_xyz || max_pts == 0) return 0;

    GtileHeader hdr;
    memcpy(&hdr, in_buf, sizeof(GtileHeader));
    if (memcmp(hdr.magic, "GTL1", 4) != 0) return 0;
    if ((size_t)sizeof(GtileHeader) + (size_t)hdr.payload_size > in_len) return 0;

    int has_rgb = (hdr.flags & GTILE_FLAG_RGB) != 0;
    int is_comp = (hdr.flags & GTILE_FLAG_ZSTD) != 0;

    size_t stride = has_rgb ? 8 : 6;
    size_t raw_cap = max_pts * stride;
    const uint8_t* payload = in_buf + sizeof(GtileHeader);

    uint8_t* raw = NULL;
    const uint8_t* src = NULL;
    size_t raw_len = 0;

    if (is_comp) {
        raw = (uint8_t*)malloc(raw_cap);
        if (!raw) return 0;
        raw_len = ZSTD_decompress(raw, raw_cap, payload, hdr.payload_size);
        if (ZSTD_isError(raw_len) || raw_len < 6) {
            free(raw);
            return 0;
        }
        src = raw;
    } else {
        raw_len = hdr.payload_size;
        if (raw_len < 6 || raw_len > raw_cap) return 0;
        src = payload;
    }

    size_t n_pts = raw_len / stride;
    if (n_pts == 0 || n_pts > max_pts || (raw_len % stride) != 0) {
        if (raw) free(raw);
        return 0;
    }

    const uint16_t* q_xyz = (const uint16_t*)src;
    for (size_t i = 0; i < n_pts; i++) {
        out_xyz[i * 3 + 0] = hdr.origin[0] + (double)q_xyz[i * 3 + 0] * (double)hdr.scale[0];
        out_xyz[i * 3 + 1] = hdr.origin[1] + (double)q_xyz[i * 3 + 1] * (double)hdr.scale[1];
        out_xyz[i * 3 + 2] = hdr.origin[2] + (double)q_xyz[i * 3 + 2] * (double)hdr.scale[2];
    }

    if (has_rgb && out_rgb) {
        size_t xyz_bytes = n_pts * 3 * sizeof(uint16_t);
        const uint16_t* rgb565 = (const uint16_t*)(src + xyz_bytes);
        for (size_t i = 0; i < n_pts; i++) {
            uint16_t c = rgb565[i];
            out_rgb[i * 3 + 0] = (uint8_t)(((c >> 11) & 0x1F) << 3);
            out_rgb[i * 3 + 1] = (uint8_t)(((c >> 5) & 0x3F) << 2);
            out_rgb[i * 3 + 2] = (uint8_t)((c & 0x1F) << 3);
        }
    }

    if (raw) free(raw);
    return n_pts;
}

GEO_API int geo_stream_append_tile(
    const char* stream_path,
    const uint8_t* tile_blob,
    size_t tile_len,
    uint64_t morton_code,
    float geometric_error
) {
    if (!stream_path || !tile_blob || tile_len == 0) return 0;

    FILE* f = fopen(stream_path, "ab");
    if (!f) return 0;

    if (fseek_64(f, 0, SEEK_END) != 0) {
        fclose(f);
        return 0;
    }
    long long pos = ftell_64(f);
    if (pos < 0) {
        fclose(f);
        return 0;
    }

    size_t wrote = fwrite(tile_blob, 1, tile_len, f);
    fclose(f);
    if (wrote != tile_len) return 0;

    char idx_path[1024];
    snprintf(idx_path, sizeof(idx_path), "%s.idx", stream_path);
    FILE* idx = fopen(idx_path, "ab");
    if (!idx) return 0;

    StreamIndexEntry entry;
    entry.morton_code = morton_code;
    entry.file_offset = (uint64_t)pos;
    entry.byte_len = (uint32_t)tile_len;
    entry.geometric_error = geometric_error;

    size_t idx_wrote = fwrite(&entry, sizeof(StreamIndexEntry), 1, idx);
    fclose(idx);
    return (idx_wrote == 1) ? 1 : 0;
}

GEO_API size_t geo_stream_read_tile(
    const char* stream_path,
    uint64_t file_offset,
    size_t byte_len,
    uint8_t* out_buf,
    size_t out_cap
) {
    if (!stream_path || !out_buf || byte_len == 0 || out_cap < byte_len) return 0;

    FILE* f = fopen(stream_path, "rb");
    if (!f) return 0;

    if (fseek_64(f, (long long)file_offset, SEEK_SET) != 0) {
        fclose(f);
        return 0;
    }

    size_t read_bytes = fread(out_buf, 1, byte_len, f);
    fclose(f);
    return read_bytes;
}