// prepare_fitq_inputs.cpp
// Fast multithreaded offline builder converting a DeepSeek-V4.1 FITQ v1.0
// container (model.fitq) into StrixFold per-rank cache files ("TFDSRK01")
// for EP=2 routed FITQ t3 experts + TP2 dense BF16 non-expert weights.
//
// Usage:
//   prepare_fitq_inputs --model /path/to/model.fitq --rank 0 --world 2 --out /path/to/rank0of2-fitq1214.bin
//   prepare_fitq_inputs --model /path/to/model.fitq --self-test

#include <fitq_common/format.hpp>
#include <fitq_common/reference_impl.hpp>

#include <algorithm>
#include <array>
#include <cassert>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace {

using namespace gufo::fitq;
using namespace gufo::fitq::detail;

static inline uint16_t FloatToBf16(float x) noexcept {
  uint32_t u = 0;
  std::memcpy(&u, &x, sizeof(u));
  if (std::isnan(x)) return 0x7FC0u;
  uint32_t round_bias = 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>((u + round_bias) >> 16);
}

static void PreadAll(int fd, void* dst, size_t nbytes, uint64_t offset) {
  auto* p = static_cast<uint8_t*>(dst);
  size_t done = 0;
  while (done < nbytes) {
    ssize_t r = ::pread(fd, p + done, nbytes - done, static_cast<off_t>(offset + done));
    if (r < 0) {
      if (errno == EINTR) continue;
      throw std::runtime_error("pread failed: " + std::string(std::strerror(errno)));
    }
    if (r == 0) throw std::runtime_error("unexpected EOF in pread");
    done += static_cast<size_t>(r);
  }
}

static void WriteAll(int fd, const void* src, size_t nbytes) {
  const auto* p = static_cast<const uint8_t*>(src);
  size_t done = 0;
  while (done < nbytes) {
    ssize_t w = ::write(fd, p + done, nbytes - done);
    if (w < 0) {
      if (errno == EINTR) continue;
      throw std::runtime_error("write failed: " + std::string(std::strerror(errno)));
    }
    done += static_cast<size_t>(w);
  }
}

// ---------------------------------------------------------------------------
// Minimal fast streaming JSON parser for FITQ header (tensors map only)
// ---------------------------------------------------------------------------
struct PartSpan {
  uint64_t offset = 0;  // absolute byte offset in model.fitq
  uint64_t nbytes = 0;
};

struct TensorRec {
  std::string kind;
  std::string dtype;
  std::string code;
  std::string sign_in;
  std::vector<uint64_t> shape;
  uint32_t rot_in = 1;
  uint32_t rot_out = 1;
  double unit = 0.0;
  double centre = 0.0;
  std::unordered_map<std::string, PartSpan> parts;
};

struct JsonCursor {
  const char* p;
  const char* end;

  void SkipWs() {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) ++p;
  }
  void Expect(char c) {
    SkipWs();
    if (p >= end || *p != c) {
      throw std::runtime_error(std::string("JSON parse error: expected '") + c + "'");
    }
    ++p;
  }
  std::string ReadStr() {
    SkipWs();
    if (p >= end || *p != '"') throw std::runtime_error("JSON: expected string");
    ++p;
    std::string out;
    const char* s = p;
    while (p < end) {
      char c = *p++;
      if (c == '"') {
        out.append(s, static_cast<size_t>((p - 1) - s));
        return out;
      }
      if (c == '\\') {
        out.append(s, static_cast<size_t>((p - 1) - s));
        if (p >= end) throw std::runtime_error("JSON: bad escape");
        char e = *p++;
        switch (e) {
          case '"': out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/': out.push_back('/'); break;
          case 'b': out.push_back('\b'); break;
          case 'f': out.push_back('\f'); break;
          case 'n': out.push_back('\n'); break;
          case 'r': out.push_back('\r'); break;
          case 't': out.push_back('\t'); break;
          case 'u': {
            if (end - p < 4) throw std::runtime_error("JSON: bad \\u");
            unsigned v = 0;
            for (int i = 0; i < 4; ++i) {
              char h = *p++;
              v <<= 4;
              if (h >= '0' && h <= '9') v |= static_cast<unsigned>(h - '0');
              else if (h >= 'a' && h <= 'f') v |= static_cast<unsigned>(h - 'a' + 10);
              else if (h >= 'A' && h <= 'F') v |= static_cast<unsigned>(h - 'A' + 10);
              else throw std::runtime_error("JSON: bad hex");
            }
            out.push_back(static_cast<char>(v & 0xFFu));
            break;
          }
          default: throw std::runtime_error("JSON: unknown escape");
        }
        s = p;
      }
    }
    throw std::runtime_error("JSON: unterminated string");
  }
  uint64_t ReadU64() {
    SkipWs();
    if (p >= end || *p < '0' || *p > '9') throw std::runtime_error("JSON: expected u64");
    uint64_t v = 0;
    while (p < end && *p >= '0' && *p <= '9') {
      v = v * 10ULL + static_cast<uint64_t>(*p - '0');
      ++p;
    }
    return v;
  }
  double ReadDouble() {
    SkipWs();
    const char* s = p;
    if (p < end && *p == '-') ++p;
    while (p < end && ((*p >= '0' && *p <= '9') || *p == '.' || *p == 'e' || *p == 'E' ||
                       ((*p == '+' || *p == '-') && p > s && (p[-1] == 'e' || p[-1] == 'E')))) {
      ++p;
    }
    std::string tmp(s, static_cast<size_t>(p - s));
    return std::strtod(tmp.c_str(), nullptr);
  }
  void SkipVal() {
    SkipWs();
    if (p >= end) throw std::runtime_error("JSON: EOF");
    char c = *p;
    if (c == '"') {
      (void)ReadStr();
    } else if (c == '{') {
      ++p;
      SkipWs();
      if (p < end && *p == '}') { ++p; return; }
      for (;;) {
        (void)ReadStr();
        Expect(':');
        SkipVal();
        SkipWs();
        if (p < end && *p == ',') { ++p; continue; }
        Expect('}');
        return;
      }
    } else if (c == '[') {
      ++p;
      SkipWs();
      if (p < end && *p == ']') { ++p; return; }
      for (;;) {
        SkipVal();
        SkipWs();
        if (p < end && *p == ',') { ++p; continue; }
        Expect(']');
        return;
      }
    } else if (c == 't') {
      p += 4;
    } else if (c == 'f') {
      p += 5;
    } else if (c == 'n') {
      p += 4;
    } else {
      (void)ReadDouble();
    }
  }
};

struct FitqIndex {
  int fd = -1;
  uint64_t data_base = 0;
  std::unordered_map<std::string, TensorRec> tensors;

  ~FitqIndex() {
    if (fd >= 0) ::close(fd);
  }

  void Open(const std::string& path) {
    fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("open failed: " + path);
    uint8_t magic[8];
    uint64_t hdr_len = 0;
    PreadAll(fd, magic, 8, 0);
    if (std::memcmp(magic, "FITQ\x01\x00\x00\x00", 8) != 0) {
      throw std::runtime_error("invalid FITQ magic");
    }
    PreadAll(fd, &hdr_len, 8, 8);
    data_base = 16ULL + hdr_len;
    std::string hdr(hdr_len, '\0');
    PreadAll(fd, hdr.data(), hdr_len, 16);

    JsonCursor cur{hdr.data(), hdr.data() + hdr.size()};
    cur.Expect('{');
    cur.SkipWs();
    if (cur.p < cur.end && *cur.p != '}') {
      for (;;) {
        std::string key = cur.ReadStr();
        cur.Expect(':');
        if (key == "tensors") {
          ParseTensors(cur);
        } else {
          cur.SkipVal();
        }
        cur.SkipWs();
        if (cur.p < cur.end && *cur.p == ',') { ++cur.p; continue; }
        cur.Expect('}');
        break;
      }
    }
  }

  void ParseTensors(JsonCursor& cur) {
    cur.Expect('{');
    cur.SkipWs();
    if (cur.p < cur.end && *cur.p == '}') { ++cur.p; return; }
    for (;;) {
      std::string name = cur.ReadStr();
      cur.Expect(':');
      TensorRec rec;
      cur.Expect('{');
      cur.SkipWs();
      if (cur.p < cur.end && *cur.p != '}') {
        for (;;) {
          std::string f = cur.ReadStr();
          cur.Expect(':');
          if (f == "kind") rec.kind = cur.ReadStr();
          else if (f == "dtype") rec.dtype = cur.ReadStr();
          else if (f == "code") rec.code = cur.ReadStr();
          else if (f == "sign_in") rec.sign_in = cur.ReadStr();
          else if (f == "rot_in") rec.rot_in = static_cast<uint32_t>(cur.ReadU64());
          else if (f == "rot_out") rec.rot_out = static_cast<uint32_t>(cur.ReadU64());
          else if (f == "unit") rec.unit = cur.ReadDouble();
          else if (f == "centre") rec.centre = cur.ReadDouble();
          else if (f == "shape") {
            cur.Expect('[');
            cur.SkipWs();
            if (cur.p < cur.end && *cur.p != ']') {
              for (;;) {
                rec.shape.push_back(cur.ReadU64());
                cur.SkipWs();
                if (cur.p < cur.end && *cur.p == ',') { ++cur.p; continue; }
                cur.Expect(']');
                break;
              }
            } else {
              cur.Expect(']');
            }
          } else if (f == "parts") {
            cur.Expect('{');
            cur.SkipWs();
            if (cur.p < cur.end && *cur.p != '}') {
              for (;;) {
                std::string pk = cur.ReadStr();
                cur.Expect(':');
                cur.Expect('[');
                uint64_t rel = cur.ReadU64();
                cur.Expect(',');
                uint64_t nb = cur.ReadU64();
                cur.Expect(']');
                rec.parts.emplace(std::move(pk), PartSpan{data_base + rel, nb});
                cur.SkipWs();
                if (cur.p < cur.end && *cur.p == ',') { ++cur.p; continue; }
                cur.Expect('}');
                break;
              }
            } else {
              cur.Expect('}');
            }
          } else {
            cur.SkipVal();
          }
          cur.SkipWs();
          if (cur.p < cur.end && *cur.p == ',') { ++cur.p; continue; }
          cur.Expect('}');
          break;
        }
      } else {
        cur.Expect('}');
      }
      tensors.emplace(std::move(name), std::move(rec));
      cur.SkipWs();
      if (cur.p < cur.end && *cur.p == ',') { ++cur.p; continue; }
      cur.Expect('}');
      break;
    }
  }

  const TensorRec& Get(const std::string& name) const {
    auto it = tensors.find(name);
    if (it == tensors.end()) throw std::runtime_error("missing tensor in model.fitq: " + name);
    return it->second;
  }

  const PartSpan& Part(const TensorRec& rec, const std::string& part_name) const {
    auto it = rec.parts.find(part_name);
    if (it == rec.parts.end()) {
      throw std::runtime_error("missing part '" + part_name + "' on tensor");
    }
    return it->second;
  }

  std::vector<uint8_t> ReadPart(const TensorRec& rec, const std::string& part_name) const {
    const auto& sp = Part(rec, part_name);
    std::vector<uint8_t> buf(sp.nbytes);
    PreadAll(fd, buf.data(), sp.nbytes, sp.offset);
    return buf;
  }

  std::vector<uint32_t> ReadSignWords(const std::string& name) const {
    const auto& rec = Get(name);
    const auto& sp = Part(rec, "bits");
    std::vector<uint32_t> words((sp.nbytes + 3) / 4, 0u);
    PreadAll(fd, words.data(), sp.nbytes, sp.offset);
    return words;
  }
};

// ---------------------------------------------------------------------------
// StrixFold RankCache ("TFDSRK01") Writer
// ---------------------------------------------------------------------------
struct RankCacheWriter {
  struct Row {
    std::string key;
    std::string dtype;
    std::vector<uint64_t> shape;
    uint64_t offset;
    uint64_t bytes;
  };

  int fd = -1;
  uint64_t pos = 0;
  std::vector<Row> rows;

  explicit RankCacheWriter(const std::string& path) {
    fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) throw std::runtime_error("cannot create rank cache: " + path);
  }
  ~RankCacheWriter() {
    if (fd >= 0) ::close(fd);
  }

  void WriteEntry(const std::string& key, const std::string& dtype,
                  const std::vector<uint64_t>& shape, const void* data, uint64_t nbytes) {
    WriteAll(fd, data, nbytes);
    rows.push_back(Row{key, dtype, shape, pos, nbytes});
    pos += nbytes;
  }

  void BeginStreamedEntry(const std::string& key, const std::string& dtype,
                          const std::vector<uint64_t>& shape, uint64_t expected_bytes) {
    rows.push_back(Row{key, dtype, shape, pos, expected_bytes});
  }

  void AppendStreamed(const void* data, size_t nbytes) {
    WriteAll(fd, data, nbytes);
    pos += nbytes;
  }

  void Finalize() {
    std::ostringstream oss;
    oss << '[';
    for (size_t i = 0; i < rows.size(); ++i) {
      if (i > 0) oss << ", ";
      const auto& r = rows[i];
      oss << "[\"" << r.key << "\", \"" << r.dtype << "\", [";
      for (size_t d = 0; d < r.shape.size(); ++d) {
        if (d > 0) oss << ", ";
        oss << r.shape[d];
      }
      oss << "], " << r.offset << ", " << r.bytes << "]";
    }
    oss << ']';
    std::string idx = oss.str();
    uint64_t index_at = pos;
    WriteAll(fd, idx.data(), idx.size());
    WriteAll(fd, &index_at, 8);
    WriteAll(fd, "TFDSRK01", 8);
    ::fsync(fd);
    ::close(fd);
    fd = -1;
  }
};

// ---------------------------------------------------------------------------
// Decoders -> BF16 [r1 - r0, c1 - c0]
// ---------------------------------------------------------------------------

// Decode a packed FITQ matrix (t3 or t4) slice [r0, r1) x [c0, c1) -> BF16
// Requires r0 % rot_out == 0 and (r1 - r0) % rot_out == 0 when rot_out > 1.
static std::vector<uint16_t> DecodePackedToBf16(
    const FitqIndex& fx, const TensorRec& rec,
    uint32_t r0, uint32_t r1, uint32_t c0, uint32_t c1, unsigned threads) {
  const uint32_t N = static_cast<uint32_t>(rec.shape.at(0));
  const uint32_t K = static_cast<uint32_t>(rec.shape.at(1));
  const uint32_t rn = r1 - r0;
  const uint32_t cn = c1 - c0;
  const FitqCode code = ParseCode(rec.code);
  const FitqCodeInfo* ci = CodeInfo(code);
  if (!ci) throw std::runtime_error("unsupported packed code: " + rec.code);
  const uint32_t chunk_rows = rec.rot_out > 1u ? rec.rot_out : 16u;
  if (r0 % chunk_rows != 0 || rn % chunk_rows != 0 || N % 16 != 0 || K % 16 != 0) {
    throw std::runtime_error("unaligned packed slice");
  }

  auto sign_in = fx.ReadSignWords(rec.sign_in);
  auto out_signs_bytes = fx.ReadPart(rec, "out_signs");
  std::vector<uint32_t> sign_out((out_signs_bytes.size() + 3) / 4, 0u);
  std::memcpy(sign_out.data(), out_signs_bytes.data(), out_signs_bytes.size());

  auto s_row_bytes = fx.ReadPart(rec, "s_row");
  std::vector<uint16_t> s_row(N);
  std::memcpy(s_row.data(), s_row_bytes.data(), N * sizeof(uint16_t));

  // Only read the tile rows [r0/16 .. r1/16) from streams!
  const uint32_t nt_k = K / 16u;
  const uint32_t ti0 = r0 / 16u;
  const uint32_t ti_cnt = rn / 16u;
  const uint64_t row_tile_bytes = static_cast<uint64_t>(nt_k) * ci->W * 4ULL;
  const auto& st_span = fx.Part(rec, "streams");
  std::vector<uint32_t> streams(static_cast<size_t>(ti_cnt) * nt_k * ci->W);
  PreadAll(fx.fd, streams.data(), streams.size() * 4ULL,
           st_span.offset + static_cast<uint64_t>(ti0) * row_tile_bytes);

  std::vector<uint16_t> out(static_cast<size_t>(rn) * cn);
  const uint32_t n_chunks = rn / chunk_rows;
  const unsigned workers = std::min<unsigned>(threads, std::max(1u, n_chunks));

  RunParallel(workers, [&](unsigned wid) {
    std::vector<float> blk(static_cast<size_t>(chunk_rows) * K);
    uint8_t q[256];
    for (uint32_t ch = wid; ch < n_chunks; ch += workers) {
      const uint32_t local_r0 = ch * chunk_rows;
      const uint32_t abs_r0 = r0 + local_r0;
      const uint32_t local_ti0 = local_r0 / 16u;
      const uint32_t chunk_ti = chunk_rows / 16u;

      for (uint32_t dt = 0; dt < chunk_ti; ++dt) {
        const uint32_t lti = local_ti0 + dt;
        for (uint32_t tj = 0; tj < nt_k; ++tj) {
          const size_t tile_idx = static_cast<size_t>(lti) * nt_k + tj;
          DecodeTile(*ci, streams.data() + tile_idx * ci->W, q);
          for (uint32_t rr = 0; rr < 16u; ++rr) {
            const uint32_t blk_r = dt * 16u + rr;
            const uint16_t sr = s_row[abs_r0 + blk_r];
            float* dst = blk.data() + static_cast<size_t>(blk_r) * K + tj * 16u;
            for (uint32_t cc = 0; cc < 16u; ++cc) {
              dst[cc] = PackedWeight(*ci, q[rr * 16u + cc], rec.unit, sr);
            }
          }
        }
      }

      UnrotateChunkRows(blk.data(), abs_r0, chunk_rows, K,
                        sign_in.data(), rec.rot_in, sign_out.data(), rec.rot_out);

      for (uint32_t rr = 0; rr < chunk_rows; ++rr) {
        const float* src = blk.data() + static_cast<size_t>(rr) * K + c0;
        uint16_t* dst = out.data() + static_cast<size_t>(local_r0 + rr) * cn;
        for (uint32_t cc = 0; cc < cn; ++cc) {
          dst[cc] = FloatToBf16(src[cc]);
        }
      }
    }
  });
  return out;
}

// Decode plain8 (head.weight: rot_in=1024, rot_out=1) rows [r0, r1) -> BF16
static std::vector<uint16_t> DecodePlain8ToBf16(
    const FitqIndex& fx, const TensorRec& rec,
    uint32_t r0, uint32_t r1, unsigned threads) {
  const uint32_t N = static_cast<uint32_t>(rec.shape.at(0));
  const uint32_t K = static_cast<uint32_t>(rec.shape.at(1));
  const uint32_t rn = r1 - r0;
  if (rec.rot_out != 1u) throw std::runtime_error("DecodePlain8ToBf16 requires rot_out == 1");

  auto sign_in = fx.ReadSignWords(rec.sign_in);
  const auto& sr_sp = fx.Part(rec, "s_row");
  std::vector<uint16_t> s_row(rn);
  PreadAll(fx.fd, s_row.data(), static_cast<size_t>(rn) * 2ULL,
           sr_sp.offset + static_cast<uint64_t>(r0) * 2ULL);

  const auto& u8_sp = fx.Part(rec, "u8");
  std::vector<uint8_t> u8(static_cast<size_t>(rn) * K);
  PreadAll(fx.fd, u8.data(), u8.size(),
           u8_sp.offset + static_cast<uint64_t>(r0) * K);

  std::vector<uint16_t> out(static_cast<size_t>(rn) * K);
  const unsigned workers = std::min<unsigned>(threads, std::max(1u, rn / 64u));
  RunParallel(workers, [&](unsigned wid) {
    const uint32_t per = (rn + workers - 1u) / workers;
    const uint32_t lo = wid * per;
    const uint32_t hi = std::min(rn, lo + per);
    std::vector<float> row(K);
    for (uint32_t r = lo; r < hi; ++r) {
      const float sr = HalfToFloat(s_row[r]);
      const uint8_t* src = u8.data() + static_cast<size_t>(r) * K;
      for (uint32_t c = 0; c < K; ++c) {
        row[c] = sr * static_cast<float>(static_cast<int>(src[c]) - 128);
      }
      if (rec.rot_in > 1u) {
        FwhtBlocks(row.data(), K, rec.rot_in);
        for (uint32_t c = 0; c < K; ++c) {
          if (SignBit(sign_in.data(), c)) row[c] = -row[c];
        }
      }
      uint16_t* dst = out.data() + static_cast<size_t>(r) * K;
      for (uint32_t c = 0; c < K; ++c) dst[c] = FloatToBf16(row[c]);
    }
  });
  return out;
}

// Decode int8row (embed.weight) -> BF16
static std::vector<uint16_t> DecodeInt8RowToBf16(
    const FitqIndex& fx, const TensorRec& rec, unsigned threads) {
  const uint32_t R = static_cast<uint32_t>(rec.shape.at(0));
  const uint32_t K = static_cast<uint32_t>(rec.shape.at(1));
  auto scale_bytes = fx.ReadPart(rec, "scale");
  std::vector<uint16_t> scale(R);
  std::memcpy(scale.data(), scale_bytes.data(), static_cast<size_t>(R) * 2ULL);
  auto u8 = fx.ReadPart(rec, "u8");

  std::vector<uint16_t> out(static_cast<size_t>(R) * K);
  const unsigned workers = std::min<unsigned>(threads, std::max(1u, R / 256u));
  RunParallel(workers, [&](unsigned wid) {
    const uint32_t per = (R + workers - 1u) / workers;
    const uint32_t lo = wid * per;
    const uint32_t hi = std::min(R, lo + per);
    for (uint32_t r = lo; r < hi; ++r) {
      const float sc = HalfToFloat(scale[r]);
      const uint8_t* src = u8.data() + static_cast<size_t>(r) * K;
      uint16_t* dst = out.data() + static_cast<size_t>(r) * K;
      for (uint32_t c = 0; c < K; ++c) {
        dst[c] = FloatToBf16(sc * static_cast<float>(static_cast<int>(src[c]) - 128));
      }
    }
  });
  return out;
}

// Convert exact F32/BF16 matrix slice [r0, r1) x [c0, c1) -> BF16
static std::vector<uint16_t> ReadExactToBf16(
    const FitqIndex& fx, const TensorRec& rec,
    uint32_t r0, uint32_t r1, uint32_t c0, uint32_t c1, unsigned threads) {
  const uint32_t K = static_cast<uint32_t>(rec.shape.at(1));
  const uint32_t rn = r1 - r0;
  const uint32_t cn = c1 - c0;
  std::vector<uint16_t> out(static_cast<size_t>(rn) * cn);
  const auto& sp = fx.Part(rec, "data");

  if (rec.dtype == "F32") {
    std::vector<float> raw(static_cast<size_t>(rn) * K);
    PreadAll(fx.fd, raw.data(), raw.size() * 4ULL,
             sp.offset + static_cast<uint64_t>(r0) * K * 4ULL);
    const unsigned workers = std::min<unsigned>(threads, std::max(1u, rn / 64u));
    RunParallel(workers, [&](unsigned wid) {
      const uint32_t per = (rn + workers - 1u) / workers;
      const uint32_t lo = wid * per;
      const uint32_t hi = std::min(rn, lo + per);
      for (uint32_t r = lo; r < hi; ++r) {
        const float* src = raw.data() + static_cast<size_t>(r) * K + c0;
        uint16_t* dst = out.data() + static_cast<size_t>(r) * cn;
        for (uint32_t c = 0; c < cn; ++c) dst[c] = FloatToBf16(src[c]);
      }
    });
  } else if (rec.dtype == "BF16") {
    std::vector<uint16_t> raw(static_cast<size_t>(rn) * K);
    PreadAll(fx.fd, raw.data(), raw.size() * 2ULL,
             sp.offset + static_cast<uint64_t>(r0) * K * 2ULL);
    for (uint32_t r = 0; r < rn; ++r) {
      std::memcpy(out.data() + static_cast<size_t>(r) * cn,
                  raw.data() + static_cast<size_t>(r) * K + c0,
                  static_cast<size_t>(cn) * 2ULL);
    }
  } else {
    throw std::runtime_error("ReadExactToBf16 unsupported dtype: " + rec.dtype);
  }
  return out;
}

static std::vector<float> ReadExactBf16ToF32(const FitqIndex& fx, const TensorRec& rec) {
  auto raw = fx.ReadPart(rec, "data");
  size_t n = raw.size() / 2;
  std::vector<float> out(n);
  const auto* src = reinterpret_cast<const uint16_t*>(raw.data());
  for (size_t i = 0; i < n; ++i) out[i] = Bf16ToFloat(src[i]);
  return out;
}

static std::vector<uint16_t> ReadExactBf16ToF16(const FitqIndex& fx, const TensorRec& rec) {
  auto raw = fx.ReadPart(rec, "data");
  size_t n = raw.size() / 2;
  std::vector<uint16_t> out(n);
  const auto* src = reinterpret_cast<const uint16_t*>(raw.data());
  for (size_t i = 0; i < n; ++i) out[i] = FloatToHalf(Bf16ToFloat(src[i]));
  return out;
}

static std::string TupleStr(uint32_t a, uint32_t b) {
  return "(" + std::to_string(a) + ", " + std::to_string(b) + ")";
}

static void SelfTest(const FitqIndex& fx, unsigned threads) {
  std::cout << "Running self-test against UnrotateMatrixF64Impl...\n";
  // Test packed t3: layers.2.attn.indexer.wk.weight [128, 512]
  {
    const auto& rec = fx.Get("layers.2.attn.indexer.wk.weight");
    auto bf = DecodePackedToBf16(fx, rec, 0, 128, 0, 512, threads);
    // Reference via DecodePackedRotatedImpl + UnrotateMatrixF64Impl
    const FitqCodeInfo* ci = CodeInfo(ParseCode(rec.code));
    auto sign_in = fx.ReadSignWords(rec.sign_in);
    auto out_signs_b = fx.ReadPart(rec, "out_signs");
    std::vector<uint32_t> sign_out((out_signs_b.size() + 3) / 4, 0u);
    std::memcpy(sign_out.data(), out_signs_b.data(), out_signs_b.size());
    auto sr_b = fx.ReadPart(rec, "s_row");
    std::vector<uint16_t> sr(128);
    std::memcpy(sr.data(), sr_b.data(), sr_b.size());
    auto st_b = fx.ReadPart(rec, "streams");
    std::vector<uint32_t> st(st_b.size() / 4);
    std::memcpy(st.data(), st_b.data(), st_b.size());
    std::vector<float> wt(128 * 512), ref(128 * 512);
    DecodePackedRotatedImpl(*ci, st.data(), rec.unit, sr.data(), 128, 512, wt.data());
    UnrotateMatrixF64Impl(wt.data(), 128, 512, sign_in.data(), rec.rot_in, sign_out.data(), rec.rot_out, ref.data());
    double sq_err = 0.0, sq_ref = 0.0, max_err = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
      double g = static_cast<double>(Bf16ToFloat(bf[i]));
      double r = static_cast<double>(Bf16ToFloat(FloatToBf16(ref[i])));
      double e = std::fabs(g - r);
      sq_err += e * e;
      sq_ref += r * r;
      if (e > max_err) max_err = e;
    }
    double nrmse = std::sqrt(sq_err / std::max(sq_ref, 1e-30));
    std::cout << "  layers.2.attn.indexer.wk.weight (t3 [128,512]): nrmse=" << nrmse << " max_diff=" << max_err << "\n";
    if (nrmse > 1e-4) throw std::runtime_error("self-test failed on indexer.wk");
  }
  // Test packed t4 slice: layers.0.attn.wo_b.weight [5120, 8192] first 128 rows, cols [4096..8192)
  {
    const auto& rec = fx.Get("layers.0.attn.wo_b.weight");
    auto bf_full = DecodePackedToBf16(fx, rec, 0, 128, 4096, 8192, threads);
    // Verify against chunk 0 via UnrotateMatrixF64Impl
    const FitqCodeInfo* ci = CodeInfo(ParseCode(rec.code));
    auto sign_in = fx.ReadSignWords(rec.sign_in);
    auto out_signs_b = fx.ReadPart(rec, "out_signs");
    std::vector<uint32_t> sign_out((out_signs_b.size() + 3) / 4, 0u);
    std::memcpy(sign_out.data(), out_signs_b.data(), out_signs_b.size());
    auto sr_b = fx.ReadPart(rec, "s_row");
    std::vector<uint16_t> sr(5120);
    std::memcpy(sr.data(), sr_b.data(), sr_b.size());
    const uint32_t nt_k = 8192 / 16;
    const auto& st_sp = fx.Part(rec, "streams");
    std::vector<uint32_t> st(8 * nt_k * ci->W);
    PreadAll(fx.fd, st.data(), st.size() * 4ULL, st_sp.offset);
    std::vector<float> wt(128 * 8192), ref(128 * 8192);
    DecodePackedRotatedImpl(*ci, st.data(), rec.unit, sr.data(), 128, 8192, wt.data());
    UnrotateMatrixF64Impl(wt.data(), 128, 8192, sign_in.data(), rec.rot_in, sign_out.data(), rec.rot_out, ref.data());
    double sq_err = 0.0, sq_ref = 0.0, max_err = 0.0;
    for (uint32_t r = 0; r < 128; ++r) {
      for (uint32_t c = 0; c < 4096; ++c) {
        double g = static_cast<double>(Bf16ToFloat(bf_full[r * 4096 + c]));
        double rv = static_cast<double>(Bf16ToFloat(FloatToBf16(ref[r * 8192 + 4096 + c])));
        double e = std::fabs(g - rv);
        sq_err += e * e;
        sq_ref += rv * rv;
        if (e > max_err) max_err = e;
      }
    }
    double nrmse = std::sqrt(sq_err / std::max(sq_ref, 1e-30));
    std::cout << "  layers.0.attn.wo_b.weight (t4 [0:128, 4096:8192]): nrmse=" << nrmse << " max_diff=" << max_err << "\n";
    if (nrmse > 1e-4) throw std::runtime_error("self-test failed on wo_b");
  }
  // Test plain8: head.weight rows [0..16)
  {
    const auto& rec = fx.Get("head.weight");
    auto bf = DecodePlain8ToBf16(fx, rec, 0, 16, threads);
    auto sign_in = fx.ReadSignWords(rec.sign_in);
    std::vector<uint16_t> sr(16);
    PreadAll(fx.fd, sr.data(), 32, fx.Part(rec, "s_row").offset);
    std::vector<uint8_t> u8(16 * 5120);
    PreadAll(fx.fd, u8.data(), u8.size(), fx.Part(rec, "u8").offset);
    std::vector<float> wt(16 * 5120), ref(16 * 5120);
    DecodePlain8RotatedImpl(u8.data(), sr.data(), 16, 5120, wt.data());
    UnrotateMatrixF64Impl(wt.data(), 16, 5120, sign_in.data(), rec.rot_in, nullptr, 1, ref.data());
    double sq_err = 0.0, sq_ref = 0.0, max_err = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
      double g = static_cast<double>(Bf16ToFloat(bf[i]));
      double rv = static_cast<double>(Bf16ToFloat(FloatToBf16(ref[i])));
      double e = std::fabs(g - rv);
      sq_err += e * e;
      sq_ref += rv * rv;
      if (e > max_err) max_err = e;
    }
    double nrmse = std::sqrt(sq_err / std::max(sq_ref, 1e-30));
    std::cout << "  head.weight (plain8 [0:16, 5120]): nrmse=" << nrmse << " max_diff=" << max_err << "\n";
    if (nrmse > 1e-4) throw std::runtime_error("self-test failed on head.weight");
  }
  std::cout << "SELF-TEST PASSED!\n";
}

static bool InList(int v, std::initializer_list<int> xs) {
  for (int x : xs) if (x == v) return true;
  return false;
}

static void BuildRankCache(const FitqIndex& fx, uint32_t rank, uint32_t world,
                           const std::string& out_path, unsigned threads) {
  if (world != 2 || rank >= 2) throw std::runtime_error("only world=2 supported");
  auto t0 = std::chrono::steady_clock::now();
  RankCacheWriter w(out_path);

  // Constants for DeepSeek-V4.1-Flash
  constexpr uint32_t kVocab = 129280;
  constexpr uint32_t kHidden = 5120;
  constexpr uint32_t kLayers = 40;
  constexpr uint32_t kExperts = 384;
  constexpr uint32_t kInter = 2304;
  constexpr uint32_t kHeads = 64;
  constexpr uint32_t kHeadDim = 512;
  constexpr uint32_t kQLora = 1280;
  constexpr uint32_t kOGroups = 8;
  constexpr uint32_t kOLora = 1024;

  const uint32_t vr0 = rank * (kVocab / world);
  const uint32_t vr1 = (rank + 1) * (kVocab / world);
  const uint32_t qb0 = rank * ((kHeads / world) * kHeadDim);
  const uint32_t qb1 = (rank + 1) * ((kHeads / world) * kHeadDim);
  const uint32_t g0 = rank * (kOGroups / world);
  const uint32_t g_cnt = kOGroups / world;
  const uint32_t wob_k0 = rank * (g_cnt * kOLora);
  const uint32_t wob_k1 = (rank + 1) * (g_cnt * kOLora);
  const uint32_t sh0 = rank * (kInter / world);
  const uint32_t sh1 = (rank + 1) * (kInter / world);
  const uint32_t eng_k0 = rank * 3072;
  const uint32_t eng_k1 = (rank + 1) * 3072;
  const uint32_t exp_lo = rank * (kExperts / world);
  const uint32_t exp_local = kExperts / world;

  std::cout << "Building rank " << rank << " of " << world << " -> " << out_path
            << " (" << threads << " threads)\n" << std::flush;

  // 1. embed.weight|None (int8row -> BF16)
  {
    const auto& rec = fx.Get("embed.weight");
    auto bf = DecodeInt8RowToBf16(fx, rec, threads);
    w.WriteEntry("embed.weight|None", "bfloat16", {kVocab, kHidden}, bf.data(), bf.size() * 2ULL);
    std::cout << "  [embed.weight] done\n" << std::flush;
  }

  // 2. norm.weight|None (exact BF16)
  {
    const auto& rec = fx.Get("norm.weight");
    auto raw = fx.ReadPart(rec, "data");
    w.WriteEntry("norm.weight|None", "bfloat16", {kHidden}, raw.data(), raw.size());
  }

  // 3. head|(vr0, vr1)|None|dense (plain8 -> BF16)
  {
    const auto& rec = fx.Get("head.weight");
    auto bf = DecodePlain8ToBf16(fx, rec, vr0, vr1, threads);
    std::string key = "head|" + TupleStr(vr0, vr1) + "|None|dense";
    w.WriteEntry(key, "bfloat16", {vr1 - vr0, kHidden}, bf.data(), bf.size() * 2ULL);
    std::cout << "  [head.weight] done\n" << std::flush;
  }

  // Reusable streaming buffer for raw FITQ expert copy (64 MiB)
  std::vector<uint8_t> copy_buf(64ULL << 20);
  auto stream_copy = [&](uint64_t src_off, uint64_t nbytes) {
    uint64_t done = 0;
    while (done < nbytes) {
      size_t chunk = static_cast<size_t>(std::min<uint64_t>(copy_buf.size(), nbytes - done));
      PreadAll(fx.fd, copy_buf.data(), chunk, src_off + done);
      w.AppendStreamed(copy_buf.data(), chunk);
      done += chunk;
    }
  };

  // 4. Layers 0..39
  for (uint32_t i = 0; i < kLayers; ++i) {
    auto lt0 = std::chrono::steady_clock::now();
    const std::string p = "layers." + std::to_string(i);

    // hc_attn / hc_ffn (exact F32)
    for (const char* part : {"fn", "scale", "base"}) {
      for (const char* hc : {"hc_attn", "hc_ffn"}) {
        std::string nm = p + "." + hc + "_" + part;
        const auto& rec = fx.Get(nm);
        auto raw = fx.ReadPart(rec, "data");
        w.WriteEntry(nm + "|torch.float32", "float32", rec.shape, raw.data(), raw.size());
      }
    }

    // attn_norm, ffn_norm (exact BF16)
    for (const char* nm : {"attn_norm.weight", "ffn_norm.weight"}) {
      std::string full = p + "." + nm;
      const auto& rec = fx.Get(full);
      auto raw = fx.ReadPart(rec, "data");
      w.WriteEntry(full + "|None", "bfloat16", rec.shape, raw.data(), raw.size());
    }

    // attn.wq_a (exact F32 -> dense BF16)
    {
      const auto& rec = fx.Get(p + ".attn.wq_a.weight");
      auto bf = ReadExactToBf16(fx, rec, 0, kQLora, 0, kHidden, threads);
      w.WriteEntry(p + ".attn.wq_a|None|None|dense", "bfloat16", {kQLora, kHidden}, bf.data(), bf.size() * 2ULL);
    }

    // attn.q_norm.weight (exact BF16)
    {
      const auto& rec = fx.Get(p + ".attn.q_norm.weight");
      auto raw = fx.ReadPart(rec, "data");
      w.WriteEntry(p + ".attn.q_norm.weight|None", "bfloat16", rec.shape, raw.data(), raw.size());
    }

    // attn.wq_b (packed t4 -> dense BF16 slice rows [qb0, qb1))
    {
      const auto& rec = fx.Get(p + ".attn.wq_b.weight");
      auto bf = DecodePackedToBf16(fx, rec, qb0, qb1, 0, kQLora, threads);
      w.WriteEntry(p + ".attn.wq_b|" + TupleStr(qb0, qb1) + "|None|dense",
                   "bfloat16", {qb1 - qb0, kQLora}, bf.data(), bf.size() * 2ULL);
    }

    // attn.wkv (exact F32 -> dense BF16)
    {
      const auto& rec = fx.Get(p + ".attn.wkv.weight");
      auto bf = ReadExactToBf16(fx, rec, 0, kHeadDim, 0, kHidden, threads);
      w.WriteEntry(p + ".attn.wkv|None|None|dense", "bfloat16", {kHeadDim, kHidden}, bf.data(), bf.size() * 2ULL);
    }

    // attn.kv_norm.weight (exact BF16)
    {
      const auto& rec = fx.Get(p + ".attn.kv_norm.weight");
      auto raw = fx.ReadPart(rec, "data");
      w.WriteEntry(p + ".attn.kv_norm.weight|None", "bfloat16", rec.shape, raw.data(), raw.size());
    }

    // attn.attn_sink (exact F32 [64])
    {
      const auto& rec = fx.Get(p + ".attn.attn_sink");
      auto raw = fx.ReadPart(rec, "data");
      w.WriteEntry(p + ".attn.attn_sink|torch.float32", "float32", rec.shape, raw.data(), raw.size());
    }

    // attn.wo_a.slice.{g} (packed t4 [8192, 4096] -> 4 slices of [1024, 4096] BF16)
    {
      const auto& rec = fx.Get(p + ".attn.wo_a.weight");
      const uint32_t r0 = g0 * kOLora;
      const uint32_t r1 = (g0 + g_cnt) * kOLora;
      auto bf = DecodePackedToBf16(fx, rec, r0, r1, 0, 4096, threads);
      const size_t slice_elems = static_cast<size_t>(kOLora) * 4096;
      for (uint32_t g = 0; g < g_cnt; ++g) {
        std::string key = p + ".attn.wo_a.slice." + std::to_string(g0 + g) + "|None|None|dense";
        w.WriteEntry(key, "bfloat16", {kOLora, 4096},
                     bf.data() + static_cast<size_t>(g) * slice_elems, slice_elems * 2ULL);
      }
    }

    // attn.wo_b (packed t4 [5120, 8192] -> dense BF16 cols [wob_k0, wob_k1))
    {
      const auto& rec = fx.Get(p + ".attn.wo_b.weight");
      auto bf = DecodePackedToBf16(fx, rec, 0, kHidden, wob_k0, wob_k1, threads);
      w.WriteEntry(p + ".attn.wo_b|None|" + TupleStr(wob_k0, wob_k1) + "|dense",
                   "bfloat16", {kHidden, wob_k1 - wob_k0}, bf.data(), bf.size() * 2ULL);
    }

    // kv_sources: layers 2, 8, 14, 20
    if (InList(static_cast<int>(i), {2, 8, 14, 20})) {
      {
        const auto& rec = fx.Get(p + ".attn.compressor.wkv.weight");
        auto raw = fx.ReadPart(rec, "data");
        w.WriteEntry(p + ".attn.compressor.wkv|None|None|dense", "bfloat16", rec.shape, raw.data(), raw.size());
      }
      {
        const auto& rec = fx.Get(p + ".attn.compressor.norm.weight");
        auto raw = fx.ReadPart(rec, "data");
        w.WriteEntry(p + ".attn.compressor.norm.weight|None", "bfloat16", rec.shape, raw.data(), raw.size());
      }
      if (i != 20) {  // ratio > 1 on layers 2, 8, 14
        const auto& rec = fx.Get(p + ".attn.compressor.wgate.weight");
        auto raw = fx.ReadPart(rec, "data");
        w.WriteEntry(p + ".attn.compressor.wgate|None|None|dense", "bfloat16", rec.shape, raw.data(), raw.size());
      }
    }

    // index_sources: layers 2, 8, 14, 20, 24, 28, 32, 36
    if (InList(static_cast<int>(i), {2, 8, 14, 20, 24, 28, 32, 36})) {
      {
        const auto& rec = fx.Get(p + ".attn.indexer.wq_b.weight");
        auto bf = ReadExactToBf16(fx, rec, 0, 4096, 0, kQLora, threads);
        w.WriteEntry(p + ".attn.indexer.wq_b|None|None|dense", "bfloat16", {4096, kQLora}, bf.data(), bf.size() * 2ULL);
      }
      {
        const auto& rec = fx.Get(p + ".attn.indexer.weights_proj.weight");
        auto f32 = ReadExactBf16ToF32(fx, rec);
        w.WriteEntry(p + ".attn.indexer.weights_proj.weight|torch.float32", "float32", rec.shape, f32.data(), f32.size() * 4ULL);
      }
      if (InList(static_cast<int>(i), {2, 8, 14, 20})) {
        const auto& rec = fx.Get(p + ".attn.indexer.wk.weight");
        if (rec.kind == "packed") {
          auto bf = DecodePackedToBf16(fx, rec, 0, 128, 0, 512, threads);
          w.WriteEntry(p + ".attn.indexer.wk|None|None|dense", "bfloat16", {128, 512}, bf.data(), bf.size() * 2ULL);
        } else {
          auto raw = fx.ReadPart(rec, "data");
          w.WriteEntry(p + ".attn.indexer.wk|None|None|dense", "bfloat16", rec.shape, raw.data(), raw.size());
        }
        const auto& kn = fx.Get(p + ".attn.indexer.k_norm.weight");
        auto raw = fx.ReadPart(kn, "data");
        w.WriteEntry(p + ".attn.indexer.k_norm.weight|None", "bfloat16", kn.shape, raw.data(), raw.size());
      }
    }

    // ffn.gate.weight (BF16 -> F16) & bias (F32)
    {
      const auto& gw = fx.Get(p + ".ffn.gate.weight");
      auto f16 = ReadExactBf16ToF16(fx, gw);
      w.WriteEntry(p + ".ffn.gate.weight|torch.float16", "float16", gw.shape, f16.data(), f16.size() * 2ULL);
      const auto& gb = fx.Get(p + ".ffn.gate.bias");
      auto raw = fx.ReadPart(gb, "data");
      w.WriteEntry(p + ".ffn.gate.bias|torch.float32", "float32", gb.shape, raw.data(), raw.size());
    }

    // FITQ EP=2 local routed experts [exp_lo .. exp_lo + exp_local)
    {
      const auto& gu0 = fx.Get(p + ".ffn.experts." + std::to_string(exp_lo) + ".gate_up");
      const auto& dn0 = fx.Get(p + ".ffn.experts." + std::to_string(exp_lo) + ".down");
      if (gu0.code != "t3" || dn0.code != "t3") {
        throw std::runtime_error("unexpected non-t3 expert in layer " + std::to_string(i));
      }
      const FitqCodeInfo* ci = CodeInfo(FitqCode::kT3);
      int32_t meta_i32[4] = {
          static_cast<int32_t>(exp_lo),
          static_cast<int32_t>(exp_local),
          static_cast<int32_t>(kHidden),
          static_cast<int32_t>(kInter),
      };
      float meta_f32[3] = {
          static_cast<float>(gu0.unit),
          static_cast<float>(dn0.unit),
          ci->CentreS8(),  // -421.0f / 256.0f
      };
      w.WriteEntry(p + ".ffn.fitq.meta_i32|None", "int32", {4}, meta_i32, sizeof(meta_i32));
      w.WriteEntry(p + ".ffn.fitq.meta_f32|None", "float32", {3}, meta_f32, sizeof(meta_f32));

      // Shared gate_up sign_in
      const auto& gsi_rec = fx.Get("L" + std::to_string(i) + ".in.ffn.experts.gate_up");
      auto gsi = fx.ReadPart(gsi_rec, "bits");
      if (gsi.size() != 640) throw std::runtime_error("bad gu_sign_in size");
      w.WriteEntry(p + ".ffn.fitq.gu_sign_in|None", "uint8", {640}, gsi.data(), gsi.size());

      // Stacked gu_s_row [192, 4608] f16, gu_out_signs [192, 576] u8
      std::vector<uint8_t> gu_s_row(static_cast<size_t>(exp_local) * 4608 * 2);
      std::vector<uint8_t> gu_out_signs(static_cast<size_t>(exp_local) * 576);
      std::vector<uint8_t> dn_sign_in(static_cast<size_t>(exp_local) * 288);
      std::vector<uint8_t> dn_s_row(static_cast<size_t>(exp_local) * 5120 * 2);
      std::vector<uint8_t> dn_out_signs(static_cast<size_t>(exp_local) * 640);
      std::vector<PartSpan> gu_st_spans(exp_local);
      std::vector<PartSpan> dn_st_spans(exp_local);

      constexpr uint64_t kGuStreamBytes = 8847360ULL;
      constexpr uint64_t kDnStreamBytes = 4423680ULL;

      for (uint32_t le = 0; le < exp_local; ++le) {
        const uint32_t e = exp_lo + le;
        const auto& gu = fx.Get(p + ".ffn.experts." + std::to_string(e) + ".gate_up");
        const auto& dn = fx.Get(p + ".ffn.experts." + std::to_string(e) + ".down");
        if (gu.unit != gu0.unit || dn.unit != dn0.unit) {
          throw std::runtime_error("unit mismatch across experts in layer " + std::to_string(i));
        }
        const auto& gsr = fx.Part(gu, "s_row");
        const auto& gos = fx.Part(gu, "out_signs");
        const auto& gst = fx.Part(gu, "streams");
        if (gsr.nbytes != 4608 * 2 || gos.nbytes != 576 || gst.nbytes != kGuStreamBytes) {
          throw std::runtime_error("unexpected gu part size");
        }
        PreadAll(fx.fd, gu_s_row.data() + static_cast<size_t>(le) * 4608 * 2, gsr.nbytes, gsr.offset);
        PreadAll(fx.fd, gu_out_signs.data() + static_cast<size_t>(le) * 576, gos.nbytes, gos.offset);
        gu_st_spans[le] = gst;

        const auto& dsi = fx.Part(fx.Get("L" + std::to_string(i) + ".in.ffn.experts." + std::to_string(e) + ".down"), "bits");
        const auto& dsr = fx.Part(dn, "s_row");
        const auto& dos = fx.Part(dn, "out_signs");
        const auto& dst = fx.Part(dn, "streams");
        if (dsi.nbytes != 288 || dsr.nbytes != 5120 * 2 || dos.nbytes != 640 || dst.nbytes != kDnStreamBytes) {
          throw std::runtime_error("unexpected down part size");
        }
        PreadAll(fx.fd, dn_sign_in.data() + static_cast<size_t>(le) * 288, dsi.nbytes, dsi.offset);
        PreadAll(fx.fd, dn_s_row.data() + static_cast<size_t>(le) * 5120 * 2, dsr.nbytes, dsr.offset);
        PreadAll(fx.fd, dn_out_signs.data() + static_cast<size_t>(le) * 640, dos.nbytes, dos.offset);
        dn_st_spans[le] = dst;
      }

      w.WriteEntry(p + ".ffn.fitq.gu_s_row|None", "float16", {exp_local, 4608}, gu_s_row.data(), gu_s_row.size());
      w.WriteEntry(p + ".ffn.fitq.gu_out_signs|None", "uint8", {exp_local, 576}, gu_out_signs.data(), gu_out_signs.size());
      w.BeginStreamedEntry(p + ".ffn.fitq.gu_streams|None", "uint8", {exp_local, kGuStreamBytes},
                           static_cast<uint64_t>(exp_local) * kGuStreamBytes);
      for (uint32_t le = 0; le < exp_local; ++le) stream_copy(gu_st_spans[le].offset, gu_st_spans[le].nbytes);

      w.WriteEntry(p + ".ffn.fitq.down_sign_in|None", "uint8", {exp_local, 288}, dn_sign_in.data(), dn_sign_in.size());
      w.WriteEntry(p + ".ffn.fitq.down_s_row|None", "float16", {exp_local, 5120}, dn_s_row.data(), dn_s_row.size());
      w.WriteEntry(p + ".ffn.fitq.down_out_signs|None", "uint8", {exp_local, 640}, dn_out_signs.data(), dn_out_signs.size());
      w.BeginStreamedEntry(p + ".ffn.fitq.down_streams|None", "uint8", {exp_local, kDnStreamBytes},
                           static_cast<uint64_t>(exp_local) * kDnStreamBytes);
      for (uint32_t le = 0; le < exp_local; ++le) stream_copy(dn_st_spans[le].offset, dn_st_spans[le].nbytes);
    }

    // Shared expert (exact F32 -> dense BF16 TP2 split)
    {
      const auto& w1 = fx.Get(p + ".ffn.shared_experts.w1.weight");
      auto b1 = ReadExactToBf16(fx, w1, sh0, sh1, 0, kHidden, threads);
      w.WriteEntry(p + ".ffn.shared_experts.w1|" + TupleStr(sh0, sh1) + "|None|dense",
                   "bfloat16", {sh1 - sh0, kHidden}, b1.data(), b1.size() * 2ULL);

      const auto& w3 = fx.Get(p + ".ffn.shared_experts.w3.weight");
      auto b3 = ReadExactToBf16(fx, w3, sh0, sh1, 0, kHidden, threads);
      w.WriteEntry(p + ".ffn.shared_experts.w3|" + TupleStr(sh0, sh1) + "|None|dense",
                   "bfloat16", {sh1 - sh0, kHidden}, b3.data(), b3.size() * 2ULL);

      const auto& w2 = fx.Get(p + ".ffn.shared_experts.w2.weight");
      auto b2 = ReadExactToBf16(fx, w2, 0, kHidden, sh0, sh1, threads);
      w.WriteEntry(p + ".ffn.shared_experts.w2|None|" + TupleStr(sh0, sh1) + "|dense",
                   "bfloat16", {kHidden, sh1 - sh0}, b2.data(), b2.size() * 2ULL);
    }

    // Engram layers 1, 14
    if (InList(static_cast<int>(i), {1, 14})) {
      const auto& ew = fx.Get(p + ".engram.wkv.weight");
      auto bf = ReadExactToBf16(fx, ew, 0, 25600, eng_k0, eng_k1, threads);
      w.WriteEntry(p + ".engram.wkv|None|" + TupleStr(eng_k0, eng_k1) + "|dense",
                   "bfloat16", {25600, eng_k1 - eng_k0}, bf.data(), bf.size() * 2ULL);

      const auto& eq = fx.Get(p + ".engram.q_weight");
      auto fq = ReadExactBf16ToF32(fx, eq);
      w.WriteEntry(p + ".engram.q_weight|torch.float32", "float32", eq.shape, fq.data(), fq.size() * 4ULL);

      const auto& ek = fx.Get(p + ".engram.k_weight");
      auto fk = ReadExactBf16ToF32(fx, ek);
      w.WriteEntry(p + ".engram.k_weight|torch.float32", "float32", ek.shape, fk.data(), fk.size() * 4ULL);
    }

    auto lt1 = std::chrono::steady_clock::now();
    double lsec = std::chrono::duration<double>(lt1 - lt0).count();
    if (i == 0 || (i + 1) % 5 == 0 || i == kLayers - 1) {
      std::cout << "  layer " << i << "/" << (kLayers - 1)
                << " (" << lsec << " s, total written "
                << (static_cast<double>(w.pos) / (1024.0 * 1024.0 * 1024.0)) << " GiB)\n"
                << std::flush;
    }
  }

  w.Finalize();
  auto t1 = std::chrono::steady_clock::now();
  double sec = std::chrono::duration<double>(t1 - t0).count();
  std::cout << "DONE rank " << rank << ": " << w.rows.size() << " entries, "
            << (static_cast<double>(w.pos) / (1024.0 * 1024.0 * 1024.0))
            << " GiB payload in " << sec << " s.\n";
}

}  // namespace

int main(int argc, char** argv) {
  try {
    std::string model_path;
    std::string out_path;
    uint32_t rank = 0;
    uint32_t world = 2;
    unsigned threads = std::max(1u, std::thread::hardware_concurrency());
    bool self_test = false;

    for (int i = 1; i < argc; ++i) {
      std::string arg = argv[i];
      if (arg == "--model" && i + 1 < argc) model_path = argv[++i];
      else if (arg == "--out" && i + 1 < argc) out_path = argv[++i];
      else if (arg == "--rank" && i + 1 < argc) rank = static_cast<uint32_t>(std::stoul(argv[++i]));
      else if (arg == "--world" && i + 1 < argc) world = static_cast<uint32_t>(std::stoul(argv[++i]));
      else if (arg == "--threads" && i + 1 < argc) threads = static_cast<unsigned>(std::stoul(argv[++i]));
      else if (arg == "--self-test") self_test = true;
      else {
        std::cerr << "Unknown arg: " << arg << "\n";
        return 2;
      }
    }
    if (model_path.empty()) {
      std::cerr << "Usage: prepare_fitq_inputs --model <model.fitq> [--self-test | --rank R --world 2 --out <out.bin>]\n";
      return 2;
    }

    FitqIndex fx;
    std::cout << "Opening " << model_path << "...\n" << std::flush;
    fx.Open(model_path);
    std::cout << "Parsed " << fx.tensors.size() << " tensor records.\n" << std::flush;

    if (self_test) {
      SelfTest(fx, threads);
      return 0;
    }
    if (out_path.empty()) {
      std::cerr << "--out is required\n";
      return 2;
    }
    BuildRankCache(fx, rank, world, out_path, threads);
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "FATAL: " << e.what() << "\n";
    return 1;
  }
}
