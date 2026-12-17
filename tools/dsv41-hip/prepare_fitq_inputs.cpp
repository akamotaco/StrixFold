// prepare_fitq_inputs.cpp
// Fast multithreaded offline builder converting a DeepSeek-V4.1 FITQ v1.0
// container (model.fitq) into StrixFold per-rank cache files ("TFDSRK01")
// for Pure TP=2 routed FITQ t3 experts + native FITQ t4 attention (wq_b, wo_a, wo_b)
// + native plain8 head.weight + 0-bit lossless native FP8 E4M3fn+UE8M0 protected linears
// (wq_a, wkv, shared_experts.{w1,w3,w2}, engram.wkv, indexer.wq_b) + dense BF16 compressor/wk.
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

struct Fp8Ue8m0Matrix {
  std::vector<uint8_t> data;    // [rn, cn] float8_e4m3fn
  std::vector<uint8_t> scales;  // [rn, cn / 32] uint8 UE8M0
};

// Bit-exact pack of 32 FP32 values (originating from FP8 E4M3fn + UE8M0 block-32) back into
// E4M3fn bytes + 1 UE8M0 exponent scale. Returns number of non-bit-exact elements (must be 0).
static inline uint64_t PackFp8Ue8m0Block32Exact(const uint32_t* blk, uint8_t* out_fp8, uint8_t* out_scale) noexcept {
  int emax = -1000;
  bool max_has_m7 = false;
  for (int i = 0; i < 32; ++i) {
    const uint32_t u = blk[i];
    if ((u & 0x7FFFFFFFu) == 0u) continue;
    const int e = static_cast<int>((u >> 23) & 0xFFu);
    const uint32_t m3 = (u >> 20) & 7u;
    if (e > emax) {
      emax = e;
      max_has_m7 = (m3 == 7u);
    } else if (e == emax && m3 == 7u) {
      max_has_m7 = true;
    }
  }
  if (emax == -1000) {
    *out_scale = 127u;
    std::memset(out_fp8, 0, 32);
    return 0;
  }
  int sc = emax - (max_has_m7 ? 7 : 8);
  if (sc < 1) sc = 1;
  if (sc > 254) sc = 254;
  *out_scale = static_cast<uint8_t>(sc);
  const uint32_t bs_u = static_cast<uint32_t>(sc) << 23;
  float bs = 0.0f;
  std::memcpy(&bs, &bs_u, 4);

  uint64_t mismatches = 0;
  for (int i = 0; i < 32; ++i) {
    const uint32_t u = blk[i];
    const uint8_t sign = static_cast<uint8_t>((u >> 24) & 0x80u);
    if ((u & 0x7FFFFFFFu) == 0u) {
      out_fp8[i] = sign;
      continue;
    }
    const int e_f32 = static_cast<int>((u >> 23) & 0xFFu);
    const int e_fp8 = (e_f32 - sc) + 7;
    uint32_t m3 = (u >> 20) & 7u;
    uint8_t b = 0;
    if (e_fp8 >= 1 && e_fp8 <= 15) {
      if (e_fp8 == 15 && m3 == 7u) m3 = 6u;
      b = static_cast<uint8_t>(sign | (static_cast<uint32_t>(e_fp8) << 3) | m3);
    } else if (e_fp8 <= 0) {
      const int shift = 1 - e_fp8;
      const uint32_t sub_m = (shift < 4) ? ((8u + m3) >> shift) : 0u;
      b = static_cast<uint8_t>(sign | (sub_m & 7u));
    } else {
      b = static_cast<uint8_t>(sign | 0x7Eu);
    }
    out_fp8[i] = b;

    // Exact roundtrip verification (matches fp8.hip GPU decode bit-for-bit)
    const uint32_t mag = b & 0x7Fu;
    float unscaled = 0.0f;
    if (mag >= 8u) {
      const uint32_t uu = (static_cast<uint32_t>(b & 0x80u) << 24) | ((mag << 20) + 0x3C000000u);
      std::memcpy(&unscaled, &uu, 4);
    } else {
      const uint32_t su = 0x3C800000u | (mag << 20);
      float sf = 0.0f;
      std::memcpy(&sf, &su, 4);
      const float sub_abs = sf - 0.015625f;
      uint32_t sub_u = 0;
      std::memcpy(&sub_u, &sub_abs, 4);
      sub_u |= static_cast<uint32_t>(b & 0x80u) << 24;
      std::memcpy(&unscaled, &sub_u, 4);
    }
    const float recon = unscaled * bs;
    uint32_t ru = 0;
    std::memcpy(&ru, &recon, 4);
    if (ru != u && !((ru & 0x7FFFFFFFu) == 0u && (u & 0x7FFFFFFFu) == 0u)) {
      ++mismatches;
    }
  }
  return mismatches;
}

// Convert exact F32 matrix slice [r0, r1) x [c0, c1) -> 0-bit lossless FP8 E4M3fn + UE8M0 (block 32).
static Fp8Ue8m0Matrix ReadExactToFp8Ue8m0(
    const FitqIndex& fx, const TensorRec& rec, const std::string& label,
    uint32_t r0, uint32_t r1, uint32_t c0, uint32_t c1, unsigned threads) {
  if (rec.dtype != "F32") {
    throw std::runtime_error("ReadExactToFp8Ue8m0 requires F32 on " + label + " (got " + rec.dtype + ")");
  }
  const uint32_t K = static_cast<uint32_t>(rec.shape.at(1));
  const uint32_t rn = r1 - r0;
  const uint32_t cn = c1 - c0;
  if (cn % 32u != 0u || c0 % 32u != 0u) {
    throw std::runtime_error("ReadExactToFp8Ue8m0 requires 32-aligned K slice on " + label);
  }
  const uint32_t nb = cn / 32u;
  const auto& sp = fx.Part(rec, "data");
  std::vector<uint32_t> raw(static_cast<size_t>(rn) * K);
  PreadAll(fx.fd, raw.data(), raw.size() * 4ULL,
           sp.offset + static_cast<uint64_t>(r0) * K * 4ULL);

  Fp8Ue8m0Matrix out;
  out.data.resize(static_cast<size_t>(rn) * cn);
  out.scales.resize(static_cast<size_t>(rn) * nb);

  const unsigned workers = std::min<unsigned>(threads, std::max(1u, rn / 64u));
  std::vector<uint64_t> errs(workers, 0);
  RunParallel(workers, [&](unsigned wid) {
    const uint32_t per = (rn + workers - 1u) / workers;
    const uint32_t lo = wid * per;
    const uint32_t hi = std::min(rn, lo + per);
    uint64_t local_err = 0;
    for (uint32_t r = lo; r < hi; ++r) {
      const uint32_t* src = raw.data() + static_cast<size_t>(r) * K + c0;
      uint8_t* dst_d = out.data.data() + static_cast<size_t>(r) * cn;
      uint8_t* dst_s = out.scales.data() + static_cast<size_t>(r) * nb;
      for (uint32_t b = 0; b < nb; ++b) {
        local_err += PackFp8Ue8m0Block32Exact(src + b * 32u, dst_d + b * 32u, dst_s + b);
      }
    }
    errs[wid] = local_err;
  });
  uint64_t total_err = 0;
  for (uint64_t e : errs) total_err += e;
  if (total_err != 0) {
    throw std::runtime_error("ReadExactToFp8Ue8m0 bit-exact roundtrip failed on " + label +
                             " (" + std::to_string(total_err) + " mismatches)");
  }
  return out;
}

static inline float HalfToFloat(uint16_t h) noexcept {
  uint32_t s = static_cast<uint32_t>(h & 0x8000u) << 16;
  uint32_t e = (h >> 10) & 0x1Fu;
  uint32_t m = h & 0x3FFu;
  uint32_t u = 0;
  if (e == 0) {
    if (m == 0) {
      u = s;
    } else {
      float v = std::ldexp(static_cast<float>(m), -24);
      return (s != 0) ? -v : v;
    }
  } else if (e == 31) {
    u = s | 0x7F800000u | (m << 13);
  } else {
    u = s | ((e + 112u) << 23) | (m << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

struct Q4Block32Matrix {
  std::vector<uint8_t> data;     // [rn, cn / 2] packed unsigned nibbles (q + 8), 2 elems/byte
  std::vector<uint16_t> scales;  // [rn, cn / 32] IEEE-754 fp16 scales
};

static Q4Block32Matrix ReadExactToQ4Block32(const FitqIndex& fx, const TensorRec& rec,
                                            const std::string& label, uint32_t r0, uint32_t r1,
                                            uint32_t c0, uint32_t c1, unsigned threads) {
  if (rec.kind != "exact" || rec.dtype != "F32") {
    throw std::runtime_error("ReadExactToQ4Block32 expects exact F32 on " + label);
  }
  const uint32_t K = static_cast<uint32_t>(rec.shape[1]);
  const uint32_t rn = r1 - r0;
  const uint32_t cn = c1 - c0;
  if ((c0 % 32u) != 0 || (cn % 32u) != 0) {
    throw std::runtime_error("ReadExactToQ4Block32 requires 32-aligned K slice on " + label);
  }
  const uint32_t nb = cn / 32u;
  const uint32_t kh = cn / 2u;
  const auto& sp = fx.Part(rec, "data");
  std::vector<float> raw(static_cast<size_t>(rn) * K);
  PreadAll(fx.fd, raw.data(), raw.size() * 4ULL,
           sp.offset + static_cast<uint64_t>(r0) * K * 4ULL);

  Q4Block32Matrix out;
  out.data.resize(static_cast<size_t>(rn) * kh);
  out.scales.resize(static_cast<size_t>(rn) * nb);

  const unsigned workers = std::min<unsigned>(threads, std::max(1u, rn / 64u));
  RunParallel(workers, [&](unsigned wid) {
    const uint32_t per = (rn + workers - 1u) / workers;
    const uint32_t lo = wid * per;
    const uint32_t hi = std::min(rn, lo + per);
    for (uint32_t r = lo; r < hi; ++r) {
      const float* src = raw.data() + static_cast<size_t>(r) * K + c0;
      uint8_t* dst_d = out.data.data() + static_cast<size_t>(r) * kh;
      uint16_t* dst_s = out.scales.data() + static_cast<size_t>(r) * nb;
      for (uint32_t b = 0; b < nb; ++b) {
        const float* blk = src + b * 32u;
        float amax = 0.0f;
        for (uint32_t i = 0; i < 32u; ++i) {
          float av = std::fabs(blk[i]);
          if (av > amax) amax = av;
        }
        uint16_t sc_h = FloatToHalf(amax / 7.0f);
        float sc = HalfToFloat(sc_h);
        dst_s[b] = sc_h;
        uint8_t* pd = dst_d + b * 16u;
        if (sc == 0.0f) {
          std::memset(pd, 0x88, 16);
        } else {
          const float inv = 1.0f / sc;
          for (uint32_t j = 0; j < 16u; ++j) {
            int q0 = static_cast<int>(std::lrintf(blk[2u * j] * inv));
            int q1 = static_cast<int>(std::lrintf(blk[2u * j + 1u] * inv));
            if (q0 < -8) q0 = -8; else if (q0 > 7) q0 = 7;
            if (q1 < -8) q1 = -8; else if (q1 > 7) q1 = 7;
            pd[j] = static_cast<uint8_t>((q0 + 8) | ((q1 + 8) << 4));
          }
        }
      }
    }
  });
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
  // Test 0-bit exact FP8 E4M3fn + UE8M0 roundtrip on protected F32 linears
  {
    const auto& wq = fx.Get("layers.0.attn.wq_a.weight");
    auto fp8_wq = ReadExactToFp8Ue8m0(fx, wq, "layers.0.attn.wq_a.weight", 0, 1280, 0, 5120, threads);
    std::cout << "  layers.0.attn.wq_a.weight (fp8_e4m3+ue8m0 [1280,5120]): 0 bit mismatches ("
              << fp8_wq.data.size() << " B + " << fp8_wq.scales.size() << " B)\n";
    const auto& ew = fx.Get("layers.1.engram.wkv.weight");
    auto fp8_ew = ReadExactToFp8Ue8m0(fx, ew, "layers.1.engram.wkv.weight", 0, 1024, 0, 3072, threads);
    std::cout << "  layers.1.engram.wkv.weight (fp8_e4m3+ue8m0 [0:1024,0:3072]): 0 bit mismatches ("
              << fp8_ew.data.size() << " B + " << fp8_ew.scales.size() << " B)\n";
  }
  std::cout << "SELF-TEST PASSED!\n";
}

static void WriteNativeFitqT4Slice(
    const FitqIndex& fx, RankCacheWriter& w, const TensorRec& rec,
    const std::string& key_prefix,
    uint32_t r0, uint32_t r1, uint32_t c0, uint32_t c1) {
  if (rec.kind != "packed" || rec.code != "t4") {
    throw std::runtime_error("WriteNativeFitqT4Slice: expected packed t4 for " + key_prefix);
  }
  const uint32_t N = static_cast<uint32_t>(rec.shape.at(0));
  const uint32_t K = static_cast<uint32_t>(rec.shape.at(1));
  const uint32_t rn = r1 - r0;
  const uint32_t cn = c1 - c0;
  if (r0 % 128u != 0 || rn % 128u != 0 || c0 % 128u != 0 || cn % 128u != 0 ||
      r1 > N || c1 > K || rec.rot_out != 128u) {
    throw std::runtime_error("WriteNativeFitqT4Slice: unaligned slice for " + key_prefix);
  }
  const FitqCodeInfo* ci = CodeInfo(FitqCode::kT4);
  const uint32_t nt_k_full = K / 16u;
  const uint32_t nt_k_sub = cn / 16u;
  const uint32_t ti0 = r0 / 16u;
  const uint32_t ti_cnt = rn / 16u;
  const uint32_t tj0 = c0 / 16u;
  const uint64_t tile_bytes = static_cast<uint64_t>(ci->W) * 4ULL;  // 128 B
  const uint64_t full_row_bytes = static_cast<uint64_t>(nt_k_full) * tile_bytes;
  const uint64_t sub_row_bytes = static_cast<uint64_t>(nt_k_sub) * tile_bytes;

  int32_t meta_i32[5] = {
      0,  // kind = t4
      static_cast<int32_t>(rn),
      static_cast<int32_t>(cn),
      static_cast<int32_t>(rec.rot_in),
      static_cast<int32_t>(rec.rot_out),
  };
  float meta_f32[2] = {
      static_cast<float>(rec.unit),
      ci->CentreS8(),  // 28.5f
  };
  w.WriteEntry(key_prefix + "fitq_meta_i32", "int32", {5}, meta_i32, sizeof(meta_i32));
  w.WriteEntry(key_prefix + "fitq_meta_f32", "float32", {2}, meta_f32, sizeof(meta_f32));

  // Streams slice [ti0..ti0+ti_cnt) x [tj0..tj0+nt_k_sub)
  const auto& st_sp = fx.Part(rec, "streams");
  std::vector<uint8_t> streams(static_cast<size_t>(ti_cnt) * sub_row_bytes);
  if (c0 == 0 && cn == K) {
    PreadAll(fx.fd, streams.data(), streams.size(), st_sp.offset + static_cast<uint64_t>(ti0) * full_row_bytes);
  } else {
    std::vector<uint8_t> full_rows(static_cast<size_t>(ti_cnt) * full_row_bytes);
    PreadAll(fx.fd, full_rows.data(), full_rows.size(), st_sp.offset + static_cast<uint64_t>(ti0) * full_row_bytes);
    for (uint32_t lti = 0; lti < ti_cnt; ++lti) {
      std::memcpy(streams.data() + static_cast<size_t>(lti) * sub_row_bytes,
                  full_rows.data() + static_cast<size_t>(lti) * full_row_bytes + static_cast<size_t>(tj0) * tile_bytes,
                  sub_row_bytes);
    }
  }
  w.WriteEntry(key_prefix + "fitq_streams", "uint8", {streams.size()}, streams.data(), streams.size());

  // s_row [r0..r1) fp16
  const auto& sr_sp = fx.Part(rec, "s_row");
  std::vector<uint8_t> s_row(static_cast<size_t>(rn) * 2ULL);
  PreadAll(fx.fd, s_row.data(), s_row.size(), sr_sp.offset + static_cast<uint64_t>(r0) * 2ULL);
  w.WriteEntry(key_prefix + "fitq_s_row", "float16", {rn}, s_row.data(), s_row.size());

  // out_signs bits [r0/8 .. r1/8)
  const auto& os_sp = fx.Part(rec, "out_signs");
  std::vector<uint8_t> out_signs(rn / 8u);
  PreadAll(fx.fd, out_signs.data(), out_signs.size(), os_sp.offset + static_cast<uint64_t>(r0 / 8u));
  w.WriteEntry(key_prefix + "fitq_out_signs", "uint8", {out_signs.size()}, out_signs.data(), out_signs.size());

  // sign_in bits [c0/8 .. c1/8)
  const auto& si_sp = fx.Part(fx.Get(rec.sign_in), "bits");
  std::vector<uint8_t> sign_in(cn / 8u);
  PreadAll(fx.fd, sign_in.data(), sign_in.size(), si_sp.offset + static_cast<uint64_t>(c0 / 8u));
  w.WriteEntry(key_prefix + "fitq_sign_in", "uint8", {sign_in.size()}, sign_in.data(), sign_in.size());
}

static bool InList(int v, std::initializer_list<int> xs) {
  for (int x : xs) if (x == v) return true;
  return false;
}

static void BuildRankCache(const FitqIndex& fx, uint32_t rank, uint32_t world,
                           const std::string& out_path, unsigned threads, bool include_dspark) {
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
  // Pure TP=2 MoE: every rank holds all 384 experts with half intermediate width (1152 = 9 x 128)
  const uint32_t exp_lo = 0;
  const uint32_t exp_local = kExperts;
  const uint32_t inter_local = kInter / world;

  std::cout << "Building rank " << rank << " of " << world
            << " (TP=2 MoE + native t4/plain8 + FP8" << (include_dspark ? " + DSpark FP8" : "")
            << ") -> " << out_path << " (" << threads << " threads)\n" << std::flush;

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

  // 3. head|(vr0, vr1)|None|fitq_* (native plain8, pre-XORed signed int8, zero A8 error!)
  {
    const auto& rec = fx.Get("head.weight");
    if (rec.kind != "plain8" || rec.rot_in != 1024u || rec.rot_out != 1u) {
      throw std::runtime_error("unexpected head.weight format (expected plain8 rot_in=1024 rot_out=1)");
    }
    const uint32_t rn = vr1 - vr0;
    const std::string kp = "head|" + TupleStr(vr0, vr1) + "|None|";
    int32_t meta_i32[5] = {1 /* plain8 */, static_cast<int32_t>(rn), static_cast<int32_t>(kHidden), 1024, 1};
    float meta_f32[2] = {1.0f, 0.0f};
    w.WriteEntry(kp + "fitq_meta_i32", "int32", {5}, meta_i32, sizeof(meta_i32));
    w.WriteEntry(kp + "fitq_meta_f32", "float32", {2}, meta_f32, sizeof(meta_f32));

    const auto& sr_sp = fx.Part(rec, "s_row");
    std::vector<uint8_t> sr(static_cast<size_t>(rn) * 2ULL);
    PreadAll(fx.fd, sr.data(), sr.size(), sr_sp.offset + static_cast<uint64_t>(vr0) * 2ULL);
    w.WriteEntry(kp + "fitq_s_row", "float16", {rn}, sr.data(), sr.size());

    const auto& si_sp = fx.Part(fx.Get(rec.sign_in), "bits");
    std::vector<uint8_t> si(kHidden / 8u);
    PreadAll(fx.fd, si.data(), si.size(), si_sp.offset);
    w.WriteEntry(kp + "fitq_sign_in", "uint8", {si.size()}, si.data(), si.size());

    const auto& u8_sp = fx.Part(rec, "u8");
    const uint64_t total_bytes = static_cast<uint64_t>(rn) * kHidden;
    w.BeginStreamedEntry(kp + "fitq_streams", "int8", {rn, kHidden}, total_bytes);
    std::vector<uint8_t> buf(64ULL << 20);
    uint64_t done = 0;
    while (done < total_bytes) {
      const size_t chunk = static_cast<size_t>(std::min<uint64_t>(buf.size(), total_bytes - done));
      PreadAll(fx.fd, buf.data(), chunk, u8_sp.offset + static_cast<uint64_t>(vr0) * kHidden + done);
      // Pre-XOR 0x80 so u8 [0..255] - 128 becomes signed int8 [-128..127] directly
      uint64_t* p64 = reinterpret_cast<uint64_t*>(buf.data());
      const size_t n64 = chunk / 8;
      for (size_t k = 0; k < n64; ++k) p64[k] ^= 0x8080808080808080ULL;
      for (size_t k = n64 * 8; k < chunk; ++k) buf[k] ^= 0x80u;
      w.AppendStreamed(buf.data(), chunk);
      done += chunk;
    }
    std::cout << "  [head.weight] native plain8 done (" << (total_bytes / (1024.0 * 1024.0)) << " MiB)\n" << std::flush;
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

    // attn.wq_a (exact F32 -> 0-bit lossless FP8 E4M3fn + UE8M0)
    {
      const auto& rec = fx.Get(p + ".attn.wq_a.weight");
      auto fp8 = ReadExactToFp8Ue8m0(fx, rec, p + ".attn.wq_a.weight", 0, kQLora, 0, kHidden, threads);
      w.WriteEntry(p + ".attn.wq_a|None|None|fp8_data", "float8_e4m3fn", {kQLora, kHidden}, fp8.data.data(), fp8.data.size());
      w.WriteEntry(p + ".attn.wq_a|None|None|fp8_scales", "uint8", {kQLora, kHidden / 32u}, fp8.scales.data(), fp8.scales.size());
    }

    // attn.q_norm.weight (exact BF16)
    {
      const auto& rec = fx.Get(p + ".attn.q_norm.weight");
      auto raw = fx.ReadPart(rec, "data");
      w.WriteEntry(p + ".attn.q_norm.weight|None", "bfloat16", rec.shape, raw.data(), raw.size());
    }

    // attn.wq_b (native FITQ t4 slice rows [qb0, qb1))
    {
      const auto& rec = fx.Get(p + ".attn.wq_b.weight");
      WriteNativeFitqT4Slice(fx, w, rec, p + ".attn.wq_b|" + TupleStr(qb0, qb1) + "|None|", qb0, qb1, 0, kQLora);
    }

    // attn.wkv (exact F32 -> 0-bit lossless FP8 E4M3fn + UE8M0)
    {
      const auto& rec = fx.Get(p + ".attn.wkv.weight");
      auto fp8 = ReadExactToFp8Ue8m0(fx, rec, p + ".attn.wkv.weight", 0, kHeadDim, 0, kHidden, threads);
      w.WriteEntry(p + ".attn.wkv|None|None|fp8_data", "float8_e4m3fn", {kHeadDim, kHidden}, fp8.data.data(), fp8.data.size());
      w.WriteEntry(p + ".attn.wkv|None|None|fp8_scales", "uint8", {kHeadDim, kHidden / 32u}, fp8.scales.data(), fp8.scales.size());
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

    // attn.wo_a.slice.{g} (native FITQ t4 [8192, 4096] -> 4 slices of [1024, 4096])
    {
      const auto& rec = fx.Get(p + ".attn.wo_a.weight");
      for (uint32_t g = 0; g < g_cnt; ++g) {
        const uint32_t sr0 = (g0 + g) * kOLora;
        const uint32_t sr1 = sr0 + kOLora;
        const std::string kp = p + ".attn.wo_a.slice." + std::to_string(g0 + g) + "|None|None|";
        WriteNativeFitqT4Slice(fx, w, rec, kp, sr0, sr1, 0, 4096);
      }
    }

    // attn.wo_b (native FITQ t4 [5120, 8192] -> cols [wob_k0, wob_k1))
    {
      const auto& rec = fx.Get(p + ".attn.wo_b.weight");
      WriteNativeFitqT4Slice(fx, w, rec, p + ".attn.wo_b|None|" + TupleStr(wob_k0, wob_k1) + "|",
                             0, kHidden, wob_k0, wob_k1);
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
        auto fp8 = ReadExactToFp8Ue8m0(fx, rec, p + ".attn.indexer.wq_b.weight", 0, 4096, 0, kQLora, threads);
        w.WriteEntry(p + ".attn.indexer.wq_b|None|None|fp8_data", "float8_e4m3fn", {4096, kQLora}, fp8.data.data(), fp8.data.size());
        w.WriteEntry(p + ".attn.indexer.wq_b|None|None|fp8_scales", "uint8", {4096, kQLora / 32u}, fp8.scales.data(), fp8.scales.size());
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

    // FITQ Pure TP=2 routed experts: all 384 experts, inter_local = 1152 (rank slice [rank*1152..(rank+1)*1152))
    {
      const auto& gu0 = fx.Get(p + ".ffn.experts.0.gate_up");
      const auto& dn0 = fx.Get(p + ".ffn.experts.0.down");
      if (gu0.code != "t3" || dn0.code != "t3") {
        throw std::runtime_error("unexpected non-t3 expert in layer " + std::to_string(i));
      }
      const FitqCodeInfo* ci = CodeInfo(FitqCode::kT3);
      int32_t meta_i32[4] = {
          static_cast<int32_t>(exp_lo),       // 0
          static_cast<int32_t>(exp_local),    // 384
          static_cast<int32_t>(kHidden),      // 5120
          static_cast<int32_t>(inter_local),  // 1152
      };
      float meta_f32[3] = {
          static_cast<float>(gu0.unit),
          static_cast<float>(dn0.unit),
          ci->CentreS8(),  // -421.0f / 256.0f
      };
      w.WriteEntry(p + ".ffn.fitq.meta_i32|None", "int32", {4}, meta_i32, sizeof(meta_i32));
      w.WriteEntry(p + ".ffn.fitq.meta_f32|None", "float32", {3}, meta_f32, sizeof(meta_f32));

      // Shared gate_up sign_in (replicated: K = 5120 -> 640 B)
      const auto& gsi_rec = fx.Get("L" + std::to_string(i) + ".in.ffn.experts.gate_up");
      auto gsi = fx.ReadPart(gsi_rec, "bits");
      if (gsi.size() != 640) throw std::runtime_error("bad gu_sign_in size");
      w.WriteEntry(p + ".ffn.fitq.gu_sign_in|None", "uint8", {640}, gsi.data(), gsi.size());

      // Stacked TP=2 metadata across all 384 experts
      const uint32_t gu_half_rows = inter_local;           // 1152
      const uint32_t gu_half_sign_b = inter_local / 8u;    // 144
      std::vector<uint8_t> gu_s_row(static_cast<size_t>(exp_local) * (2u * gu_half_rows) * 2u);
      std::vector<uint8_t> gu_out_signs(static_cast<size_t>(exp_local) * (2u * gu_half_sign_b));
      std::vector<uint8_t> dn_sign_in(static_cast<size_t>(exp_local) * gu_half_sign_b);
      std::vector<uint8_t> dn_s_row(static_cast<size_t>(exp_local) * 5120u * 2u);
      std::vector<uint8_t> dn_out_signs(static_cast<size_t>(exp_local) * 640u);
      std::vector<PartSpan> gu_st_spans(exp_local);
      std::vector<PartSpan> dn_st_spans(exp_local);

      constexpr uint64_t kGuFullBytes = 8847360ULL;    // 288 tile-rows * 320 * 96
      constexpr uint64_t kGuHalfPartBytes = 2211840ULL;  // 72 tile-rows * 320 * 96 (either gate half or up half)
      constexpr uint64_t kGuLocalBytes = 4423680ULL;   // gate half + up half = 144 tile-rows * 320 * 96
      constexpr uint64_t kDnFullBytes = 4423680ULL;    // 320 tile-rows * 144 * 96
      constexpr uint64_t kDnLocalBytes = 2211840ULL;   // 320 tile-rows * 72 * 96

      const uint64_t gu_gate_off = static_cast<uint64_t>(rank) * kGuHalfPartBytes;
      const uint64_t gu_up_off = 2ULL * kGuHalfPartBytes + static_cast<uint64_t>(rank) * kGuHalfPartBytes;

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
        if (gsr.nbytes != 4608 * 2 || gos.nbytes != 576 || gst.nbytes != kGuFullBytes) {
          throw std::runtime_error("unexpected gu part size");
        }
        // gate_up s_row: [rank*1152..(rank+1)*1152) then [2304+rank*1152..2304+(rank+1)*1152)
        uint8_t* gsr_dst = gu_s_row.data() + static_cast<size_t>(le) * (2u * gu_half_rows) * 2u;
        PreadAll(fx.fd, gsr_dst, gu_half_rows * 2u, gsr.offset + static_cast<uint64_t>(rank) * gu_half_rows * 2u);
        PreadAll(fx.fd, gsr_dst + gu_half_rows * 2u, gu_half_rows * 2u,
                 gsr.offset + (2304ULL + static_cast<uint64_t>(rank) * gu_half_rows) * 2u);

        // gate_up out_signs: [rank*144..(rank+1)*144) then [288+rank*144..288+(rank+1)*144)
        uint8_t* gos_dst = gu_out_signs.data() + static_cast<size_t>(le) * (2u * gu_half_sign_b);
        PreadAll(fx.fd, gos_dst, gu_half_sign_b, gos.offset + static_cast<uint64_t>(rank) * gu_half_sign_b);
        PreadAll(fx.fd, gos_dst + gu_half_sign_b, gu_half_sign_b,
                 gos.offset + 288ULL + static_cast<uint64_t>(rank) * gu_half_sign_b);
        gu_st_spans[le] = gst;

        const auto& dsi = fx.Part(fx.Get("L" + std::to_string(i) + ".in.ffn.experts." + std::to_string(e) + ".down"), "bits");
        const auto& dsr = fx.Part(dn, "s_row");
        const auto& dos = fx.Part(dn, "out_signs");
        const auto& dst = fx.Part(dn, "streams");
        if (dsi.nbytes != 288 || dsr.nbytes != 5120 * 2 || dos.nbytes != 640 || dst.nbytes != kDnFullBytes) {
          throw std::runtime_error("unexpected down part size");
        }
        // down sign_in: [rank*144..(rank+1)*144)
        PreadAll(fx.fd, dn_sign_in.data() + static_cast<size_t>(le) * gu_half_sign_b,
                 gu_half_sign_b, dsi.offset + static_cast<uint64_t>(rank) * gu_half_sign_b);
        // down s_row & out_signs: replicated (output dim 5120)
        PreadAll(fx.fd, dn_s_row.data() + static_cast<size_t>(le) * 5120u * 2u, dsr.nbytes, dsr.offset);
        PreadAll(fx.fd, dn_out_signs.data() + static_cast<size_t>(le) * 640u, dos.nbytes, dos.offset);
        dn_st_spans[le] = dst;
      }

      w.WriteEntry(p + ".ffn.fitq.gu_s_row|None", "float16", {exp_local, 2u * gu_half_rows}, gu_s_row.data(), gu_s_row.size());
      w.WriteEntry(p + ".ffn.fitq.gu_out_signs|None", "uint8", {exp_local, 2u * gu_half_sign_b}, gu_out_signs.data(), gu_out_signs.size());
      w.BeginStreamedEntry(p + ".ffn.fitq.gu_streams|None", "uint8", {exp_local, kGuLocalBytes},
                           static_cast<uint64_t>(exp_local) * kGuLocalBytes);
      for (uint32_t le = 0; le < exp_local; ++le) {
        stream_copy(gu_st_spans[le].offset + gu_gate_off, kGuHalfPartBytes);
        stream_copy(gu_st_spans[le].offset + gu_up_off, kGuHalfPartBytes);
      }

      w.WriteEntry(p + ".ffn.fitq.down_sign_in|None", "uint8", {exp_local, gu_half_sign_b}, dn_sign_in.data(), dn_sign_in.size());
      w.WriteEntry(p + ".ffn.fitq.down_s_row|None", "float16", {exp_local, 5120}, dn_s_row.data(), dn_s_row.size());
      w.WriteEntry(p + ".ffn.fitq.down_out_signs|None", "uint8", {exp_local, 640}, dn_out_signs.data(), dn_out_signs.size());
      w.BeginStreamedEntry(p + ".ffn.fitq.down_streams|None", "uint8", {exp_local, kDnLocalBytes},
                           static_cast<uint64_t>(exp_local) * kDnLocalBytes);
      // Extract down K-slice [rank*72..(rank+1)*72) for each tile-row ti=0..319
      std::vector<uint8_t> dn_full(kDnFullBytes);
      std::vector<uint8_t> dn_slice(kDnLocalBytes);
      constexpr uint64_t kDnRowFull = 144ULL * 96ULL;  // 13824 B
      constexpr uint64_t kDnRowHalf = 72ULL * 96ULL;   // 6912 B
      const uint64_t dn_col_off = static_cast<uint64_t>(rank) * kDnRowHalf;
      for (uint32_t le = 0; le < exp_local; ++le) {
        PreadAll(fx.fd, dn_full.data(), kDnFullBytes, dn_st_spans[le].offset);
        for (uint32_t ti = 0; ti < 320u; ++ti) {
          std::memcpy(dn_slice.data() + static_cast<size_t>(ti) * kDnRowHalf,
                      dn_full.data() + static_cast<size_t>(ti) * kDnRowFull + dn_col_off,
                      kDnRowHalf);
        }
        w.AppendStreamed(dn_slice.data(), kDnLocalBytes);
      }
    }

    // Shared expert (exact F32 -> 0-bit lossless FP8 E4M3fn + UE8M0 TP2 split)
    {
      const auto& w1 = fx.Get(p + ".ffn.shared_experts.w1.weight");
      auto f1 = ReadExactToFp8Ue8m0(fx, w1, p + ".ffn.shared_experts.w1.weight", sh0, sh1, 0, kHidden, threads);
      w.WriteEntry(p + ".ffn.shared_experts.w1|" + TupleStr(sh0, sh1) + "|None|fp8_data",
                   "float8_e4m3fn", {sh1 - sh0, kHidden}, f1.data.data(), f1.data.size());
      w.WriteEntry(p + ".ffn.shared_experts.w1|" + TupleStr(sh0, sh1) + "|None|fp8_scales",
                   "uint8", {sh1 - sh0, kHidden / 32u}, f1.scales.data(), f1.scales.size());

      const auto& w3 = fx.Get(p + ".ffn.shared_experts.w3.weight");
      auto f3 = ReadExactToFp8Ue8m0(fx, w3, p + ".ffn.shared_experts.w3.weight", sh0, sh1, 0, kHidden, threads);
      w.WriteEntry(p + ".ffn.shared_experts.w3|" + TupleStr(sh0, sh1) + "|None|fp8_data",
                   "float8_e4m3fn", {sh1 - sh0, kHidden}, f3.data.data(), f3.data.size());
      w.WriteEntry(p + ".ffn.shared_experts.w3|" + TupleStr(sh0, sh1) + "|None|fp8_scales",
                   "uint8", {sh1 - sh0, kHidden / 32u}, f3.scales.data(), f3.scales.size());

      const auto& w2 = fx.Get(p + ".ffn.shared_experts.w2.weight");
      auto f2 = ReadExactToFp8Ue8m0(fx, w2, p + ".ffn.shared_experts.w2.weight", 0, kHidden, sh0, sh1, threads);
      w.WriteEntry(p + ".ffn.shared_experts.w2|None|" + TupleStr(sh0, sh1) + "|fp8_data",
                   "float8_e4m3fn", {kHidden, sh1 - sh0}, f2.data.data(), f2.data.size());
      w.WriteEntry(p + ".ffn.shared_experts.w2|None|" + TupleStr(sh0, sh1) + "|fp8_scales",
                   "uint8", {kHidden, (sh1 - sh0) / 32u}, f2.scales.data(), f2.scales.size());
    }

    // Engram layers 1, 14
    if (InList(static_cast<int>(i), {1, 14})) {
      const auto& ew = fx.Get(p + ".engram.wkv.weight");
      auto few = ReadExactToFp8Ue8m0(fx, ew, p + ".engram.wkv.weight", 0, 25600, eng_k0, eng_k1, threads);
      w.WriteEntry(p + ".engram.wkv|None|" + TupleStr(eng_k0, eng_k1) + "|fp8_data",
                   "float8_e4m3fn", {25600, eng_k1 - eng_k0}, few.data.data(), few.data.size());
      w.WriteEntry(p + ".engram.wkv|None|" + TupleStr(eng_k0, eng_k1) + "|fp8_scales",
                   "uint8", {25600, (eng_k1 - eng_k0) / 32u}, few.scales.data(), few.scales.size());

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

  // 5. DSpark drafter (mtp.0..2 + main_proj + markov/confidence heads): 0-bit lossless native FP8 E4M3fn + UE8M0
  if (include_dspark && fx.tensors.count("mtp.0.main_proj.weight") > 0) {
    constexpr uint32_t kDraftLayers = 3;
    constexpr uint32_t kDraftExperts = 128;
    constexpr uint32_t kTapsW = 3 * kHidden;  // 15360

    for (uint32_t j = 0; j < kDraftLayers; ++j) {
      auto dt0 = std::chrono::steady_clock::now();
      const std::string p = "mtp." + std::to_string(j);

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

      // attn.wq_a (exact F32 -> 0-bit lossless FP8)
      {
        const auto& rec = fx.Get(p + ".attn.wq_a.weight");
        auto fp8 = ReadExactToFp8Ue8m0(fx, rec, p + ".attn.wq_a.weight", 0, kQLora, 0, kHidden, threads);
        w.WriteEntry(p + ".attn.wq_a|None|None|fp8_data", "float8_e4m3fn", {kQLora, kHidden}, fp8.data.data(), fp8.data.size());
        w.WriteEntry(p + ".attn.wq_a|None|None|fp8_scales", "uint8", {kQLora, kHidden / 32u}, fp8.scales.data(), fp8.scales.size());
      }

      // attn.q_norm.weight (exact BF16)
      {
        const auto& rec = fx.Get(p + ".attn.q_norm.weight");
        auto raw = fx.ReadPart(rec, "data");
        w.WriteEntry(p + ".attn.q_norm.weight|None", "bfloat16", rec.shape, raw.data(), raw.size());
      }

      // attn.wq_b (TP2 rows [qb0, qb1), exact F32 -> 0-bit lossless FP8)
      {
        const auto& rec = fx.Get(p + ".attn.wq_b.weight");
        auto fp8 = ReadExactToFp8Ue8m0(fx, rec, p + ".attn.wq_b.weight", qb0, qb1, 0, kQLora, threads);
        const std::string kp = p + ".attn.wq_b|" + TupleStr(qb0, qb1) + "|None|";
        w.WriteEntry(kp + "fp8_data", "float8_e4m3fn", {qb1 - qb0, kQLora}, fp8.data.data(), fp8.data.size());
        w.WriteEntry(kp + "fp8_scales", "uint8", {qb1 - qb0, kQLora / 32u}, fp8.scales.data(), fp8.scales.size());
      }

      // attn.wkv (exact F32 -> 0-bit lossless FP8)
      {
        const auto& rec = fx.Get(p + ".attn.wkv.weight");
        auto fp8 = ReadExactToFp8Ue8m0(fx, rec, p + ".attn.wkv.weight", 0, kHeadDim, 0, kHidden, threads);
        w.WriteEntry(p + ".attn.wkv|None|None|fp8_data", "float8_e4m3fn", {kHeadDim, kHidden}, fp8.data.data(), fp8.data.size());
        w.WriteEntry(p + ".attn.wkv|None|None|fp8_scales", "uint8", {kHeadDim, kHidden / 32u}, fp8.scales.data(), fp8.scales.size());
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

      // attn.wo_a.slice.{g} (4 slices of [1024, 4096], exact F32 -> 0-bit lossless FP8)
      {
        const auto& rec = fx.Get(p + ".attn.wo_a.weight");
        for (uint32_t g = 0; g < g_cnt; ++g) {
          const uint32_t sr0 = (g0 + g) * kOLora;
          const uint32_t sr1 = sr0 + kOLora;
          const std::string kp = p + ".attn.wo_a.slice." + std::to_string(g0 + g) + "|None|None|";
          auto fp8 = ReadExactToFp8Ue8m0(fx, rec, p + ".attn.wo_a.slice." + std::to_string(g0 + g), sr0, sr1, 0, 4096, threads);
          w.WriteEntry(kp + "fp8_data", "float8_e4m3fn", {kOLora, 4096}, fp8.data.data(), fp8.data.size());
          w.WriteEntry(kp + "fp8_scales", "uint8", {kOLora, 4096u / 32u}, fp8.scales.data(), fp8.scales.size());
        }
      }

      // attn.wo_b (TP2 cols [wob_k0, wob_k1), exact F32 -> 0-bit lossless FP8)
      {
        const auto& rec = fx.Get(p + ".attn.wo_b.weight");
        auto fp8 = ReadExactToFp8Ue8m0(fx, rec, p + ".attn.wo_b.weight", 0, kHidden, wob_k0, wob_k1, threads);
        const std::string kp = p + ".attn.wo_b|None|" + TupleStr(wob_k0, wob_k1) + "|";
        w.WriteEntry(kp + "fp8_data", "float8_e4m3fn", {kHidden, wob_k1 - wob_k0}, fp8.data.data(), fp8.data.size());
        w.WriteEntry(kp + "fp8_scales", "uint8", {kHidden, (wob_k1 - wob_k0) / 32u}, fp8.scales.data(), fp8.scales.size());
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

      // Block-32 symmetric INT4 (Q4_0) TP=2 routed experts (128 experts, inter_local = 1152; 3.56 GiB total for 3 stages)
      {
        int32_t meta_i32[4] = {0, static_cast<int32_t>(kDraftExperts), static_cast<int32_t>(kHidden), static_cast<int32_t>(inter_local)};
        w.WriteEntry(p + ".ffn.q4.meta_i32|None", "int32", {4}, meta_i32, sizeof(meta_i32));

        const uint64_t gu_exp_bytes = static_cast<uint64_t>(2u * inter_local) * (kHidden / 2u);
        const uint64_t gu_sc_exp_elems = static_cast<uint64_t>(2u * inter_local) * (kHidden / 32u);
        std::vector<uint16_t> gu_scales(static_cast<size_t>(kDraftExperts) * gu_sc_exp_elems);
        w.BeginStreamedEntry(p + ".ffn.q4.gu_data|None", "uint8",
                             {kDraftExperts, 2u * inter_local, kHidden / 2u},
                             static_cast<uint64_t>(kDraftExperts) * gu_exp_bytes);
        for (uint32_t e = 0; e < kDraftExperts; ++e) {
          const std::string ep = p + ".ffn.experts." + std::to_string(e);
          auto q1 = ReadExactToQ4Block32(fx, fx.Get(ep + ".w1.weight"), ep + ".w1.weight", sh0, sh1, 0, kHidden, threads);
          auto q3 = ReadExactToQ4Block32(fx, fx.Get(ep + ".w3.weight"), ep + ".w3.weight", sh0, sh1, 0, kHidden, threads);
          w.AppendStreamed(q1.data.data(), q1.data.size());
          w.AppendStreamed(q3.data.data(), q3.data.size());
          uint16_t* dst = gu_scales.data() + static_cast<size_t>(e) * gu_sc_exp_elems;
          std::memcpy(dst, q1.scales.data(), q1.scales.size() * 2ULL);
          std::memcpy(dst + q1.scales.size(), q3.scales.data(), q3.scales.size() * 2ULL);
        }
        w.WriteEntry(p + ".ffn.q4.gu_scales|None", "float16",
                     {kDraftExperts, 2u * inter_local, kHidden / 32u},
                     gu_scales.data(), gu_scales.size() * 2ULL);

        const uint64_t dn_exp_bytes = static_cast<uint64_t>(kHidden) * (inter_local / 2u);
        const uint64_t dn_sc_exp_elems = static_cast<uint64_t>(kHidden) * (inter_local / 32u);
        std::vector<uint16_t> dn_scales(static_cast<size_t>(kDraftExperts) * dn_sc_exp_elems);
        w.BeginStreamedEntry(p + ".ffn.q4.down_data|None", "uint8",
                             {kDraftExperts, kHidden, inter_local / 2u},
                             static_cast<uint64_t>(kDraftExperts) * dn_exp_bytes);
        for (uint32_t e = 0; e < kDraftExperts; ++e) {
          const std::string ep = p + ".ffn.experts." + std::to_string(e);
          auto q2 = ReadExactToQ4Block32(fx, fx.Get(ep + ".w2.weight"), ep + ".w2.weight", 0, kHidden, sh0, sh1, threads);
          w.AppendStreamed(q2.data.data(), q2.data.size());
          std::memcpy(dn_scales.data() + static_cast<size_t>(e) * dn_sc_exp_elems, q2.scales.data(), q2.scales.size() * 2ULL);
        }
        w.WriteEntry(p + ".ffn.q4.down_scales|None", "float16",
                     {kDraftExperts, kHidden, inter_local / 32u},
                     dn_scales.data(), dn_scales.size() * 2ULL);
      }

      // Shared expert (TP2 exact F32 -> 0-bit lossless FP8)
      {
        const auto& w1 = fx.Get(p + ".ffn.shared_experts.w1.weight");
        auto f1 = ReadExactToFp8Ue8m0(fx, w1, p + ".ffn.shared_experts.w1.weight", sh0, sh1, 0, kHidden, threads);
        w.WriteEntry(p + ".ffn.shared_experts.w1|" + TupleStr(sh0, sh1) + "|None|fp8_data",
                     "float8_e4m3fn", {sh1 - sh0, kHidden}, f1.data.data(), f1.data.size());
        w.WriteEntry(p + ".ffn.shared_experts.w1|" + TupleStr(sh0, sh1) + "|None|fp8_scales",
                     "uint8", {sh1 - sh0, kHidden / 32u}, f1.scales.data(), f1.scales.size());

        const auto& w3 = fx.Get(p + ".ffn.shared_experts.w3.weight");
        auto f3 = ReadExactToFp8Ue8m0(fx, w3, p + ".ffn.shared_experts.w3.weight", sh0, sh1, 0, kHidden, threads);
        w.WriteEntry(p + ".ffn.shared_experts.w3|" + TupleStr(sh0, sh1) + "|None|fp8_data",
                     "float8_e4m3fn", {sh1 - sh0, kHidden}, f3.data.data(), f3.data.size());
        w.WriteEntry(p + ".ffn.shared_experts.w3|" + TupleStr(sh0, sh1) + "|None|fp8_scales",
                     "uint8", {sh1 - sh0, kHidden / 32u}, f3.scales.data(), f3.scales.size());

        const auto& w2 = fx.Get(p + ".ffn.shared_experts.w2.weight");
        auto f2 = ReadExactToFp8Ue8m0(fx, w2, p + ".ffn.shared_experts.w2.weight", 0, kHidden, sh0, sh1, threads);
        w.WriteEntry(p + ".ffn.shared_experts.w2|None|" + TupleStr(sh0, sh1) + "|fp8_data",
                     "float8_e4m3fn", {kHidden, sh1 - sh0}, f2.data.data(), f2.data.size());
        w.WriteEntry(p + ".ffn.shared_experts.w2|None|" + TupleStr(sh0, sh1) + "|fp8_scales",
                     "uint8", {kHidden, (sh1 - sh0) / 32u}, f2.scales.data(), f2.scales.size());
      }

      auto dt1 = std::chrono::steady_clock::now();
      double dsec = std::chrono::duration<double>(dt1 - dt0).count();
      std::cout << "  dspark mtp." << j << " (" << dsec << " s, total written "
                << (static_cast<double>(w.pos) / (1024.0 * 1024.0 * 1024.0)) << " GiB)\n"
                << std::flush;
    }

    // DSpark main_proj (exact F32 -> 0-bit lossless FP8) & norms / Markov / confidence heads
    {
      const auto& mp = fx.Get("mtp.0.main_proj.weight");
      auto fp8 = ReadExactToFp8Ue8m0(fx, mp, "mtp.0.main_proj.weight", 0, kHidden, 0, kTapsW, threads);
      w.WriteEntry("mtp.0.main_proj|None|None|fp8_data", "float8_e4m3fn", {kHidden, kTapsW}, fp8.data.data(), fp8.data.size());
      w.WriteEntry("mtp.0.main_proj|None|None|fp8_scales", "uint8", {kHidden, kTapsW / 32u}, fp8.scales.data(), fp8.scales.size());

      const auto& mn = fx.Get("mtp.0.main_norm.weight");
      auto mn_raw = fx.ReadPart(mn, "data");
      w.WriteEntry("mtp.0.main_norm.weight|None", "bfloat16", mn.shape, mn_raw.data(), mn_raw.size());

      const std::string last = "mtp." + std::to_string(kDraftLayers - 1);
      const auto& ln = fx.Get(last + ".norm.weight");
      auto ln_raw = fx.ReadPart(ln, "data");
      w.WriteEntry(last + ".norm.weight|None", "bfloat16", ln.shape, ln_raw.data(), ln_raw.size());

      // markov_head.embed is BF16; markov_head.head and confidence_head.proj are FP16 in StrixFold (tri_markov.zig / draft.zig)
      const auto& me = fx.Get(last + ".markov_head.embed.weight");
      auto me_raw = fx.ReadPart(me, "data");
      w.WriteEntry(last + ".markov_head.embed.weight|None", "bfloat16", me.shape, me_raw.data(), me_raw.size());

      const auto& mh = fx.Get(last + ".markov_head.head.weight");
      auto mh_f16 = ReadExactBf16ToF16(fx, mh);
      w.WriteEntry(last + ".markov_head.head.weight|None", "float16", mh.shape, mh_f16.data(), mh_f16.size() * 2ULL);

      const auto& ch = fx.Get(last + ".confidence_head.proj.weight");
      auto ch_f16 = ReadExactBf16ToF16(fx, ch);
      w.WriteEntry(last + ".confidence_head.proj.weight|None", "float16", ch.shape, ch_f16.data(), ch_f16.size() * 2ULL);
      std::cout << "  [dspark heads] main_proj FP8 + markov/conf done (total "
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
    bool include_dspark = true;

    for (int i = 1; i < argc; ++i) {
      std::string arg = argv[i];
      if (arg == "--model" && i + 1 < argc) model_path = argv[++i];
      else if (arg == "--out" && i + 1 < argc) out_path = argv[++i];
      else if (arg == "--rank" && i + 1 < argc) rank = static_cast<uint32_t>(std::stoul(argv[++i]));
      else if (arg == "--world" && i + 1 < argc) world = static_cast<uint32_t>(std::stoul(argv[++i]));
      else if (arg == "--threads" && i + 1 < argc) threads = static_cast<unsigned>(std::stoul(argv[++i]));
      else if (arg == "--self-test") self_test = true;
      else if (arg == "--no-dspark") include_dspark = false;
      else {
        std::cerr << "Unknown arg: " << arg << "\n";
        return 2;
      }
    }
    if (model_path.empty()) {
      std::cerr << "Usage: prepare_fitq_inputs --model <model.fitq> [--self-test | --rank R --world 2 --out <out.bin> [--no-dspark]]\n";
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
    BuildRankCache(fx, rank, world, out_path, threads, include_dspark);
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "FATAL: " << e.what() << "\n";
    return 1;
  }
}
