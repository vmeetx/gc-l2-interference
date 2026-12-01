// predict_chain_hash.cpp -- host-only prediction of the harness's out/victim_path.u32.
// NOT COMPILED HERE. Build on the laptop, from analysis/w50_place/:
//   g++ -O2 -std=c++17 predict_chain_hash.cpp -o predict_chain_hash
//
// Reproduces chase_fill() (h100_verify_rev17w.cu r6, lines 376-401) and write_victim_path()
// (lines 410-427) for the W50 victim (warm_rig, built at rho_confirm line 2302), writes the same
// 4096 x uint32 little-endian bytes, and prints the sha256.
//
// The generator is glibc's TYPE_3 random_r (random_r.c), implemented here directly: g++ on
// Windows (MinGW) links MSVCRT's rand(), a different 15-bit generator, so calling rand() would
// give a wrong chain there. A self-test against glibc's documented srand(1) outputs runs first.
//
// Default mode replays every rand() draw r6 makes before the victim build, in main() order
// (V = --victim-mb, L = L2 bytes; n_v = victim elems, A = 2xL2 elems, each fill draws n-1):
//   DCE main_ca n_v (main 3701), DCE probe max(1024, n_v/100) (470), ladder 60 fills of k MiB
//   (740) and measure_hbm_latency A (3528) [both skipped by --no-ladder], ambient make_rig n_v + A
//   (3437), partition_probe n_v (870), rho 4 x make_rig n_v + A (2253), then the victim (2302).
// At V = 20: 673,762,434 draws precede the victim; expected default sha256 prefix 89ac2cae.
//
// --chain-seed N mirrors r7's --chain-seed: a fresh glibc state seeded with N builds the victim,
// with no replay (r7's chase_fill_private, r7 lines 477-491). Expected: 1 -> 76d452bb,
// 2 -> 53954bc0, 3 -> 1155cae5 (V = 20). --w50-realloc repeats (rep > 0) are not modelled.
//
// --xor-kb K mirrors r7.2's --victim-xor-kb: the harness stores logical element L at physical f(L),
// f(L) = L ^ m (m = K KiB in elements) except f(0) = 0 and f(m) = m, and victim_path.u32 then holds
// the PHYSICAL walk f(L_h). Printed: "prefix" = what victim_path.u32 should hash to (physical),
// "logical_prefix" = what victim_path_logical.u32 should hash to (equal to the no-XOR prefix).
//
// Usage: predict_chain_hash [--victim-mb V] [--l2-bytes L] [--no-ladder] [--chain-seed N]
//                           [--xor-kb K] [--hops H] [--out FILE]
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>

// ── glibc TYPE_3 random_r: degree 31, separation 3, 310 discarded outputs after seeding ──────
struct GlibcRand {
    int32_t st[31];
    int f, r;
    explicit GlibcRand(uint32_t seed) {
        if (seed == 0) seed = 1;
        st[0] = (int32_t)seed;
        int64_t word = seed;
        for (int i = 1; i < 31; ++i) {
            int64_t hi = word / 127773, lo = word % 127773;
            word = 16807 * lo - 2836 * hi;
            if (word < 0) word += 2147483647;
            st[i] = (int32_t)word;
        }
        f = 3; r = 0;
        for (int i = 0; i < 310; ++i) next();
    }
    int32_t next() {
        uint32_t val = (uint32_t)st[f] + (uint32_t)st[r];
        st[f] = (int32_t)val;
        int32_t out = (int32_t)(val >> 1);
        if (++f >= 31) { f = 0; ++r; }
        else if (++r >= 31) r = 0;
        return out;
    }
};

static bool self_test() {
    const int32_t want[5] = { 1804289383, 846930886, 1681692777, 1714636915, 1957747793 };
    GlibcRand g(1);
    for (int i = 0; i < 5; ++i) {
        int32_t got = g.next();
        if (got != want[i]) { fprintf(stderr, "SELF-TEST FAIL at %d: got %d want %d\n", i, got, want[i]); return false; }
    }
    return true;
}

// chase_fill's draw count for n elements (Knuth shuffle from n-1 down to 1), without building it.
static uint64_t g_draws = 0;
static void burn(GlibcRand& g, size_t n) {
    for (size_t i = n - 1; i > 0; --i) (void)g.next();
    g_draws += n - 1;
}

// chase_fill: iota, Knuth shuffle with j = (size_t)rand() % (i+1), then chain[h[i]] = h[(i+1) % n].
static std::vector<uint32_t> chase_fill(GlibcRand& g, size_t n) {
    std::vector<uint32_t> h(n);
    for (size_t i = 0; i < n; ++i) h[i] = (uint32_t)i;
    for (size_t i = n - 1; i > 0; --i) {
        size_t j = (size_t)g.next() % (i + 1);
        std::swap(h[i], h[j]);
    }
    std::vector<uint32_t> chain(n);
    for (size_t i = 0; i < n; ++i) chain[h[i]] = h[(i + 1) % n];
    return chain;
}

// ── SHA-256 (FIPS 180-4) ────────────────────────────────────────────────────────────────────
static std::string sha256_hex(const uint8_t* data, size_t len) {
    static const uint32_t K[64] = {
        0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
        0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
        0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
        0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
        0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
        0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
        0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
        0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2 };
    uint32_t H[8] = { 0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19 };
    auto rotr = [](uint32_t x, int n) { return (x >> n) | (x << (32 - n)); };
    std::vector<uint8_t> m(data, data + len);
    m.push_back(0x80);
    while (m.size() % 64 != 56) m.push_back(0);
    uint64_t bits = (uint64_t)len * 8;
    for (int i = 7; i >= 0; --i) m.push_back((uint8_t)(bits >> (8 * i)));
    for (size_t off = 0; off < m.size(); off += 64) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i)
            w[i] = (uint32_t)m[off + 4 * i] << 24 | (uint32_t)m[off + 4 * i + 1] << 16 |
                   (uint32_t)m[off + 4 * i + 2] << 8 | (uint32_t)m[off + 4 * i + 3];
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = H[0], b = H[1], c = H[2], d = H[3], e = H[4], f = H[5], g = H[6], h = H[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ (~e & g);
            uint32_t t1 = h + S1 + ch + K[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t mj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + mj;
            h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
        H[0] += a; H[1] += b; H[2] += c; H[3] += d; H[4] += e; H[5] += f; H[6] += g; H[7] += h;
    }
    char buf[65];
    for (int i = 0; i < 8; ++i) snprintf(buf + 8 * i, 9, "%08x", H[i]);
    return std::string(buf, 64);
}

int main(int argc, char** argv) {
    double V = 20.0;
    double L2 = 52428800.0;          // H100 SXM5 l2CacheSize (topology(), r6 line 290)
    bool no_ladder = false, seeded = false;
    uint32_t seed = 0;
    uint32_t hops = 4096;            // write_victim_path(warm_rig.victim, 4096, ...) (r6 line 2586)
    uint32_t xor_kb = 0;             // r7.2 --victim-xor-kb; 0 = off
    std::string out = "victim_path_pred.u32";
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--victim-mb") && i + 1 < argc) V = atof(argv[++i]);
        else if (!strcmp(argv[i], "--l2-bytes") && i + 1 < argc) L2 = atof(argv[++i]);
        else if (!strcmp(argv[i], "--no-ladder")) no_ladder = true;
        else if (!strcmp(argv[i], "--chain-seed") && i + 1 < argc) { seed = (uint32_t)strtoul(argv[++i], nullptr, 10); seeded = true; }
        else if (!strcmp(argv[i], "--hops") && i + 1 < argc) hops = (uint32_t)strtoul(argv[++i], nullptr, 10);
        else if (!strcmp(argv[i], "--xor-kb") && i + 1 < argc) xor_kb = (uint32_t)strtoul(argv[++i], nullptr, 10);
        else if (!strcmp(argv[i], "--out") && i + 1 < argc) out = argv[++i];
        else { fprintf(stderr, "unknown argument %s\n", argv[i]); return 2; }
    }
    if (!self_test()) return 3;
    printf("SELF-TEST PASS: glibc TYPE_3 srand(1) sequence reproduced\n");

    // Same element counts as the harness: main() line 3679 and topology()'s e() (lines 300-305).
    const size_t n_v   = (size_t)(V * (1 << 20) / sizeof(uint32_t)) & ~(size_t)7;
    const size_t above = (size_t)(L2 * 2.00 / sizeof(uint32_t)) & ~(size_t)7;

    std::vector<uint32_t> chain;
    if (seeded) {
        GlibcRand g(seed);                       // r7 --chain-seed: private state, no replay
        chain = chase_fill(g, n_v);
    } else {
        GlibcRand g(1);                          // r6: rand() never seeded == srand(1)
        burn(g, n_v);                                              // DCE main_ca
        burn(g, std::max((size_t)1024, n_v / 100));                // DCE probe
        if (!no_ladder) {
            for (int fi = 0; fi < 60; ++fi) {                      // ladder, (fi+1) MiB each
                size_t n = (((size_t)(fi + 1) << 20) / sizeof(uint32_t)) & ~(size_t)7;
                if (n < 64) n = 64;
                burn(g, n);
            }
            burn(g, above);                                        // measure_hbm_latency
        }
        burn(g, n_v); burn(g, above);                              // ambient make_rig
        burn(g, n_v);                                              // partition_probe
        for (int r = 0; r < 4; ++r) { burn(g, n_v); burn(g, above); }   // rho_confirm n_rep = 4
        chain = chase_fill(g, n_v);                                // warm_rig victim
    }

    std::vector<uint32_t> path(hops);
    uint32_t idx = 0;
    for (uint32_t h = 0; h < hops; ++h) { path[h] = idx; idx = chain[idx % chain.size()]; }
    const std::string lhex = sha256_hex((const uint8_t*)path.data(), path.size() * sizeof(uint32_t));

    if (xor_kb) {                            // physical walk f(L_h); same validity rules as the harness
        const uint32_t m = xor_kb * 1024u / sizeof(uint32_t);
        if (xor_kb < 4 || (xor_kb & (xor_kb - 1)) || (size_t)2 * m > n_v || n_v % ((size_t)2 * m)) {
            fprintf(stderr, "--xor-kb %u invalid for n_v=%zu (power of two >= 4, 2m divides n_v)\n", xor_kb, n_v);
            return 2;
        }
        for (auto& L : path) L = (L == 0u || L == m) ? L : (L ^ m);
    }

    FILE* fp = fopen(out.c_str(), "wb");
    if (!fp) { perror(out.c_str()); return 1; }
    fwrite(path.data(), sizeof(uint32_t), path.size(), fp);
    fclose(fp);

    std::string hex = sha256_hex((const uint8_t*)path.data(), path.size() * sizeof(uint32_t));
    if (xor_kb) printf("xor_kb=%u\nlogical_prefix %s\n", xor_kb, lhex.substr(0, 8).c_str());
    printf("mode=%s  V=%.4g MiB  n_v=%zu  L2=%.0f  ladder=%s  draws_before_victim=%llu\n",
           seeded ? "chain-seed" : "r6-default", V, n_v, L2, no_ladder ? "skipped" : "run",
           (unsigned long long)(seeded ? 0 : g_draws));
    if (seeded) printf("chain_seed=%u\n", seed);
    printf("wrote %s (%u x uint32)\nsha256 %s\nprefix %s\n", out.c_str(), hops, hex.c_str(), hex.substr(0, 8).c_str());
    return 0;
}
